"""SO-101 pick-and-place in MuJoCo.

Run from the project root:
    python scripts/pick_and_place.py                 # one run with viewer
    python scripts/pick_and_place.py --random        # random cube pose, with viewer
    python scripts/pick_and_place.py --trials 20     # headless evaluation
"""
import argparse
import csv
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

# ---------------- parameters (SI units) ----------------
CUBE_HALF = 0.01                      # 2 cm cube
CUBE_MASS = 0.02
CUBE_START = (0.23, 0.05, 0.0)        # x, y, yaw
PLACE_XY = np.array([0.20, -0.10])

APPROACH_H = 0.05                     # hover height above grasp pose
GRIP_OPEN = 0.6                       # rad
GRIP_CLOSED = -0.17                   # rad (servo stalls on the cube)
GRIP_TORQUE = 0.5                     # Nm limit, so the jaw does not crush
MAX_JOINT_SPEED = 1.0                 # rad/s
PLACE_TOL = 0.02                      # success: xy error below this

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
HOME = np.array([0.0, -0.6, 0.4, 1.2, 0.0])

# Geometry in the "gripperframe" site frame:
#   +x = out along the fingers, +z = from the fixed jaw toward the moving jaw
FIXED_FACE_Z = -0.0037                # inner face of the fixed finger
PAD_ALIGN_Q = -0.05                   # gripper angle where pads are parallel
CUBE_IN_SITE = np.array([-0.012, 0.0, FIXED_FACE_Z + CUBE_HALF + 0.0003])


# ---------------- scene ----------------
def build_model(robot_xml):
    """Load the official arm and add table, cube, marker and finger pads."""
    probe = mujoco.MjModel.from_xml_path(str(robot_xml))
    pd = mujoco.MjData(probe)
    pd.joint("gripper").qpos[0] = PAD_ALIGN_Q
    mujoco.mj_forward(probe, pd)
    site = pd.site("gripperframe")
    R_site = site.xmat.reshape(3, 3)

    spec = mujoco.MjSpec.from_file(str(robot_xml))
    spec.option.timestep = 0.002
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10         # reduces slow slip in grasps
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    # turn off the jaw mesh collisions
    for name in ("gripper", "moving_jaw_so101_v1"):
        for g in spec.body(name).geoms:
            if g.meshname in ("wrist_roll_follower_so101_v1", "moving_jaw_so101_v1"):
                g.contype, g.conaffinity = 0, 0

    # flat finger pads, defined in the site frame, converted to each body frame
    pads = [("gripper", "pad_fixed", FIXED_FACE_Z - 0.002),
            ("moving_jaw_so101_v1", "pad_moving", FIXED_FACE_Z + 2 * CUBE_HALF + 0.002)]
    for body, name, z in pads:
        b = pd.body(body)
        R_body = b.xmat.reshape(3, 3)
        world = site.xpos + R_site @ np.array([-0.014, 0.0, z])
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (R_body.T @ R_site).flatten())
        spec.body(body).add_geom(
            name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.009, 0.008, 0.002],
            pos=R_body.T @ (world - b.xpos), quat=quat, mass=0,
            friction=[1.5, 0.01, 0.0001], condim=4, priority=1,
            rgba=[0.1, 0.1, 0.1, 1])

    w = spec.worldbody
    w.add_light(pos=[0, 0, 1.5], dir=[0, 0, -1])
    w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.4, 0.35, 0.02],
               pos=[0.15, 0, -0.02], rgba=[0.55, 0.45, 0.35, 1])
    w.add_site(name="place_target", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
               size=[PLACE_TOL, 0.0005, 0], pos=[*PLACE_XY, 0.0005],
               rgba=[0, 0.8, 0.2, 0.5])
    cube = w.add_body(name="cube", pos=[CUBE_START[0], CUBE_START[1], CUBE_HALF])
    cube.add_freejoint(name="cube_free")
    cube.add_geom(name="cube_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[CUBE_HALF] * 3, mass=CUBE_MASS, friction=[1.0, 0.01, 0.0001],
                  condim=4, rgba=[0.9, 0.2, 0.2, 1])

    model = spec.compile()
    model.actuator("gripper").forcerange[:] = (-GRIP_TORQUE, GRIP_TORQUE)
    return model


# ---------------- inverse kinematics ----------------
class IK:
    """Damped least squares on a private MjData (does not disturb the sim)."""

    def __init__(self, model):
        self.m = model
        self.d = mujoco.MjData(model)
        self.sid = model.site("gripperframe").id
        self.qadr = [model.joint(n).qposadr[0] for n in ARM]
        self.vadr = [model.joint(n).dofadr[0] for n in ARM]
        self.lo = np.array([model.joint(n).range[0] for n in ARM])
        self.hi = np.array([model.joint(n).range[1] for n in ARM])

    def solve(self, cube_pos, yaw, seed, iters=300, damping=0.02):
        """Put a cube centred at cube_pos between the jaws, fingers pointing down.
        Returns (q, position_error_m, orientation_error_rad)."""
        x_des = np.array([0.0, 0.0, -1.0])
        z_des = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        R_des = np.column_stack([x_des, np.cross(z_des, x_des), z_des])
        target = cube_pos - R_des @ CUBE_IN_SITE

        q = np.clip(seed, self.lo, self.hi).copy()
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        w = 0.1                       # orientation weight (m per rad)
        for _ in range(iters):
            self.d.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            R = self.d.site_xmat[self.sid].reshape(3, 3)
            e_pos = target - self.d.site_xpos[self.sid]
            e_rot = 0.5 * sum(np.cross(R[:, i], R_des[:, i]) for i in range(3))
            if np.linalg.norm(e_pos) < 5e-4 and np.linalg.norm(e_rot) < 0.02:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.vadr], w * jr[:, self.vadr]])
            e = np.concatenate([e_pos, w * e_rot])
            dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6) * 0.1, e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        tilt = np.arccos(np.clip(R[:, 0] @ x_des, -1, 1))
        return q, np.linalg.norm(e_pos), tilt

    def best_yaw(self, cube_pos, cube_yaw):
        """A cube has 4 equivalent grasp yaws: choose the best reachable one."""
        options = []
        for k in range(4):
            yaw = cube_yaw + k * np.pi / 2
            seed = HOME.copy()
            seed[0] = -np.arctan2(cube_pos[1], cube_pos[0] - 0.039)
            q, pe, te = self.solve(cube_pos, yaw, seed)
            R = self.d.site_xmat[self.sid].reshape(3, 3)
            yaw_err = abs(np.angle(np.exp(1j * (np.arctan2(R[1, 2], R[0, 2]) - yaw))))
            cost = pe * 100 + te + yaw_err + 0.02 * abs(q[4])
            options.append((cost, yaw, q, pe, te, yaw_err))
        _, yaw, q, pe, te, yaw_err = min(options, key=lambda o: o[0])
        if pe > 0.006 or te > 0.25 or yaw_err > 0.2:
            raise RuntimeError(f"IK failed: pos {pe*1000:.1f} mm, tilt {te:.2f}, yaw {yaw_err:.2f}")
        return yaw, q


# ---------------- motion and task ----------------
class PickPlace:
    def __init__(self, model, viewer=None):
        self.m, self.d = model, mujoco.MjData(model)
        self.viewer = viewer
        self.ik = IK(model)
        self.act = [model.actuator(n).id for n in ARM]
        self.grip = model.actuator("gripper").id
        self.phase = "start"
        self.log = []

    def reset(self, x, y, yaw):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.ik.qadr] = HOME
        self.d.joint("gripper").qpos[0] = GRIP_OPEN
        self.d.joint("cube_free").qpos[:] = [x, y, CUBE_HALF,
                                             np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.d.ctrl[self.act] = HOME
        self.d.ctrl[self.grip] = GRIP_OPEN
        self.log = []
        mujoco.mj_forward(self.m, self.d)

    def step(self):
        start = time.time()
        mujoco.mj_step(self.m, self.d)
        if int(round(self.d.time / self.m.opt.timestep)) % 25 == 0:
            self.log.append([round(self.d.time, 3), self.phase,
                             *self.d.qpos[self.ik.qadr].round(4),
                             *self.d.body("cube").xpos.round(4),
                             *self.d.site("gripperframe").xpos.round(4)])
        if self.viewer:
            if not self.viewer.is_running():
                raise SystemExit("viewer closed")
            self.viewer.sync()
            time.sleep(max(0, self.m.opt.timestep - (time.time() - start)))

    def wait(self, seconds):
        for _ in range(int(seconds / self.m.opt.timestep)):
            self.step()

    def move_joints(self, q_goal):
        """Smooth (quintic) joint move with a speed limit."""
        q0 = self.d.ctrl[self.act].copy()
        # peak speed of the quintic profile is 1.875 * distance / T
        T = max(0.4, 1.875 * np.max(np.abs(q_goal - q0)) / MAX_JOINT_SPEED)
        n = int(T / self.m.opt.timestep)
        for i in range(1, n + 1):
            s = i / n
            s = s**3 * (10 - 15 * s + 6 * s**2)
            self.d.ctrl[self.act] = q0 + s * (q_goal - q0)
            self.step()
        self.wait(0.2)

    def move_line(self, p0, p1, yaw, segments=40, T=1.2):
        """Straight-line move of the grasp point: IK at many small steps."""
        q = self.d.ctrl[self.act].copy()
        per_seg = int(T / segments / self.m.opt.timestep)
        for i in range(1, segments + 1):
            s = i / segments
            s = s * s * (3 - 2 * s)
            q_next, pe, _ = self.ik.solve(p0 + s * (p1 - p0), yaw, q)
            if pe > 0.008:
                raise RuntimeError(f"IK failed on line ({pe*1000:.1f} mm)")
            prev = self.d.ctrl[self.act].copy()
            for j in range(1, per_seg + 1):
                self.d.ctrl[self.act] = prev + (q_next - prev) * j / per_seg
                self.step()
            q = q_next
        self.wait(0.3)

    def gripper(self, target, T=0.8):
        g0 = self.d.ctrl[self.grip]
        n = int(T / self.m.opt.timestep)
        for i in range(1, n + 1):
            self.d.ctrl[self.grip] = g0 + (target - g0) * i / n
            self.step()
        self.wait(0.3)

    def enter(self, name):
        self.phase = name
        if self.viewer:
            print("phase:", name)

    def run(self):
        """Returns (success, failed_phase_or_None, final_xy_error, message)."""
        try:
            up = np.array([0, 0, APPROACH_H])
            cube = self.d.body("cube").xpos.copy()
            R = self.d.body("cube").xmat.reshape(3, 3)
            cube_yaw = np.arctan2(R[1, 0], R[0, 0])

            self.enter("plan")
            yaw, _ = self.ik.best_yaw(cube, cube_yaw)
            place = np.array([*PLACE_XY, CUBE_HALF + 0.002])
            place_yaw, _ = self.ik.best_yaw(place, cube_yaw)

            self.enter("open")
            self.gripper(GRIP_OPEN, 0.3)
            self.enter("move_above_cube")
            q, _, _ = self.ik.solve(cube + up, yaw, HOME)
            self.move_joints(q)
            self.enter("descend")
            self.move_line(cube + up, cube, yaw)
            self.enter("close")
            self.gripper(GRIP_CLOSED)
            self.enter("lift")
            self.move_line(cube, cube + up, yaw)
            if self.d.body("cube").xpos[2] < CUBE_HALF + 0.6 * APPROACH_H:
                raise RuntimeError("cube not in gripper after lift")

            self.enter("move_to_place")
            q, _, _ = self.ik.solve(place + up, place_yaw, self.d.ctrl[self.act])
            self.move_joints(q)
            self.enter("lower")
            self.move_line(place + up, place, place_yaw)
            self.enter("release")
            self.gripper(GRIP_OPEN)
            self.enter("retreat")
            self.move_line(place, place + up, place_yaw)
            self.move_joints(HOME)
            self.wait(0.5)
        except RuntimeError as err:
            return False, self.phase, np.nan, str(err)

        c = self.d.body("cube")
        err = np.linalg.norm(c.xpos[:2] - PLACE_XY)
        flat = np.max(np.abs(c.xmat.reshape(3, 3)[2])) > 0.98
        ok = bool(err < PLACE_TOL and flat and c.xpos[2] < CUBE_HALF + 0.005)
        return ok, None if ok else "verify", err, "ok" if ok else "cube not at target"

    def save_log(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["time", "phase", *ARM, "cube_x", "cube_y", "cube_z",
                          "grasp_x", "grasp_y", "grasp_z"])
            out.writerows(self.log)


def random_pose(rng):
    return rng.uniform(0.19, 0.27), rng.uniform(0.0, 0.10), rng.uniform(-np.pi/4, np.pi/4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="assets/so101_new_calib.xml")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trials", type=int, default=0, help="headless evaluation")
    args = ap.parse_args()

    model = build_model(Path(args.model))

    if args.trials:
        task, wins = PickPlace(model), 0
        for seed in range(args.seed, args.seed + args.trials):
            pose = random_pose(np.random.default_rng(seed))
            task.reset(*pose)
            ok, phase, err, msg = task.run()
            wins += ok
            print(f"seed {seed:3d} pose ({pose[0]:.3f}, {pose[1]:.3f}, {pose[2]:+.2f}) "
                  f"{'OK  ' if ok else 'FAIL'} err {err*1000:5.1f} mm {'' if ok else f'[{phase}] {msg}'}")
            if not ok:
                task.save_log(Path(f"logs/fail_seed{seed}.csv"))
        print(f"\nsuccess: {wins}/{args.trials}")
        return

    pose = random_pose(np.random.default_rng(args.seed)) if args.random else CUBE_START
    task = PickPlace(model)
    task.reset(*pose)
    with mujoco.viewer.launch_passive(model, task.d) as viewer:
        task.viewer = viewer
        ok, phase, err, msg = task.run()
        print(f"success={ok} error={err*1000:.1f} mm ({msg})")
        task.save_log(Path("logs/last_run.csv"))
        while viewer.is_running():
            time.sleep(0.05)


if __name__ == "__main__":
    main()