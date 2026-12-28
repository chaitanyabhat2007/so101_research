import csv
import os
import mujoco
import numpy as np
import matplotlib.pyplot as plt

# --- 1. INPUTS ---
XML_PATH = "assets/scene.xml"
JOINT_NAME = "shoulder lift"
ACTUATOR_NAME = "shoulder lift"
QPOS_INIT = 0.5          # Starting offset (rad)
CTRL_TARGET = 0.0        # Fixed target angle (rad)
DURATION = 3.0           # Seconds per run
SETTLING_BAND = 0.01     # +/- 0.01 rad (2% of 0.5 rad initial offset)

OUTPUT_DIR = "logs/shoulder_lift_exp"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 4 Runs: (run_name, kp, kv) — changing ONLY one parameter from default each time
RUNS = [
    ("run1_default",    998.22, 2.731),
    ("run2_reduced_kp",  10.00, 2.731),
    ("run3_kp_zero",      0.00, 2.731),
    ("run4_kv_zero",    998.22, 0.000),
]

INTEGRATOR_NAMES = {0: "Euler", 1: "RK4", 2: "implicit", 3: "implicitfast"}


def set_position_gains(model, act_id, kp, kv):
    """Updates kp and kv on a MuJoCo <position> actuator."""
    model.actuator_gainprm[act_id, 0] = kp
    model.actuator_biasprm[act_id, 1] = -kp
    model.actuator_biasprm[act_id, 2] = -kv


def analyze_curve(t, q, target, band):
    """Computes overshoot, number of swings, settling time, and final error."""
    initial_err = q[0] - target
    direction = np.sign(initial_err)

    # Overshoot past target (in opposite direction of initial offset)
    signed_pos = direction * (q - target)
    min_val = np.min(signed_pos)
    overshoot = abs(min_val) if min_val < 0 else 0.0

    # Number of swings (half-cycles / target crossings)
    crossings = np.where(np.diff(np.sign(q - target)) != 0)[0]
    num_swings = len(crossings)

    # Settling time: first time after which |q - target| stays inside band
    outside = np.where(np.abs(q - target) > band)[0]
    if len(outside) == 0:
        settling_time = 0.0
    elif outside[-1] == len(t) - 1:
        settling_time = None  # Never settled within band
    else:
        settling_time = t[outside[-1] + 1]

    final_error = target - q[-1]
    return overshoot, num_swings, settling_time, final_error


def run_experiment():
    all_results = {}

    for run_name, kp, kv in RUNS:
        model = mujoco.MjModel.from_xml_path(XML_PATH)
        data = mujoco.MjData(model)

        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, JOINT_NAME)
        act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, ACTUATOR_NAME)
        qpos_adr = model.jnt_qposadr[jnt_id]
        dof_adr = model.jnt_dofadr[jnt_id]

        # Apply run-specific kp and kv
        set_position_gains(model, act_id, kp, kv)

        # Read exact physics settings from model
        damping = model.dof_damping[dof_adr]
        frictionloss = model.dof_frictionloss[dof_adr]
        armature = model.dof_armature[dof_adr]
        forcerange = model.actuator_forcerange[act_id]
        timestep = model.opt.timestep
        integrator = INTEGRATOR_NAMES.get(model.opt.integrator, str(model.opt.integrator))

        # Reset & set initial conditions
        mujoco.mj_resetData(model, data)
        data.qpos[qpos_adr] = QPOS_INIT
        data.ctrl[act_id] = CTRL_TARGET
        mujoco.mj_forward(model, data)

        # Log arrays
        n_steps = int(DURATION / timestep)
        t_log, target_log, q_log, v_log, f_log = [], [], [], [], []

        for _ in range(n_steps):
            t_log.append(data.time)
            target_log.append(data.ctrl[act_id])
            q_log.append(data.qpos[qpos_adr])
            v_log.append(data.qvel[dof_adr])
            f_log.append(data.actuator_force[act_id])
            mujoco.mj_step(model, data)

        t_arr = np.array(t_log)
        q_arr = np.array(q_log)
        v_arr = np.array(v_log)
        f_arr = np.array(f_log)

        # Save CSV
        csv_path = os.path.join(OUTPUT_DIR, f"{run_name}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time", "target_angle", "actual_angle", "joint_velocity", "actuator_force"])
            writer.writerows(zip(t_arr, target_log, q_arr, v_arr, f_arr))

        overshoot, swings, settle_t, final_err = analyze_curve(t_arr, q_arr, CTRL_TARGET, SETTLING_BAND)
        all_results[run_name] = (t_arr, q_arr, v_arr, f_arr, kp, kv, forcerange)

        print(f"\n=== {run_name.upper()} ===")
        print(f"Settings : joint='{JOINT_NAME}', offset={QPOS_INIT} rad, kp={kp}, kv={kv}")
        print(f"Passive  : damping={damping}, frictionloss={frictionloss}, armature={armature}")
        print(f"Limits   : forcerange={forcerange.tolist()}, timestep={timestep}s, integrator={integrator}")
        print(f"Metrics  : overshoot={overshoot:.5f} rad, swings={swings}, "
              f"settling_time={f'{settle_t:.4f}s' if settle_t is not None else 'Did not settle'}, "
              f"final_error={final_err:.6f} rad (final_angle={q_arr[-1]:.6f} rad)")

    # --- Plot all 4 runs ---
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    for run_name, (t, q, v, force, kp, kv, frange) in all_results.items():
        label = f"{run_name} (kp={kp}, kv={kv})"
        axes[0].plot(t, q, label=label)
        axes[1].plot(t, v, label=label)
        axes[2].plot(t, force, label=label)

    # Settling band & target reference on Angle plot
    axes[0].axhline(CTRL_TARGET, color="k", linestyle="--", linewidth=1, label="Target (0.0 rad)")
    axes[0].axhspan(CTRL_TARGET - SETTLING_BAND, CTRL_TARGET + SETTLING_BAND, color="gray", alpha=0.15, label=f"Settling band (±{SETTLING_BAND} rad)")
    axes[0].set_ylabel("Angle (rad)")
    axes[0].set_title(f"Joint '{JOINT_NAME}' Step Response from {QPOS_INIT} rad")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(True)

    axes[1].set_ylabel("Velocity (rad/s)")
    axes[1].grid(True)

    # Saturation limits on Force plot
    axes[2].axhline(3.35, color="r", linestyle=":", linewidth=1, label="forcerange (±3.35 N·m)")
    axes[2].axhline(-3.35, color="r", linestyle=":", linewidth=1)
    axes[2].set_ylabel("Actuator Force (N·m)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].grid(True)

    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, "shoulder_lift_plots.png")
    plt.savefig(plot_path, dpi=150)
    print(f"\nSaved CSVs and plot to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    run_experiment()
