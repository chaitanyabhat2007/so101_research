import sys
import time
import mujoco
import mujoco.viewer


def main():
    # Use command-line XML path if given, otherwise default to SO-101 scene
    xml_path = sys.argv[1] if len(sys.argv) > 1 else "assets/scene.xml"

    # Load static physics model and dynamic simulation state
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    # Print hardware sanity check
    joint_names = [model.joint(i).name for i in range(model.njnt)]
    print(f"Loaded: {xml_path}")
    print(f"nq (position coords): {model.nq} | nv (DOFs): {model.nv} | nu (actuators): {model.nu}")
    print(f"Joints: {joint_names}")

    # Launch passive 3D viewer and step physics in real time
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()

            mujoco.mj_step(model, data)
            viewer.sync()

            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)


if __name__ == "__main__":
    main()
