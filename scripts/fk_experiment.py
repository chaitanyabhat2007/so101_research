import mujoco

xml_path = "assets/table_cube_scene.xml"

model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)


def get_gripper_position(model, data):
    site_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_SITE,
        "gripperframe"
    )

    mujoco.mj_forward(model, data)

    return data.site_xpos[site_id].copy()


# 1. Get the original gripper position
original_pos = get_gripper_position(model, data)

print("Original gripper position:", original_pos)


# 2. Change shoulder_pan by 30 degrees
data.qpos[0] = 0.523599

# 3. Calculate the new gripper position
new_pos = get_gripper_position(model, data)

print("New gripper position:", new_pos)


# 4. Compare the positions
difference = new_pos - original_pos

print("Position difference:", difference)