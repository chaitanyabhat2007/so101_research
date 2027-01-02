# PickSight-101

Teaching a simulated SO-101 arm to pick up a 2 cm cube and place it on a target, from camera images, in MuJoCo.

## Approach
1. A scripted expert (state machine + inverse kinematics) performs the task.
2. 100 successful demonstrations are recorded with front and wrist cameras.
3. An ACT policy is trained on them with LeRobot.
4. The policy is evaluated on new cube positions.

**Scripted expert:**

https://github.com/user-attachments/assets/35c926fa-7ea7-4d29-a1e8-9e701f79295b

## Status
- [x] Scripted expert: 50/50 on random cube positions
- [x] 100 demonstrations recorded
- [ ] ACT training (in progress)
- [ ] Evaluation

## Setup
Python 3.12, an NVIDIA GPU for training.

```bash
pip install "lerobot[dataset,training]==0.7.1" "mujoco==4.2.0"
```

## Run
Run from the repository root.

```bash
python picksight101/scripts/expert.py --trials 20
python picksight101/scripts/record_demos.py --episodes 100
```

## Limitations
- Simulation only.
- The target is fixed and cube positions cover a small area.
- The jaw mesh collisions are replaced with flat finger pads.

## Note on AI use
The scripted baseline, camera setup and recorder were written with AI assistance.

## Credits

Robot model from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100).
