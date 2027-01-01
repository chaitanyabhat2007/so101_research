# SO-101 Pick-and-Place in MuJoCo (v1)

An SO-101 arm picks up a 2 cm cube and places it on a target, using a finite state machine and damped least-squares inverse kinematics.

> v1 is an AI-generated baseline. I'm now working through it step by step.



https://github.com/user-attachments/assets/35c926fa-7ea7-4d29-a1e8-9e701f79295b



## How it works

plan → open → move above cube → descend → close → lift → move to place → lower → release → retreat

## Run

```bash
pip install -r requirements.txt
python scripts/pick_and_place.py               # fixed cube position, with viewer
python scripts/pick_and_place.py --random      # random cube position
python scripts/pick_and_place.py --trials 20   # evaluation without viewer
```

## Limitations

- The cube's pose is read directly from the simulator (no camera).
- The jaw mesh collisions are replaced with flat finger pads.
- The place position is fixed, and random cube positions cover a small area.
- There are no obstacles.

## Progress

- [x] v1: scripted pick-and-place
- [x] Learning steps 1–12: setup, model and ground-truth forward kinematics
- [ ] Remaining steps: own FK and IK, control, grasping, evaluation
- [ ] Later versions: perception, motion planning, imitation learning, RL, language-conditioned policies

## Credits

Robot model from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100).
