# Third-Party Notices

This project bundles files from the following projects. They remain under their
original licenses; the MIT license in [LICENSE](LICENSE) covers only this
repository's own code.

## SO-ARM100 / SO-101 robot model — TheRobotStudio

- Source: https://github.com/TheRobotStudio/SO-ARM100 (`Simulation/SO101`)
- License: Apache License 2.0 — https://www.apache.org/licenses/LICENSE-2.0
- Files: `models/so101/so101_new_calib.xml`, `models/so101/scene.xml`,
  `models/so101/assets/*.stl`
- Changes: the files are included unmodified. At load time
  (`so101_teleop.ik.load_so101_model`) the model is adjusted in memory: the wrist-roll
  range is narrowed, the convex-hull collision of the two gripper jaws is replaced
  with box finger pads, and a `grasp_point` site is added.
  `models/so101/scene_objects.xml` is an original scene that includes the upstream
  model.

## MediaPipe Hand Landmarker model — Google

- Source: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker
- License: Apache License 2.0 — https://www.apache.org/licenses/LICENSE-2.0
- File: `models/hand_landmarker.task` (unmodified)

## so101-leap-teleop — Jordaine777

- Source: https://github.com/Jordaine777/so101-leap-teleop
- License: none published by the author at the time of writing
- Use: this project started as a simulation-first port of that repository. The demo
  scripts in `src/so101_teleop/demos/` (fk_test, ik_test, drag_ik, goto_ik, visuals,
  wave, mirror, keyboardpan) are adapted from its scripts of the same names, and the
  relative-clutch / gripper-lock teleop design originates there.

## Runtime dependencies (installed via pip, not bundled)

| Package | License |
| --- | --- |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | Apache-2.0 |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) | Apache-2.0 |
| [OpenCV](https://github.com/opencv/opencv-python) | Apache-2.0 / MIT |
| [NumPy](https://numpy.org) | BSD-3-Clause |
