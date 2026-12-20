# MicroDuck production model update

The vendored XMLs and meshes match the September 14, 2026 MicroDuck RL snapshot (`cb70b79`). On December 11, the upstream default branch
(`develop`) pointed to `5cb94acc` from December 8. All eight vendored `robot_*.xml` variants differ from that revision. Use the December
model for new production-hardware training and keep the September model pinned for replaying existing 14-action checkpoints.
[September snapshot](https://github.com/pollen-robotics/microduck_rl/tree/cb70b792312d559a4da09064d92009079671815f) ·
[December revision](https://github.com/pollen-robotics/microduck_rl/tree/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf)

Both revisions of `robot_walk.xml` and `robot_walk_backlash.xml` compiled in MuJoCo. The repository's Genesis loader also imported the
December backlash model on CPU.

| Walking model with backlash | September | December |
| --- | ---: | ---: |
| Robot mass | 737.2 g | 820.7 g |
| Actuated servos | 14 | 15 |
| Passive backlash hinges | 14 | 15 |
| Joint coordinates per motion frame | 28 | 30 |
| Full reset pose, including the floating base | 35 | 37 |

## Migration tasks

- [ ] **Update the MJCF, meshes, and reset pose.** Copy the matching model XMLs, scenes, meshes, and export files from the pinned December
  revision. Include Pollen Robotics' `LICENSE-MODELS.md` for the STL meshes. In the reset configuration, insert `mouth` at servo index 9
  (zero-based), between `head_roll` and `right_hip_yaw`. Set the mouth and its passive backlash hinge to zero. Verify the resulting
  37-value reset pose against the upstream `STAND` keyframe by joint name.
  [Local reset configuration](experiment/microduck/environment/robot_configuration.py) ·
  [Upstream CAD update](https://github.com/pollen-robotics/microduck_rl/pull/97) ·
  [Mesh license](https://github.com/pollen-robotics/microduck_rl/blob/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/LICENSE-MODELS.md)

- [ ] **Update tracking and regenerate the motion clips.** In the environment and G1 retargeter, map `leg` to `leg_left`, `leg_2` to
  `leg_right`, `neck` to `cable_guide`, and `yaw_roll_motion` to `yaw_bearing_surface`. Use `bottom_head_shell` wherever `jaw_soft`
  represented the head, including height termination and center-of-mass randomization. The new `jaw` moves with the mouth servo.
  Regenerate the six local preprocessed clips and verify that each frame has 30 joint coordinates and 16 link poses. Retrain or explicitly
  remap 14-action BeyondMimic checkpoints before exporting a 15-action policy. BeyondMimic uses its own observation layout. Upstream's
  standard locomotion policy moved from 61 inputs and 14 actions to 65 inputs and 15 actions.
  [Environment](experiment/microduck/environment/environment.py) · [G1 retargeter](experiment/microduck/retarget_g1_motion.py) ·
  [Upstream policy layout](https://github.com/pollen-robotics/microduck_rl/blob/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/src/mjlab_microduck/layout.py)

- [ ] **Port the production servo parameters into Genesis BAM.** The local configuration applies one plastic-gear XL330 parameter set to
  every servo with the current limit disabled. Assign the metal-gear `xl330m288t-MG` M6 model and its **1 A supply-current limit** to
  `left_hip_pitch`, `right_hip_pitch`, `left_knee`, `right_knee`, and `neck_pitch`. Use the plastic-gear `xl330` M6 model with no current
  limit on the other ten servos. Verify the assignments by joint name and keep all 15 servos on one shared simulated battery so voltage
  sag reflects their combined load.
  [Genesis BAM implementation](src/robot_student/engine/bam.py) · [Upstream actuator change](https://github.com/pollen-robotics/microduck_rl/pull/95)
