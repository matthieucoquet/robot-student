# MicroDuck production model update

**December 21, 2026 recheck.** Upstream `develop` still pointed to the December 8 commit `5cb94acc`, the same revision checked on
December 11. [GitHub's comparison](https://github.com/pollen-robotics/microduck_rl/compare/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf...develop)
showed zero new commits and zero changed files. The MJCF, meshes, servo parameters, and policy layout are unchanged since that check.

The [vendored model](experiment/microduck/environment/mjcf/microduck) now matches the December revision. The previous 24 XML files and
43 STL hashes matched the September 14 snapshot (`cb70b792`). Keep that snapshot for replaying existing 14-action checkpoints.
The local reset pose and tracking configuration still target September.
[September snapshot](https://github.com/pollen-robotics/microduck_rl/tree/cb70b792312d559a4da09064d92009079671815f) ·
[December revision](https://github.com/pollen-robotics/microduck_rl/tree/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf)

On December 21, all nine copied robot models and all nine scenes compiled with their meshes in MuJoCo. Each scene passed a forward
kinematics check at `STAND`. The December 11 check also imported the December walking model with backlash into Genesis on CPU.

| Walking model with backlash | September | December |
| --- | ---: | ---: |
| Robot mass | 737.2 g | 820.7 g |
| Actuated servos | 14 | 15 |
| Passive backlash hinges | 14 | 15 |
| Joint coordinates per motion frame | 28 | 30 |
| Full reset pose, including the floating base | 35 | 37 |

## Migration tasks

- [x] **Copy the production model.** All 113 files match the pinned December revision, including the XMLs, meshes, export configs, and
  generation scripts. Pollen Robotics' [mesh license](experiment/microduck/environment/mjcf/LICENSE-MODELS.md) covers the STL files in
  `experiment/microduck/environment/mjcf/microduck/assets/`.

- [ ] **Update the reset pose.** In the reset configuration, insert `mouth` at servo index 9
  (zero-based), between `head_roll` and `right_hip_yaw`. Setting the mouth and its passive backlash hinge to zero reproduced all 37
  values of the December `STAND` keyframe exactly when matching the existing joints by name.
  [Local reset configuration](experiment/microduck/environment/robot_configuration.py) ·
  [Upstream keyframe](https://github.com/pollen-robotics/microduck_rl/blob/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/src/mjlab_microduck/robot/microduck/scene_walk_backlash.xml) ·
  [Upstream CAD update](https://github.com/pollen-robotics/microduck_rl/pull/97) ·
  [Mesh license](https://github.com/pollen-robotics/microduck_rl/blob/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/LICENSE-MODELS.md)

- [ ] **Update tracking and regenerate the motion clips.** In the environment and G1 retargeter, map `leg` to `leg_left`, `leg_2` to
  `leg_right`, `neck` to `cable_guide`, and `yaw_roll_motion` to `yaw_bearing_surface`. Use `bottom_head_shell` wherever `jaw_soft`
  represented the head, including height termination and center-of-mass randomization. The new `jaw` moves with the mouth servo.
  Regenerate the [four tracked clips](experiment/microduck/dataset/preprocessed) and any local clips with 30 joint coordinates and
  16 link poses per frame. Padding the old clips would preserve incorrect rotations. At `STAND`, the `ankle_right` body frame differs
  by 180° between revisions even though its name is unchanged.
  [Environment](experiment/microduck/environment/environment.py) · [G1 retargeter](experiment/microduck/retarget_g1_motion.py) ·
  [BeyondMimic rotation reward](src/robot_student/environment/task/beyond_mimic_task.py)

- [ ] **Check mouth control before exporting to hardware.** Retrain or explicitly remap 14-action BeyondMimic checkpoints before
  exporting a 15-action policy. Upstream's standard locomotion policy moved from 61 inputs and 14 actions to 65 inputs and 15 actions.
  Its robot daemon controls the mouth by default and ignores action 9 unless the ONNX metadata sets `mouth=policy`.
  BeyondMimic uses its own inputs and `robot_student.policy_contract` metadata. Verify how its player handles the mouth separately.
  [Local exporter](src/robot_student/run/onnx_export.py) ·
  [Upstream policy layout](https://github.com/pollen-robotics/microduck_rl/blob/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/src/mjlab_microduck/layout.py)

- [ ] **Port the production servo parameters into Genesis BAM.** The local configuration applies one plastic-gear XL330 parameter set to
  every servo with the current limit disabled. Assign the metal-gear `xl330m288t-MG` M6 model and its **1 A supply-current limit** to
  `left_hip_pitch`, `right_hip_pitch`, `left_knee`, `right_knee`, and `neck_pitch`. Use the plastic-gear `xl330` M6 model with no current
  limit on the other ten servos. The local `max_current` clamps motor current, so setting it to 1 A would still leave the supply-current
  limit unmodeled. Verify the assignments by joint name and keep all 15 servos on one shared simulated battery so voltage sag reflects
  their combined load.
  [Genesis BAM implementation](src/robot_student/engine/bam.py) · [Upstream actuator change](https://github.com/pollen-robotics/microduck_rl/pull/95)
