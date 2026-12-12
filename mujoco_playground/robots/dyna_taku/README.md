# Dyna Taku

Simulation model and constants for the **Dyna Robotics Taku** mobile dual-arm
manipulator, loaded from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/dyna_taku).

## Model Overview

| | |
| --- | --- |
| Source URI | `github:google-deepmind/mujoco_menagerie/dyna_taku/taku.xml` |
| Root body | `agv_base_link` (`floating_base` free joint) |
| Base | 4-wheel swerve drive (4 continuous steering position actuators, 4 wheel velocity actuators) |
| Torso | 4-DoF folding column (`folding_low_joint`, `folding_high_joint`, `waist_pitch_joint`, `waist_yaw_joint`) |
| Head | 3-DoF neck (`head_yaw_joint`, `head_roll_joint`, `head_pitch_joint`) |
| Arms | Dual 7-DoF arms (`left_*` / `right_*`: shoulder pitch/roll/yaw, elbow, wrist yaw/pitch/roll) |
| Grippers | Dual DynaClaw parallel grippers (`left_gripper_joint`, `right_gripper_joint`), each driving the rear finger with the front finger coupled at `-1` ratio |
| Actuators | 31 total (`constant.ACTUATORS`) |
| Cameras | Stereo head (`head_camera_left_optical_center_frame`, `head_camera_right_optical_center_frame`) and dual wrist (`left_gripper_camera_frame`, `right_gripper_camera_frame`), 640×480 |
| Sites | End-effector FK targets (`left_ee_fk_target_frame`, `right_ee_fk_target_frame`), finger tip frames, 3 lidar frames, and `agv_imu_frame` |
| Keyframe | `home` (upright folding pose with grippers partially open) |

## Usage

Attach the Taku `MjSpec` to a scene with a ground plane:

```python
import mujoco
from mujoco_playground.robots.dyna_taku.sim import scene

spec = mujoco.MjSpec()
spec.worldbody.add_geom(
    name="floor",
    type=mujoco.mjtGeom.mjGEOM_PLANE,
    size=[0, 0, 0.05],
)
spec.attach(scene.taku(), prefix="taku/", frame=spec.worldbody.add_frame())
model = spec.compile()
```

Use `constant.py` for canonical joint, actuator, camera, and site names when
binding `reaf-sim` devices (e.g., `ActuatorDevice`, `CameraDevice`) in
downstream tasks.

## Laundry scene

Inspect Taku with two front-loading appliances in the MuJoCo viewer.
The doors open away from the gap between machines. Each has a passive
hinge and a handle. The drums are stationary and hollow, so objects
can be placed inside. The example provides the scene geometry only.

```python
import mujoco
import mujoco.viewer
from mujoco_playground.robots.dyna_taku.sim import laundry

model = laundry.laundry_scene().compile()
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
mujoco.mj_forward(model, data)
mujoco.viewer.launch(model, data)
```

Use the `home` keyframe for open doors or set `washer_hinge` and
`dryer_hinge` to zero to close them. The original Taku actuator names
and order are unchanged.

## Optional costumes

To add a costume in the laundry example, replace the line that compiles
the model with the following lines. Pick a name from `wardrobe.OUTFITS`.

```python
from mujoco_playground.robots.dyna_taku.sim import wardrobe

spec = laundry.laundry_scene()
wardrobe.dress(spec, "chef")
model = spec.compile()
```

You can also call `wardrobe.dress` on a fresh `scene.taku()` before adding
a prefix or attaching it to another scene. The pieces follow the head,
torso and upper arms. They have zero mass and disabled collisions.
They can intersect nearby surfaces or obscure camera observations,
especially with eyewear. Omit the call for the original appearance.
