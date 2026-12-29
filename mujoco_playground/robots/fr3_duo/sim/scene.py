# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Scene configuration for the Franka FR3 Duo bimanual robot.

Provides modular MJCF builders for the standalone FR3 Duo arms (`fr3_duo_arms`)
and the Robotiq 2F-85 configuration (`fr3_duo_robotiq_2f85` and
`fr3_duo_robotiq_2f85_aloha_table`).
"""

import mujoco
from mujoco_playground import asset
from mujoco_playground._src.objects import furniture
from mujoco_playground._src.objects import primitive
from mujoco_playground.robots.fr3_duo.sim import constant
from mujoco_playground.robots.robotiq_2f85.sim import constant as robotiq
from mujoco_playground.robots.robotiq_2f85.sim import scene as robotiq_scene
import numpy as np

FR3_DUO_XML_URI = (
    "github:google-deepmind/mujoco_menagerie/"
    "franka_fr3_duo/fr3_duo_with_spine.xml"
)

# Robotiq 2F-85 attachment prefixes on the FR3 Duo wrists.
LEFT_ROBOTIQ_PREFIX = "left/robotiq_gripper_left/"
RIGHT_ROBOTIQ_PREFIX = "right/robotiq_gripper_right/"

# Height of the table surface above the ground plane.
TABLE_HEIGHT = 0.75
# Places `franka_spine` flush on `z = 0` so arm `link0` bases sit 0.6327 m
# behind the table center and 0.2139 m above the tabletop.
ALOHA_TABLE_ATTACHMENT_POS = (0.0, -0.936368, 0.0)
# Yawed a quarter turn about Z so the robot faces across the table's width.
ALOHA_TABLE_ATTACHMENT_QUAT = (np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5))

# Calibrated ZED Mini HD720 (1280x720, 4 um binned pixel pitch, 63 mm stereo
# baseline) intrinsics.
_HEAD_STEREO_BASELINE = 0.063
_HEAD_CAMERA_SENSOR_SIZE = (0.00512, 0.00288)
_HEAD_CAMERA_FOCAL_PIXEL = (710.0, 710.0)
_HEAD_CAMERA_PRINCIPAL_PIXEL = (0.0, 0.0)

# Calibrated RealSense D405 HD720 (1280x720) wrist camera intrinsics.
_WRIST_CAMERA_SENSOR_SIZE = (0.00193, 0.00193)
_WRIST_CAMERA_FOCAL_PIXEL = (635.0, 635.0)
_WRIST_CAMERA_PRINCIPAL_PIXEL = (0.0, 0.0)

# Quaternion for 90 degree rotation about Z at the flange attachment site.
_FLANGE_QUAT = np.array([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)])


# TODO(b/601519912): Deduplicate with so101, yam, and robotiq_2f85.
def _name_unnamed_geoms(spec: mujoco.MjSpec) -> mujoco.MjSpec:
  """Ensures all geoms have names so they receive prefixes when attached."""
  for body in spec.bodies:
    for i, geom in enumerate(body.geoms):
      if not geom.name:
        geom.name = f"{body.name}_geom_{i}"
  return spec


def _strip_keys(spec: mujoco.MjSpec) -> mujoco.MjSpec:
  """Removes all keyframes from `spec` before composition/attachment."""
  while spec.keys:
    spec.delete(spec.keys[0])
  return spec


def _ensure_offscreen_framebuffer(spec: mujoco.MjSpec) -> None:
  """Ensures offscreen framebuffer dimensions fit the configured cameras."""
  spec.visual.global_.offwidth = max(
      spec.visual.global_.offwidth, constant.CAMERA_WIDTH
  )
  spec.visual.global_.offheight = max(
      spec.visual.global_.offheight, constant.CAMERA_HEIGHT
  )


def _add_cameras(spec: mujoco.MjSpec) -> None:
  """Adds calibrated ZED Mini stereo head and D405 wrist cameras to `spec`."""
  head_link = spec.body("head_link")
  if head_link is None:
    raise ValueError("Body not found: head_link")
  for cam_name, lateral_y in (
      (constant.HEAD_CAMERA_LEFT, 0.0),
      (constant.HEAD_CAMERA_RIGHT, -_HEAD_STEREO_BASELINE),
  ):
    cfg = constant.CAMERA_CONFIG[cam_name]
    # Calibrated ZED Mini stereo pose (differs from Menagerie's head_camera site).
    head_link.add_camera(
        name=cam_name,
        pos=[0.069440, lateral_y, 0.230128],
        quat=[0.643441, 0.293230, -0.293230, -0.643441],
        sensor_size=_HEAD_CAMERA_SENSOR_SIZE,
        focal_pixel=_HEAD_CAMERA_FOCAL_PIXEL,
        principal_pixel=_HEAD_CAMERA_PRINCIPAL_PIXEL,
        resolution=[cfg.width, cfg.height],
    )

  for side, cfg_key, cam_name in (
      ("left", constant.WRIST_CAMERA_LEFT, constant.WRIST_LEFT_CAM_NAME),
      ("right", constant.WRIST_CAMERA_RIGHT, constant.WRIST_RIGHT_CAM_NAME),
  ):
    link7_name = f"{side}_fr3v2_link7"
    link7 = spec.body(link7_name)
    if link7 is None:
      raise ValueError(f"Body not found: {link7_name}")
    cfg = constant.CAMERA_CONFIG[cfg_key]
    link7.add_camera(
        name=cam_name,
        pos=[0.0639045, 0.0, 0.173407],
        quat=[0.122788, 0.696364, 0.696364, 0.122788],
        sensor_size=_WRIST_CAMERA_SENSOR_SIZE,
        focal_pixel=_WRIST_CAMERA_FOCAL_PIXEL,
        principal_pixel=_WRIST_CAMERA_PRINCIPAL_PIXEL,
        resolution=[cfg.width, cfg.height],
    )


def _init_arms_home_arrays(
    spec: mujoco.MjSpec,
    *,
    prefix: str = "",
) -> tuple[mujoco.MjModel, np.ndarray, np.ndarray]:
  """Returns `(model, qpos, ctrl)` with FR3 Duo arms set to `ARM_HOME_POSE`."""
  probe_model = spec.compile()
  qpos = np.array(probe_model.qpos0, dtype=np.float64, copy=True)
  ctrl = np.zeros(probe_model.nu, dtype=np.float64)
  for idx, joint in enumerate(constant.MJCF_ARM_JOINTS):
    prefixed = f"{prefix}{joint}"
    qpos[probe_model.joint(prefixed).qposadr[0]] = constant.ARM_HOME_POSE[idx]
    act_id = probe_model.actuator(prefixed).id
    ctrl[probe_model.actuator_ctrladr[act_id]] = constant.ARM_HOME_POSE[idx]
  return probe_model, qpos, ctrl


def _set_keyframe(
    spec: mujoco.MjSpec,
    *,
    key_name: str,
    qpos: np.ndarray,
    ctrl: np.ndarray,
) -> None:
  """Replaces or adds `key_name` on `spec`."""
  for key in list(spec.keys):
    if key.name == key_name:
      spec.delete(key)
  spec.add_key(name=key_name, qpos=qpos.tolist(), ctrl=ctrl.tolist())


def add_arms_home_keyframe(
    spec: mujoco.MjSpec,
    *,
    prefix: str = "",
    key_name: str = "home",
) -> None:
  """Adds an arm-only `'home'` keyframe initialized to `ARM_HOME_POSE`."""
  _, qpos, ctrl = _init_arms_home_arrays(spec, prefix=prefix)
  _set_keyframe(spec, key_name=key_name, qpos=qpos, ctrl=ctrl)


def add_robotiq_2f85_home_keyframe(
    spec: mujoco.MjSpec,
    *,
    prefix: str = "",
    key_name: str = "home",
) -> None:
  """Adds a `'home'` keyframe for FR3 Duo arms + open Robotiq 2F-85 grippers."""
  probe_model, qpos, ctrl = _init_arms_home_arrays(spec, prefix=prefix)
  norm = (robotiq.GRIPPER_OPEN - robotiq.GRIPPER_MIN) / (
      robotiq.GRIPPER_MAX - robotiq.GRIPPER_MIN
  )
  for grip_prefix in (LEFT_ROBOTIQ_PREFIX, RIGHT_ROBOTIQ_PREFIX):
    act = probe_model.actuator(f"{prefix}{grip_prefix}{robotiq.ACTUATOR_NAME}")
    ctrl[probe_model.actuator_ctrladr[act.id]] = act.ctrlrange[0] + norm * (
        act.ctrlrange[1] - act.ctrlrange[0]
    )
  _set_keyframe(spec, key_name=key_name, qpos=qpos, ctrl=ctrl)


def _fr3_duo_arms_spec() -> mujoco.MjSpec:
  """Builds keyless FR3 Duo spine and arms with onboard cameras."""
  spec = _strip_keys(_name_unnamed_geoms(asset.get(FR3_DUO_XML_URI).spec()))
  spec.option.timestep = constant.SIM_TIMESTEP
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  spec.option.impratio = 10

  for side in ("left", "right"):
    site_name = f"{side}_attachment_site"
    site = spec.site(site_name)
    if site is None:
      raise ValueError(f"Attachment site not found: {site_name}")
    site.quat = _FLANGE_QUAT

  spec.add_exclude(
      bodyname1="left_fr3v2_link0",
      bodyname2="right_fr3v2_link0",
  )
  _add_cameras(spec)
  _ensure_offscreen_framebuffer(spec)
  return spec


def _fr3_duo_robotiq_2f85_spec() -> mujoco.MjSpec:
  """Builds keyless FR3 Duo arms with attached Robotiq 2F-85 grippers."""
  spec = _fr3_duo_arms_spec()
  for side, prefix in (
      ("left", LEFT_ROBOTIQ_PREFIX),
      ("right", RIGHT_ROBOTIQ_PREFIX),
  ):
    site_name = f"{side}_attachment_site"
    site = spec.site(site_name)
    if site is None:
      raise ValueError(f"Attachment site not found: {site_name}")
    robotiq_scene.attach_robotiq_2f85(spec, site, prefix=prefix)

    link6 = f"{side}_fr3v2_link6"
    link7 = f"{side}_fr3v2_link7"
    spec.add_exclude(bodyname1=link7, bodyname2=f"{prefix}base_mount")
    spec.add_exclude(bodyname1=link7, bodyname2=f"{prefix}base")
    spec.add_exclude(bodyname1=link6, bodyname2=f"{prefix}base_mount")
  return spec


def fr3_duo_arms() -> mujoco.MjSpec:
  """Loads FR3 Duo spine and arms with onboard cameras and arm home keyframe."""
  spec = _fr3_duo_arms_spec()
  add_arms_home_keyframe(spec)
  return spec


def fr3_duo_robotiq_2f85() -> mujoco.MjSpec:
  """Loads FR3 Duo arms with modular Robotiq 2F-85 grippers and cameras."""
  spec = _fr3_duo_robotiq_2f85_spec()
  add_robotiq_2f85_home_keyframe(spec)
  return spec


def fr3_duo_robotiq_2f85_aloha_table() -> mujoco.MjSpec:
  """Places FR3 Duo with Robotiq 2F-85 grippers behind the ALOHA table."""
  spec = primitive.plane()
  _ensure_offscreen_framebuffer(spec)
  spec.stat.center = [0.0, -0.1, TABLE_HEIGHT + 0.35]
  spec.stat.extent = 1.2
  spec.visual.global_.azimuth = 90
  spec.visual.global_.elevation = -35

  spec.attach(
      furniture.aloha_table(), prefix="table/", frame=spec.worldbody.add_frame()
  )

  duo = _fr3_duo_robotiq_2f85_spec()
  frame = spec.worldbody.add_frame(
      pos=np.array(ALOHA_TABLE_ATTACHMENT_POS),
      quat=np.array(ALOHA_TABLE_ATTACHMENT_QUAT),
  )
  spec.option.timestep = duo.option.timestep
  spec.option.integrator = duo.option.integrator
  spec.option.cone = duo.option.cone
  spec.option.impratio = duo.option.impratio
  spec.attach(duo, prefix=constant.ATTACHMENT_PREFIX, frame=frame)

  for name, sign in (("left_side_light", -1.0), ("right_side_light", 1.0)):
    light = spec.worldbody.add_light(name=name)
    light.pos = [0.8 * sign, -0.2, 1.4]
    light.dir = [-0.8 * sign, 0.2, -0.45]
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    light.diffuse = [0.35, 0.35, 0.35]
    light.specular = [0.1, 0.1, 0.1]
    light.castshadow = False

  add_robotiq_2f85_home_keyframe(spec, prefix=constant.ATTACHMENT_PREFIX)
  return spec
