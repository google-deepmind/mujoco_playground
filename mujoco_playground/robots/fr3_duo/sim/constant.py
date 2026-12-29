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

"""Simulation constants for the Franka FR3 Duo arms and onboard cameras."""

import dataclasses

import numpy as np


def _pose(*joints: float) -> np.ndarray:
  """Returns a read-only pose vector, one entry per joint."""
  pose = np.array(joints, dtype=float)
  pose.setflags(write=False)
  return pose


SIM_TIMESTEP = 0.002

# Control period for simulated commands (25 Hz).
CONTROL_PERIOD = 0.04

# Scene attachment prefix and spine root body name in the MJCF model.
ATTACHMENT_PREFIX = "robot/"
SPINE_BODY = "franka_spine"

# Canonical arm joint ordering: left arm (7), right arm (7).
NUM_ARM_JOINTS = 7
LEFT_ARM_JOINTS = tuple(f"left_fr3_joint{i}" for i in range(1, 8))
RIGHT_ARM_JOINTS = tuple(f"right_fr3_joint{i}" for i in range(1, 8))

# Arm joint position limits in radians (Franka Research 3 hardware).
ARM_POSITION_MIN = np.array(
    (-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159),
    dtype=np.float32,
)
ARM_POSITION_MIN.setflags(write=False)
ARM_POSITION_MAX = np.array(
    (2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159),
    dtype=np.float32,
)
ARM_POSITION_MAX.setflags(write=False)

# Grouped arm proprioception and command keys.
LEFT_JOINT_POS = "left_joint_pos"
RIGHT_JOINT_POS = "right_joint_pos"
LEFT_ARM_JOINT_POSITION = "fr3_left_joint_position"
RIGHT_ARM_JOINT_POSITION = "fr3_right_joint_position"

# Camera names and RGB suffix.
HEAD_CAMERA_LEFT = "head_camera_left"
HEAD_CAMERA_RIGHT = "head_camera_right"
WRIST_CAMERA_LEFT = "wrist_camera_left"
WRIST_CAMERA_RIGHT = "wrist_camera_right"
RGB_IMAGE_SUFFIX = "_rgb_image"

# Nominal camera stream geometry (HD720 16:9).
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 25


@dataclasses.dataclass(frozen=True, kw_only=True)
class CameraConfig:
  """Camera configuration."""

  name: str
  width: int
  height: int
  fps: int


CAMERA_CONFIG = {
    name: CameraConfig(
        name=name, width=CAMERA_WIDTH, height=CAMERA_HEIGHT, fps=CAMERA_FPS
    )
    for name in (
        HEAD_CAMERA_LEFT,
        HEAD_CAMERA_RIGHT,
        WRIST_CAMERA_LEFT,
        WRIST_CAMERA_RIGHT,
    )
}

# Camera names in the MJCF model (head cameras at scene root, wrist cameras
# under `{side}/wrist_camera/`).
WRIST_LEFT_CAM_NAME = f"left/wrist_camera/{WRIST_CAMERA_LEFT}"
WRIST_RIGHT_CAM_NAME = f"right/wrist_camera/{WRIST_CAMERA_RIGHT}"
CAMERA_NAME_TO_MJCF_NAME = {
    HEAD_CAMERA_LEFT: HEAD_CAMERA_LEFT,
    HEAD_CAMERA_RIGHT: HEAD_CAMERA_RIGHT,
    WRIST_CAMERA_LEFT: WRIST_LEFT_CAM_NAME,
    WRIST_CAMERA_RIGHT: WRIST_RIGHT_CAM_NAME,
}

# Neutral symmetric bimanual arm home pose, with both arms rotated outward and
# pulled slightly back clear of the tabletop center.
_HOME_LEFT_ARM = (
    0.90,
    -0.30,
    -0.4330,
    -2.1180,
    0.8727,
    1.9509,
    -0.7647,
)
_HOME_RIGHT_ARM = tuple(
    -v if i in (0, 2, 4, 6) else v for i, v in enumerate(_HOME_LEFT_ARM)
)
ARM_HOME_POSE = _pose(*_HOME_LEFT_ARM, *_HOME_RIGHT_ARM)


# MJCF joint/actuator names in `fr3_duo_with_spine.xml` (left 1..7, right 1..7).
MJCF_ARM_JOINTS = (
    *(f"left_fr3v2_joint{i}" for i in range(1, 8)),
    *(f"right_fr3v2_joint{i}" for i in range(1, 8)),
)
