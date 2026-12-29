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

"""Simulation constants for the Robotiq 2F-85 gripper."""

ROBOTIQ_2F85_XML_URI = (
    "github:google-deepmind/mujoco_menagerie/robotiq_2f85/2f85.xml"
)

# Normalized Robotiq 2F-85 gripper scale (0 open, 1 closed).
GRIPPER_MIN = 0.0
GRIPPER_MAX = 1.0
GRIPPER_OPEN = GRIPPER_MIN
GRIPPER_CLOSED = GRIPPER_MAX

# Default device name and stream key builders.
DEFAULT_DEVICE_NAME = "robotiq_gripper"

# MJCF element names and default TCP offset.
ACTUATOR_NAME = "fingers_actuator"
DRIVER_JOINT_NAME = "right_driver_joint"
PINCH_SITE_NAME = "pinch_site"
DEFAULT_TCP_OFFSET_Z = 0.145


def position_command_key(name: str = DEFAULT_DEVICE_NAME) -> str:
  """Returns the position command stream key for gripper `name`."""
  return f"{name}_position"


def position_measurement_key(name: str = DEFAULT_DEVICE_NAME) -> str:
  """Returns the position measurement stream key for gripper `name`."""
  return f"{name}_sensor_pos"
