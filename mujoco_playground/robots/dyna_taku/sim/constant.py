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

"""Dyna Robotics Taku robot constants for simulation.

Joint, actuator, camera, and site names match the upstream MuJoCo Menagerie
model at ``dyna_taku/taku.xml``.
"""

TAKU_XML_URI = "github:google-deepmind/mujoco_menagerie/dyna_taku/taku.xml"

ROOT_BODY = "agv_base_link"
FLOATING_BASE_JOINT = "floating_base"
HOME_KEYFRAME = "home"

SWERVE_STEER_JOINTS: tuple[str, ...] = (
    "agv_right_front_steering_joint",
    "agv_right_back_steering_joint",
    "agv_left_front_steering_joint",
    "agv_left_back_steering_joint",
)

SWERVE_ROTATE_JOINTS: tuple[str, ...] = (
    "agv_right_front_rotate_joint",
    "agv_right_back_rotate_joint",
    "agv_left_front_rotate_joint",
    "agv_left_back_rotate_joint",
)

BASE_JOINTS: tuple[str, ...] = SWERVE_STEER_JOINTS + SWERVE_ROTATE_JOINTS

TORSO_JOINTS: tuple[str, ...] = (
    "folding_low_joint",
    "folding_high_joint",
    "waist_pitch_joint",
    "waist_yaw_joint",
)

HEAD_JOINTS: tuple[str, ...] = (
    "head_yaw_joint",
    "head_roll_joint",
    "head_pitch_joint",
)

LEFT_ARM_JOINTS: tuple[str, ...] = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_yaw_joint",
    "left_wrist_pitch_joint",
    "left_wrist_roll_joint",
)

# The rear finger joint is actuated; the front finger is coupled with -1 ratio.
LEFT_GRIPPER_JOINTS: tuple[str, ...] = (
    "left_gripper_rear_joint",
    "left_gripper_front_joint",
)

RIGHT_ARM_JOINTS: tuple[str, ...] = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_yaw_joint",
    "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
)

# The rear finger joint is actuated; the front finger is coupled with -1 ratio.
RIGHT_GRIPPER_JOINTS: tuple[str, ...] = (
    "right_gripper_rear_joint",
    "right_gripper_front_joint",
)

LEFT_GRIPPER_ACTUATOR = "left_gripper_joint"
RIGHT_GRIPPER_ACTUATOR = "right_gripper_joint"

LEFT_ACTUATORS: tuple[str, ...] = LEFT_ARM_JOINTS + (LEFT_GRIPPER_ACTUATOR,)
RIGHT_ACTUATORS: tuple[str, ...] = RIGHT_ARM_JOINTS + (RIGHT_GRIPPER_ACTUATOR,)

# All 31 actuators in taku.xml declaration order.
ACTUATORS: tuple[str, ...] = (
    SWERVE_STEER_JOINTS
    + SWERVE_ROTATE_JOINTS
    + TORSO_JOINTS
    + HEAD_JOINTS
    + LEFT_ACTUATORS
    + RIGHT_ACTUATORS
)

CAMERAS: tuple[str, ...] = (
    "head_camera_left_optical_center_frame",
    "head_camera_right_optical_center_frame",
    "left_gripper_camera_frame",
    "right_gripper_camera_frame",
)

LEFT_EE_SITE = "left_ee_fk_target_frame"
RIGHT_EE_SITE = "right_ee_fk_target_frame"

LEFT_GRIPPER_TIP_SITES: tuple[str, ...] = (
    "left_gripper_front_tip_frame",
    "left_gripper_rear_tip_frame",
)

RIGHT_GRIPPER_TIP_SITES: tuple[str, ...] = (
    "right_gripper_front_tip_frame",
    "right_gripper_rear_tip_frame",
)

LIDAR_SITES: tuple[str, ...] = (
    "lidar_front_right_frame",
    "lidar_front_left_frame",
    "lidar_back_frame",
)

IMU_SITE = "agv_imu_frame"
