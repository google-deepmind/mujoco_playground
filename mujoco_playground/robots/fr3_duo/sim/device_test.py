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

"""Tests for the simulated FR3 Duo arms and Robotiq 2F-85 device layers."""

import os

from absl.testing import absltest
from dm_env import specs
from mujoco_playground import wrapper as wrapper_lib
from mujoco_playground.robots.fr3_duo.sim import constant
from mujoco_playground.robots.fr3_duo.sim import device as sim_device
from mujoco_playground.robots.fr3_duo.sim import scene as fr3_scene
from mujoco_playground.robots.robotiq_2f85.sim import constant as robotiq
import numpy as np
from reaf.simulation import torch as reaf_sim
from reaf.simulation.torch import flat_scene as build


def setUpModule() -> None:
  os.environ.setdefault("MUJOCO_GL", "osmesa")


def _robotiq_device_layer(
    *, include_cameras: bool = False
) -> wrapper_lib.NumpyDeviceLayerWrapper:
  cfg = sim_device.sim_device_config_robotiq_2f85(
      fr3_scene.fr3_duo_robotiq_2f85_aloha_table(),
      include_cameras=include_cameras,
  )
  return wrapper_lib.NumpyDeviceLayerWrapper(
      wrapper_lib.SingleDeviceLayerWrapper(build.build_device_layer(cfg))
  )


def _command_dict(
    arm_pose: np.ndarray,
    left_gripper: float = robotiq.GRIPPER_OPEN,
    right_gripper: float = robotiq.GRIPPER_OPEN,
) -> dict[str, np.ndarray]:
  n = constant.NUM_ARM_JOINTS
  return {
      constant.LEFT_ARM_JOINT_POSITION: arm_pose[:n].astype(np.float32),
      constant.RIGHT_ARM_JOINT_POSITION: arm_pose[n : 2 * n].astype(np.float32),
      sim_device.LEFT_GRIPPER_POSITION: np.array(
          [left_gripper], dtype=np.float32
      ),
      sim_device.RIGHT_GRIPPER_POSITION: np.array(
          [right_gripper], dtype=np.float32
      ),
  }


class SimDeviceTest(absltest.TestCase):

  def test_command_and_measurement_specs(self) -> None:
    layer = _robotiq_device_layer(include_cameras=True)
    for dev in layer.unwrapped.devices:
      if isinstance(dev, reaf_sim.MujocoCameraDevice):
        self.addCleanup(dev.close)
    cmd_spec = layer.commands_spec()
    meas_spec = layer.measurements_spec()

    self.assertEqual(
        set(cmd_spec),
        {
            constant.LEFT_ARM_JOINT_POSITION,
            constant.RIGHT_ARM_JOINT_POSITION,
            sim_device.LEFT_GRIPPER_POSITION,
            sim_device.RIGHT_GRIPPER_POSITION,
        },
    )
    for key in (
        constant.LEFT_ARM_JOINT_POSITION,
        constant.RIGHT_ARM_JOINT_POSITION,
    ):
      spec = cmd_spec[key]
      self.assertIsInstance(spec, specs.BoundedArray)
      self.assertEqual(spec.shape, (constant.NUM_ARM_JOINTS,))
      self.assertEqual(spec.dtype, np.float32)
      np.testing.assert_allclose(spec.minimum, constant.ARM_POSITION_MIN)
      np.testing.assert_allclose(spec.maximum, constant.ARM_POSITION_MAX)

    for key in (
        sim_device.LEFT_GRIPPER_POSITION,
        sim_device.RIGHT_GRIPPER_POSITION,
    ):
      spec = cmd_spec[key]
      self.assertIsInstance(spec, specs.BoundedArray)
      self.assertEqual(spec.shape, (1,))
      self.assertEqual(spec.dtype, np.float32)
      np.testing.assert_allclose(spec.minimum, [robotiq.GRIPPER_MIN])
      np.testing.assert_allclose(spec.maximum, [robotiq.GRIPPER_MAX])

    for key in (constant.LEFT_JOINT_POS, constant.RIGHT_JOINT_POS):
      self.assertEqual(meas_spec[key].shape, (constant.NUM_ARM_JOINTS,))
      self.assertEqual(meas_spec[key].dtype, np.float32)

    for key in (sim_device.LEFT_GRIPPER_POS, sim_device.RIGHT_GRIPPER_POS):
      self.assertEqual(meas_spec[key].shape, (1,))
      self.assertEqual(meas_spec[key].dtype, np.float32)

    for cam_name, cam_cfg in constant.CAMERA_CONFIG.items():
      cam_key = f"{cam_name}{constant.RGB_IMAGE_SUFFIX}"
      self.assertEqual(
          meas_spec[cam_key].shape, (cam_cfg.height, cam_cfg.width, 3)
      )
      self.assertEqual(meas_spec[cam_key].dtype, np.uint8)

  def test_invalid_control_period_raises(self) -> None:
    with self.assertRaises(ValueError):
      sim_device.sim_device_config_robotiq_2f85(
          fr3_scene.fr3_duo_robotiq_2f85_aloha_table(),
          control_period_seconds=constant.SIM_TIMESTEP,
      )

  def test_goals_move_arms_and_grippers(self) -> None:
    n = constant.NUM_ARM_JOINTS
    layer = _robotiq_device_layer(include_cameras=False)
    for cam_name in constant.CAMERA_CONFIG:
      self.assertNotIn(
          f"{cam_name}{constant.RGB_IMAGE_SUFFIX}", layer.measurements_spec()
      )
    layer.begin_stepping()

    target = constant.ARM_HOME_POSE
    goal = _command_dict(
        target,
        left_gripper=robotiq.GRIPPER_CLOSED,
        right_gripper=0.5,
    )
    for _ in range(75):  # 3.0 seconds at 25 Hz.
      measured = layer.step(goal)

    np.testing.assert_allclose(
        measured[constant.LEFT_JOINT_POS], target[:n], atol=0.05
    )
    np.testing.assert_allclose(
        measured[constant.RIGHT_JOINT_POS],
        target[n : 2 * n],
        atol=0.05,
    )
    self.assertAlmostEqual(
        float(measured[sim_device.LEFT_GRIPPER_POS][0]),
        robotiq.GRIPPER_CLOSED,
        delta=0.05,
    )
    self.assertBetween(
        float(measured[sim_device.RIGHT_GRIPPER_POS][0]), 0.35, 0.65
    )

  def test_arms_only_unprefixed_and_home_keyframe(self) -> None:
    spec = fr3_scene.fr3_duo_arms()
    model = spec.compile()
    home_qpos = model.key("home").qpos
    qpos_ids = [model.joint(j).qposadr[0] for j in constant.MJCF_ARM_JOINTS]
    np.testing.assert_allclose(home_qpos[qpos_ids], constant.ARM_HOME_POSE)

    cfg = sim_device.sim_arms_device_config(spec, include_cameras=False)
    layer = build.build_device_layer(cfg)
    meas_spec = layer.measurements_spec()
    self.assertIn(constant.LEFT_JOINT_POS, meas_spec)
    self.assertIn(constant.RIGHT_JOINT_POS, meas_spec)
    self.assertNotIn(sim_device.LEFT_GRIPPER_POS, meas_spec)
    self.assertNotIn(sim_device.RIGHT_GRIPPER_POS, meas_spec)


if __name__ == "__main__":
  absltest.main()
