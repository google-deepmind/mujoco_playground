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

"""Tests for the simulated Robotiq 2F-85 gripper device."""

from absl.testing import absltest
from dm_env import specs
import mujoco
from mujoco_playground import wrapper as wrapper_lib
from mujoco_playground.robots.robotiq_2f85.sim import constant
from mujoco_playground.robots.robotiq_2f85.sim import device as sim_device
from mujoco_playground.robots.robotiq_2f85.sim import scene
import numpy as np
from reaf.simulation.torch import flat_scene as config


def _dual_attached_spec() -> mujoco.MjSpec:
  parent = mujoco.MjSpec()
  parent.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  parent.option.impratio = 10
  robot_root = parent.worldbody.add_body(name="robot_root")
  for side, y_pos in (("left", 0.2), ("right", -0.2)):
    mount = robot_root.add_body(name=f"{side}_flange", pos=[0.0, y_pos, 0.5])
    site = mount.add_site(name=f"{side}_site")
    scene.attach_robotiq_2f85(
        parent, site, prefix=f"robot/{side}/robotiq_gripper_{side}/"
    )
  return parent


class Robotiq2F85SimDeviceTest(absltest.TestCase):

  def test_command_and_measurement_specs(self) -> None:
    dev = sim_device.Robotiq2F85SimDevice()
    cmd_key = constant.position_command_key()
    meas_key = constant.position_measurement_key()

    cmd_spec = dev.substep_commands_spec()
    meas_spec = dev.substep_measurements_spec()
    self.assertEqual(set(cmd_spec), {cmd_key})
    self.assertEqual(set(meas_spec), {meas_key})

    bound = cmd_spec[cmd_key]
    self.assertIsInstance(bound, specs.BoundedArray)
    self.assertEqual(bound.shape, (1,))
    self.assertEqual(bound.dtype, np.float32)
    np.testing.assert_allclose(bound.minimum, [constant.GRIPPER_MIN])
    np.testing.assert_allclose(bound.maximum, [constant.GRIPPER_MAX])

    self.assertEqual(meas_spec[meas_key].shape, (1,))
    self.assertEqual(meas_spec[meas_key].dtype, np.float32)

  def test_attached_grippers_step_and_reset(self) -> None:
    cfg = config.Environment(base_scene=_dual_attached_spec())
    cfg.sim.nworld = 1
    cfg.sim.xpu_device = "cpu"
    cfg.sim.impl = "cpp"
    cfg.sim.simulation_timestep = 0.002
    cfg.sim.control_timestep = 0.04
    cfg.device_layer.devices["robotiq_gripper_left"] = config.Component(
        sim_device.Robotiq2F85SimDevice,
        prefix="robot/left/robotiq_gripper_left/",
    )
    cfg.device_layer.devices["robotiq_gripper_right"] = config.Component(
        sim_device.Robotiq2F85SimDevice,
        prefix="robot/right/robotiq_gripper_right/",
    )
    layer = wrapper_lib.NumpyDeviceLayerWrapper(
        wrapper_lib.SingleDeviceLayerWrapper(config.build_device_layer(cfg))
    )
    left_cmd = constant.position_command_key("robotiq_gripper_left")
    right_cmd = constant.position_command_key("robotiq_gripper_right")
    left_meas = constant.position_measurement_key("robotiq_gripper_left")
    right_meas = constant.position_measurement_key("robotiq_gripper_right")

    layer.reset()
    layer.begin_stepping()

    for _ in range(50):
      measured = layer.step({
          left_cmd: np.array([constant.GRIPPER_CLOSED], dtype=np.float32),
          right_cmd: np.array([0.5], dtype=np.float32),
      })
    self.assertAlmostEqual(
        float(measured[left_meas][0]), constant.GRIPPER_CLOSED, delta=0.05
    )
    self.assertBetween(float(measured[right_meas][0]), 0.35, 0.65)

    layer.reset()
    reset_meas = layer.begin_stepping()
    self.assertAlmostEqual(float(reset_meas[left_meas][0]), 0.0, places=5)
    self.assertAlmostEqual(float(reset_meas[right_meas][0]), 0.0, places=5)


if __name__ == "__main__":
  absltest.main()
