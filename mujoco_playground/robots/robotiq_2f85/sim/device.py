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

"""Simulated Robotiq 2F-85 gripper device."""

from collections.abc import Mapping

from dm_env import specs
from mujoco_playground.robots.robotiq_2f85.sim import constant
import numpy as np
from reaf.simulation.torch import device as device_base
from reaf.simulation.torch import simulator as simulator_module
import torch
from typing_extensions import override


class Robotiq2F85SimDevice(device_base.Device):
  """Simulated Robotiq 2F-85 parallel-jaw gripper."""

  def __init__(
      self,
      prefix: str = "",
      spec_name: str = "",
      name: str = "",
      nworld: int = 1,
      xpu_device: str = "cpu",
  ) -> None:
    del nworld
    resolved_name = name or constant.DEFAULT_DEVICE_NAME
    self._prefix = prefix
    self._name = resolved_name
    self._command_key = constant.position_command_key(resolved_name)
    self._spec_name = spec_name or self._command_key
    self._measurement_key = constant.position_measurement_key(resolved_name)
    self._xpu_device = xpu_device
    self._driver_qpos_ids: torch.Tensor | None = None
    self._actuator_ids: torch.Tensor | None = None
    self._ctrl_range: tuple[float, float] | None = None
    self._driver_range: tuple[float, float] | None = None

  @property
  @override
  def name(self) -> str:
    return self._name

  @override
  def initialize(self, simulator: simulator_module.Simulator) -> None:
    mj_model = simulator.mj_model
    actuator = mj_model.actuator(f"{self._prefix}{constant.ACTUATOR_NAME}")
    driver_joint = mj_model.joint(f"{self._prefix}{constant.DRIVER_JOINT_NAME}")
    self._driver_qpos_ids = torch.tensor(
        [int(driver_joint.qposadr[0])],
        dtype=torch.int64,
        device=self._xpu_device,
    )
    self._actuator_ids = torch.tensor(
        [int(mj_model.actuator_ctrladr[actuator.id])],
        dtype=torch.int64,
        device=self._xpu_device,
    )
    ctrl_low, ctrl_high = actuator.ctrlrange
    drv_low, drv_high = driver_joint.range
    self._ctrl_range = (float(ctrl_low), float(ctrl_high))
    self._driver_range = (float(drv_low), float(drv_high))

  @override
  def reset(
      self,
      simulator: simulator_module.Simulator,
      env_mask: torch.Tensor | None = None,
  ) -> None:
    del simulator, env_mask

  @override
  def substep_commands_spec(self) -> Mapping[str, specs.Array]:
    """Returns the command spec for the Robotiq 2F-85 gripper."""
    return {
        self._command_key: specs.BoundedArray(
            shape=(1,),
            dtype=np.float32,
            minimum=[constant.GRIPPER_MIN],
            maximum=[constant.GRIPPER_MAX],
            name=self._spec_name,
        ),
    }

  @override
  def substep_measurements_spec(self) -> Mapping[str, specs.Array]:
    """Returns the measurement spec for the Robotiq 2F-85 gripper."""
    return {
        self._measurement_key: specs.Array(shape=(1,), dtype=np.float32),
    }

  @override
  def set_substep_commands(
      self,
      simulator: simulator_module.Simulator,
      consumed_substep_commands: Mapping[str, torch.Tensor],
  ) -> None:
    assert self._actuator_ids is not None
    assert self._ctrl_range is not None
    command = torch.clamp(
        consumed_substep_commands[self._command_key],
        constant.GRIPPER_MIN,
        constant.GRIPPER_MAX,
    )
    normalized = (command - constant.GRIPPER_MIN) / (
        constant.GRIPPER_MAX - constant.GRIPPER_MIN
    )
    ctrl_low, ctrl_high = self._ctrl_range
    ctrl = ctrl_low + normalized * (ctrl_high - ctrl_low)
    simulator.data.ctrl[:, self._actuator_ids] = ctrl.to(
        dtype=simulator.data.ctrl.dtype
    )

  @override
  def get_measurements(
      self,
      simulator: simulator_module.Simulator,
  ) -> Mapping[str, torch.Tensor]:
    assert self._driver_qpos_ids is not None
    assert self._driver_range is not None
    driver_qpos = simulator.data.qpos[:, self._driver_qpos_ids].to(
        dtype=torch.float32
    )
    drv_low, drv_high = self._driver_range
    normalized = (driver_qpos - drv_low) / (drv_high - drv_low)
    pos = torch.clamp(
        constant.GRIPPER_MIN
        + normalized * (constant.GRIPPER_MAX - constant.GRIPPER_MIN),
        constant.GRIPPER_MIN,
        constant.GRIPPER_MAX,
    )
    return {self._measurement_key: pos}
