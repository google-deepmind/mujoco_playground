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

"""Simulated FR3 Duo arms device and device-layer configurations."""

from collections.abc import Mapping

from dm_env import specs
import mujoco
from mujoco_playground.robots.fr3_duo.sim import constant
from mujoco_playground.robots.fr3_duo.sim import scene as fr3_scene
from mujoco_playground.robots.robotiq_2f85.sim import constant as robotiq
from mujoco_playground.robots.robotiq_2f85.sim import device as robotiq_device
import numpy as np
from reaf.simulation import torch as reaf_sim
from reaf.simulation.torch import device as device_base
from reaf.simulation.torch import flat_scene as config
from reaf.simulation.torch import simulator as simulator_module
import torch
from typing_extensions import override

# Device names and stream keys for the dual Robotiq 2F-85 configuration.
LEFT_GRIPPER_NAME = "robotiq_gripper_left"
RIGHT_GRIPPER_NAME = "robotiq_gripper_right"
LEFT_GRIPPER_POSITION = robotiq.position_command_key(LEFT_GRIPPER_NAME)
RIGHT_GRIPPER_POSITION = robotiq.position_command_key(RIGHT_GRIPPER_NAME)
LEFT_GRIPPER_POS = robotiq.position_measurement_key(LEFT_GRIPPER_NAME)
RIGHT_GRIPPER_POS = robotiq.position_measurement_key(RIGHT_GRIPPER_NAME)


class FR3DuoArmsSimDevice(device_base.Device):
  """Simulated bimanual 14-DoF FR3 Duo arms in joint position control mode."""

  def __init__(
      self,
      prefix: str = constant.ATTACHMENT_PREFIX,
      name: str = "",
      nworld: int = 1,
      xpu_device: str = "cpu",
  ) -> None:
    del nworld
    self._prefix = prefix
    self._name = name
    self._xpu_device = xpu_device
    self._qpos_ids: torch.Tensor | None = None
    self._actuator_ids: torch.Tensor | None = None
    self._arm_min: torch.Tensor | None = None
    self._arm_max: torch.Tensor | None = None

  @property
  @override
  def name(self) -> str:
    return self._name

  @override
  def initialize(self, simulator: simulator_module.Simulator) -> None:
    mj_model = simulator.mj_model
    joints = [
        mj_model.joint(f"{self._prefix}{name}")
        for name in constant.MJCF_ARM_JOINTS
    ]
    actuators = [
        mj_model.actuator(f"{self._prefix}{name}")
        for name in constant.MJCF_ARM_JOINTS
    ]
    self._qpos_ids = torch.tensor(
        [int(j.qposadr[0]) for j in joints],
        dtype=torch.int64,
        device=self._xpu_device,
    )
    self._actuator_ids = torch.tensor(
        [int(mj_model.actuator_ctrladr[a.id]) for a in actuators],
        dtype=torch.int64,
        device=self._xpu_device,
    )
    self._arm_min = torch.tensor(
        np.tile(constant.ARM_POSITION_MIN, 2),
        dtype=torch.float32,
        device=self._xpu_device,
    )
    self._arm_max = torch.tensor(
        np.tile(constant.ARM_POSITION_MAX, 2),
        dtype=torch.float32,
        device=self._xpu_device,
    )

  @override
  def reset(
      self,
      simulator: simulator_module.Simulator,
      env_mask: torch.Tensor | None = None,
  ) -> None:
    del simulator, env_mask

  @override
  def substep_commands_spec(self) -> Mapping[str, specs.Array]:
    """Returns the command specs for the FR3 Duo arms."""
    return {
        constant.LEFT_ARM_JOINT_POSITION: specs.BoundedArray(
            shape=(constant.NUM_ARM_JOINTS,),
            dtype=np.float32,
            minimum=constant.ARM_POSITION_MIN,
            maximum=constant.ARM_POSITION_MAX,
            name="\t".join(constant.LEFT_ARM_JOINTS),
        ),
        constant.RIGHT_ARM_JOINT_POSITION: specs.BoundedArray(
            shape=(constant.NUM_ARM_JOINTS,),
            dtype=np.float32,
            minimum=constant.ARM_POSITION_MIN,
            maximum=constant.ARM_POSITION_MAX,
            name="\t".join(constant.RIGHT_ARM_JOINTS),
        ),
    }

  @override
  def substep_measurements_spec(self) -> Mapping[str, specs.Array]:
    """Returns the measurement specs for the FR3 Duo arms."""
    return {
        constant.LEFT_JOINT_POS: specs.Array(
            shape=(constant.NUM_ARM_JOINTS,), dtype=np.float32
        ),
        constant.RIGHT_JOINT_POS: specs.Array(
            shape=(constant.NUM_ARM_JOINTS,), dtype=np.float32
        ),
    }

  @override
  def set_substep_commands(
      self,
      simulator: simulator_module.Simulator,
      consumed_substep_commands: Mapping[str, torch.Tensor],
  ) -> None:
    assert self._actuator_ids is not None
    assert self._arm_min is not None
    assert self._arm_max is not None
    left_arm = consumed_substep_commands[constant.LEFT_ARM_JOINT_POSITION]
    right_arm = consumed_substep_commands[constant.RIGHT_ARM_JOINT_POSITION]
    goal = torch.clamp(
        torch.cat([left_arm, right_arm], dim=-1), self._arm_min, self._arm_max
    )
    simulator.data.ctrl[:, self._actuator_ids] = goal.to(
        dtype=simulator.data.ctrl.dtype
    )

  @override
  def get_measurements(
      self,
      simulator: simulator_module.Simulator,
  ) -> Mapping[str, torch.Tensor]:
    assert self._qpos_ids is not None
    joints = simulator.data.qpos[:, self._qpos_ids].to(dtype=torch.float32)
    n = constant.NUM_ARM_JOINTS
    return {
        constant.LEFT_JOINT_POS: joints[:, :n],
        constant.RIGHT_JOINT_POS: joints[:, n : 2 * n],
    }


def _add_camera_devices(
    cfg: config.Environment,
    *,
    prefix: str,
) -> None:
  """Adds the 4 FR3 Duo onboard cameras to `cfg.device_layer.devices`."""
  for camera_name, camera_cfg in constant.CAMERA_CONFIG.items():
    mjcf_cam = constant.CAMERA_NAME_TO_MJCF_NAME[camera_name]
    cfg.device_layer.devices[camera_name] = config.Component(
        reaf_sim.MujocoCameraDevice,
        camera_name=f"{prefix}{mjcf_cam}",
        width=camera_cfg.width,
        height=camera_cfg.height,
        render_rate_hz=camera_cfg.fps,
        image_output_name_prefix=camera_name,
        rgb_output_name_suffix=constant.RGB_IMAGE_SUFFIX,
    )


def sim_arms_device_config(
    base_spec: mujoco.MjSpec,
    control_period_seconds: float = constant.CONTROL_PERIOD,
    *,
    prefix: str = "",
    include_cameras: bool = True,
) -> config.Environment:
  """Returns config for the FR3 Duo arms and optional cameras in sim.

  `prefix` defaults to `""`, matching unprefixed specs such as `fr3_duo_arms()`.
  Pass `prefix=constant.ATTACHMENT_PREFIX` (`"robot/"`) for attached specs such
  as `fr3_duo_robotiq_2f85_aloha_table()`.

  `FR3DuoArmsSimDevice.reset()` is a no-op; tasks must reset to the `"home"`
  keyframe (or set arm `qpos`/`ctrl` directly) since joints 4 and 6 exclude 0.
  """
  cfg = config.Environment(base_scene=base_spec)
  cfg.sim.nworld = 1
  cfg.sim.xpu_device = "cpu"
  cfg.sim.impl = "cpp"
  cfg.sim.simulation_timestep = constant.SIM_TIMESTEP
  cfg.sim.control_timestep = control_period_seconds
  if cfg.sim.control_timestep <= cfg.sim.simulation_timestep:
    raise ValueError(
        "Control period must be strictly greater than simulation timestep to"
        " avoid control aliasing."
    )
  cfg.device_layer.devices["arms"] = config.Component(
      FR3DuoArmsSimDevice,
      prefix=prefix,
  )
  if include_cameras:
    _add_camera_devices(cfg, prefix=prefix)
  return cfg


def sim_device_config_robotiq_2f85(
    base_spec: mujoco.MjSpec,
    control_period_seconds: float = constant.CONTROL_PERIOD,
    *,
    prefix: str = constant.ATTACHMENT_PREFIX,
    include_cameras: bool = True,
) -> config.Environment:
  """Returns config for FR3 Duo arms, Robotiq 2F-85 grippers, and cameras.

  `prefix` defaults to `constant.ATTACHMENT_PREFIX` (`"robot/"`), matching
  `fr3_duo_robotiq_2f85_aloha_table()`. Pass `prefix=""` for unprefixed specs
  such as `fr3_duo_robotiq_2f85()`.

  `FR3DuoArmsSimDevice.reset()` is a no-op; tasks must reset to the `"home"`
  keyframe (or set arm `qpos`/`ctrl` directly) since joints 4 and 6 exclude 0.
  """
  cfg = sim_arms_device_config(
      base_spec,
      control_period_seconds=control_period_seconds,
      prefix=prefix,
      include_cameras=False,
  )
  cfg.device_layer.devices[LEFT_GRIPPER_NAME] = config.Component(
      robotiq_device.Robotiq2F85SimDevice,
      prefix=f"{prefix}{fr3_scene.LEFT_ROBOTIQ_PREFIX}",
  )
  cfg.device_layer.devices[RIGHT_GRIPPER_NAME] = config.Component(
      robotiq_device.Robotiq2F85SimDevice,
      prefix=f"{prefix}{fr3_scene.RIGHT_ROBOTIQ_PREFIX}",
  )
  if include_cameras:
    _add_camera_devices(cfg, prefix=prefix)
  return cfg
