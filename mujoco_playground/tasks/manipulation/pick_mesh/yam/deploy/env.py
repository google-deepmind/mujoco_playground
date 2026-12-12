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

"""The YAM pick-mesh deployment environment, in simulation or on hardware."""

from collections.abc import Mapping
from collections.abc import Sequence
import contextlib
import signal
import threading
from typing import Any
from typing import Literal
from typing import Protocol

from dm_env import specs
from gdm_robotics.interfaces import environment as gdmr_env
from gdm_robotics.interfaces import types as gdmr_types
from mujoco_playground import real
from mujoco_playground import wrapper
from mujoco_playground.robots.yam.real import constant
from mujoco_playground.robots.yam.real import device as real_device
from mujoco_playground.robots.yam.sim import constant as sim_constant
from mujoco_playground.tasks.manipulation.pick_cube import task as pick_task
from mujoco_playground.tasks.manipulation.pick_mesh.yam import task as yam_task
import numpy as np
from reaf.core import device as reaf_device
from reaf.core import environment as reaf_environment
from reaf.simulation.torch import environment as torch_environment
from reaf.simulation.torch import flat_scene as build
from reaf.simulation.torch import functional_observation
import torch
from typing_extensions import override

# The observation groups the trained policy consumes.
OBSERVATION_GROUPS = ("policy", "camera")

# The pose every episode starts from, which the policy was trained against.
_HOVER_QPOS = np.array(
    [*constant.HOVER_POSE[:6], sim_constant.GRIPPER_M_RANGE[1]],
    dtype=np.float32,
)
_HOVER_CTRL = np.array(
    [
        *constant.HOVER_POSE[:6],
        sim_constant.gripper_norm_to_ctrl(float(constant.HOVER_POSE[-1])),
    ],
    dtype=np.float32,
)

# Statically stable pose the arm parks at when the environment closes.
_REST_CTRL = np.array(
    [
        *constant.REST_POSE[:6],
        sim_constant.gripper_norm_to_ctrl(float(constant.REST_POSE[-1])),
    ],
    dtype=np.float32,
)


class _Closeable(Protocol):
  """Hardware resource that can be closed on environment shutdown."""

  def close(self) -> None:
    ...


def _measured_to_ctrl(qpos: np.ndarray) -> np.ndarray:
  """Maps a measured joint vector (gripper in [0, 0.0475] m) to ctrl space."""
  ctrl = np.array(qpos, dtype=np.float32, copy=True)
  ctrl[-1] = sim_constant.gripper_norm_to_ctrl(
      sim_constant.gripper_m_to_norm(float(ctrl[-1]))
  )
  return ctrl


# TODO(b/513593452, btaba): Replace TargetDevice with first-class TaskState
# baked into REAF Environment (get_state/set_state public API) once available.
class TargetDevice(reaf_device.Device):
  """Where the object should end up, mirroring the simulated mocap target."""

  def __init__(self, target_pos: Sequence[float]) -> None:
    self._key = pick_task.TARGET_MOCAP_POS
    self._target_pos = np.asarray(target_pos, dtype=np.float32)

  @property
  @override
  def name(self) -> str:
    return pick_task.TARGET

  @property
  def target_pos(self) -> np.ndarray:
    return self._target_pos

  @target_pos.setter
  def target_pos(self, pos: Sequence[float] | np.ndarray) -> None:
    self._target_pos = np.asarray(pos, dtype=np.float32)

  @override
  def measurements_spec(self) -> dict[str, specs.Array]:
    return {self._key: specs.Array(shape=(3,), dtype=np.float32)}

  @override
  def commands_spec(self) -> Mapping[str, gdmr_types.AnyArraySpec]:
    return {}

  @override
  def get_measurements(self) -> Mapping[str, Any]:
    return {self._key: self._target_pos.copy()}

  @override
  def set_commands(self, commands: Mapping[str, gdmr_types.ArrayType]) -> None:
    del commands


class HomingReset(torch_environment.EnvironmentReset):
  """Starts an episode by driving the real arm back to the hover pose."""

  def __init__(
      self,
      *,
      clock: real.ClockDevice,
      state: real_device.YamArmStateDevice,
      actuator: real_device.YamArmActuatorDevice,
      duration_secs: float,
      control_timestep: float,
  ) -> None:
    self._clock = clock
    self._state = state
    self._actuator = actuator
    self._duration_secs = duration_secs
    self._control_timestep = control_timestep

  @override
  def on_reset(
      self, config: gdmr_env.ResetOptions, env_mask: torch.Tensor
  ) -> None:
    del config, env_mask  # There is only one arm.
    real.cosine_interpolate(
        self._actuator.write,
        start_pose=_measured_to_ctrl(
            np.asarray(
                self._state.get_measurements()[
                    f"{self._state.name}/{constant.JOINT_POS}"
                ]
            )
        ),
        target_pose=_HOVER_CTRL,
        duration_secs=self._duration_secs,
        control_timestep=self._control_timestep,
    )
    # Refresh cached joint positions after homing so step 0 differentiates
    # joint velocity from the hover pose rather than the pre-homing pose.
    self._state.get_measurements()
    self._clock.reset()


class Shutdown(reaf_environment.EnvironmentCloser):
  """Parks the real arm and releases the hardware."""

  def __init__(
      self,
      *,
      camera: _Closeable,
      state: real_device.YamArmStateDevice,
      actuator: real_device.YamArmActuatorDevice,
      duration_secs: float,
      control_timestep: float,
  ) -> None:
    self._camera = camera
    self._state = state
    self._actuator = actuator
    self._duration_secs = duration_secs
    self._control_timestep = control_timestep

  @override
  def close(self) -> None:
    with contextlib.ExitStack() as stack:
      if threading.current_thread() is threading.main_thread():
        prev_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
        stack.callback(signal.signal, signal.SIGINT, prev_sigint)
      stack.callback(self._actuator.close)
      stack.callback(self._camera.close)
      real.cosine_interpolate(
          self._actuator.write,
          start_pose=_measured_to_ctrl(
              np.asarray(
                  self._state.get_measurements()[
                      f"{self._state.name}/{constant.JOINT_POS}"
                  ]
              )
          ),
          target_pose=_REST_CTRL,
          duration_secs=self._duration_secs,
          control_timestep=self._control_timestep,
      )


def create_sim_env(
    *,
    impl: Literal["cpp", "warp"] = "cpp",
    episode_length_secs: float = 20.0,
    control_freq_hz: float | None = None,
) -> torch_environment.Environment:
  """The sim deployment environment."""
  cfg = yam_task.yam_pick_mesh_pixels_env(impl=impl)
  cfg.episode_length_secs = episode_length_secs
  if control_freq_hz is not None:
    cfg.sim.control_timestep = 1.0 / control_freq_hz
    if "camera" in cfg.device_layer.devices:
      cam_params = cfg.device_layer.devices["camera"].runtime_params
      if "render_rate_hz" in cam_params:
        cam_params["render_rate_hz"] = control_freq_hz
  deploy_cfg = build.make_deployment_config(
      cfg, observation_groups=OBSERVATION_GROUPS
  )
  return build.build_env(deploy_cfg)


def create_real_env(
    *,
    target_pos: Sequence[float],
    channel: str = constant.CAN_CHANNEL,
    episode_length_secs: float = 20.0,
    homing_duration_secs: float = 2.0,
    control_freq_hz: float | None = None,
    camera_config: real_device.OpenCVCameraConfig | None = None,
) -> torch_environment.Environment:
  """The real hardware deployment environment."""
  cfg = yam_task.yam_pick_mesh_pixels_env(impl="cpp")
  cfg.episode_length_secs = episode_length_secs
  if control_freq_hz is not None:
    cfg.sim.control_timestep = 1.0 / control_freq_hz
  deploy_cfg = build.make_deployment_config(
      cfg, observation_groups=OBSERVATION_GROUPS
  )
  control_timestep = deploy_cfg.sim.control_timestep

  clock = real.ClockDevice()
  model = build.build_scene(deploy_cfg).compile()
  with contextlib.ExitStack() as stack:
    camera = real_device.create_wrist_camera_device(
        name=sim_constant.WRIST_CAM_RGB,
        config=camera_config,
    )
    stack.callback(camera.close)
    robot = real_device.connect_robot(channel=channel)
    actuator = real_device.YamArmActuatorDevice(robot)
    stack.callback(actuator.close)
    state = real_device.YamArmStateDevice(
        robot,
        home_qpos=_HOVER_QPOS,
        control_timestep=control_timestep,
        model=model,
    )
    target = TargetDevice(target_pos)
    device_layer = real_device.create_device_layer(
        clock,
        state,
        actuator,
        target,
        camera,
        control_period_seconds=control_timestep,
    )
    env = torch_environment.Environment(
        device_layer=wrapper.TorchDeviceLayerWrapper(
            device_layer,
            sim=None,
            control_timestep=control_timestep,
            xpu_device="cpu",
        ),
        task_layer=build.build_task_layer(deploy_cfg),
        observation_space_adapter=functional_observation.FunctionalObservationAdapter(
            observations=deploy_cfg.observation_adapter,
            xpu_device="cpu",
            nworld=1,
        ),
        environment_reset=HomingReset(
            clock=clock,
            state=state,
            actuator=actuator,
            duration_secs=homing_duration_secs,
            control_timestep=control_timestep,
        ),
        environment_closer=Shutdown(
            camera=camera,
            state=state,
            actuator=actuator,
            duration_secs=homing_duration_secs,
            control_timestep=control_timestep,
        ),
    )
    stack.pop_all()
    return env
