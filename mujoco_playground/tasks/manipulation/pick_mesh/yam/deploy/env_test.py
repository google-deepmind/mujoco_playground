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

"""Tests that the real deployment environment matches the simulated one."""

from collections.abc import Mapping
import dataclasses
import os
import tempfile
import threading
from typing import Any
from unittest import mock

from absl.testing import absltest
import dm_env
from dm_env import specs
from gdm_robotics.interfaces import types as gdmr_types
from mujoco_playground import rl
from mujoco_playground.robots.yam.real import constant
from mujoco_playground.robots.yam.real import device as real_device
from mujoco_playground.robots.yam.sim import constant as sim_constant
from mujoco_playground.tasks.manipulation.pick_mesh.yam.deploy import env as pick_mesh_env
from mujoco_playground.tasks.manipulation.pick_mesh.yam.deploy import run as deploy_run
import numpy as np
from reaf.core import device as reaf_device
from reaf.simulation.torch import environment as torch_environment
from rsl_rl import utils as rsl_rl_utils
import tensordict
import torch

_EPISODE_LENGTH_SECS = 1.0


class _FakeChain:

  def __init__(self) -> None:
    self.command_lock = threading.Lock()
    self.running = True


class FakeRobot:
  """A connected I2RT `MotorChainRobot`, reduced to what the devices touch."""

  def __init__(self, pose: np.ndarray = constant.HOVER_POSE) -> None:
    self.positions = np.array(pose, dtype=float)
    self.written: np.ndarray | None = None
    self.closed = False
    self._stop_event = threading.Event()
    self.motor_chain = _FakeChain()

  def get_joint_pos(self) -> np.ndarray:
    return self.positions.copy()

  def command_joint_pos(self, joint_pos: np.ndarray) -> None:
    self.written = np.array(joint_pos, dtype=float)
    self.positions = np.array(joint_pos, dtype=float)

  def close(self) -> None:
    self.closed = True


class FakeCamera(reaf_device.Device):
  """A wrist camera streaming a constant frame."""

  def __init__(self, name: str, height: int = 240, width: int = 320) -> None:
    self._name = name
    self._frame = np.zeros((height, width, 3), dtype=np.uint8)
    self.closed = False

  @property
  def name(self) -> str:
    return self._name

  def measurements_spec(self) -> dict[str, specs.Array]:
    return {self._name: specs.Array(shape=self._frame.shape, dtype=np.uint8)}

  def get_measurements(self) -> Mapping[str, Any]:
    return {self._name: self._frame}

  def commands_spec(self) -> Mapping[str, gdmr_types.AnyArraySpec]:
    return {}

  def set_commands(self, commands: Mapping[str, gdmr_types.ArrayType]) -> None:
    del commands

  def close(self) -> None:
    self.closed = True


def observation_shapes(
    timestep: dm_env.TimeStep,
) -> dict[str, tuple[int, ...]]:
  return {
      key: tuple(value.shape) for key, value in timestep.observation.items()
  }


class PickMeshEnvTest(absltest.TestCase):

  def create_real_env(
      self,
      robot: FakeRobot,
      camera: FakeCamera,
      channel: str = constant.CAN_CHANNEL,
      control_freq_hz: float | None = None,
  ) -> torch_environment.Environment:
    with (
        mock.patch.object(real_device, "connect_robot", return_value=robot),
        mock.patch.object(
            real_device, "create_wrist_camera_device", return_value=camera
        ),
    ):
      return pick_mesh_env.create_real_env(
          target_pos=(0.25, 0.0, 0.15),
          channel=channel,
          episode_length_secs=_EPISODE_LENGTH_SECS,
          homing_duration_secs=0.0,
          control_freq_hz=control_freq_hz,
      )

  def test_real_matches_simulation(self) -> None:
    sim_env = pick_mesh_env.create_sim_env(
        episode_length_secs=_EPISODE_LENGTH_SECS
    )
    real_env = self.create_real_env(
        FakeRobot(), FakeCamera(sim_constant.WRIST_CAM_RGB)
    )

    # Real device layer measurements are a subset of sim; shared keys must match
    # (except raw camera capture shape, which obs_camera downsamples to 64x64).
    sim_meas = sim_env.device_layer.get_measurements()
    real_meas = real_env.device_layer.get_measurements()
    self.assertContainsSubset(real_meas.keys(), sim_meas.keys())
    for key in real_meas:
      self.assertEqual(sim_meas[key].dtype, real_meas[key].dtype, key)
      if key != sim_constant.WRIST_CAM_RGB:
        self.assertEqual(sim_meas[key].shape, real_meas[key].shape, key)

    # Both modes run the same deployment task layer, so the MDP the policy
    # sees has to be identical down to the shapes.
    real_reset = real_env.reset()
    self.assertEqual(
        observation_shapes(real_reset),
        observation_shapes(sim_env.reset()),
    )
    # Deployment disables observation noise, so a zero camera frame stays zero.
    torch.testing.assert_close(
        real_reset.observation["camera"],
        torch.zeros_like(real_reset.observation["camera"]),
    )
    self.assertEqual(real_env.action_spec(), sim_env.action_spec())

    action = {"actions": torch.zeros(1, len(constant.JOINTS))}
    real_step = real_env.step(action)
    self.assertEqual(
        observation_shapes(real_step),
        observation_shapes(sim_env.step(action)),
    )
    torch.testing.assert_close(
        real_step.observation["camera"],
        torch.zeros_like(real_step.observation["camera"]),
    )

  def test_torch_policy_action_scale(self) -> None:
    action_spec = {"actions": specs.Array(shape=(7,), dtype=np.float32)}
    network = mock.Mock(
        return_value=torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]])
    )
    policy = deploy_run.TorchPolicy(network, action_spec, action_scale=0.5)
    timestep = mock.Mock(observation={})
    (actions, _), _ = policy.step(timestep)
    torch.testing.assert_close(
        actions["actions"],
        torch.tensor([[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]]),
    )

  def test_real_env_steps(self) -> None:
    robot = FakeRobot()
    env = self.create_real_env(robot, FakeCamera(sim_constant.WRIST_CAM_RGB))
    env.reset()

    env.step({"actions": torch.zeros(1, len(constant.JOINTS))})

    assert robot.written is not None
    self.assertEqual(robot.written.shape, (len(constant.JOINTS),))

  def test_load_actor_does_not_reset_env_or_change_auto_reset_mode(
      self,
  ) -> None:
    env = pick_mesh_env.create_sim_env(episode_length_secs=_EPISODE_LENGTH_SECS)
    initial_auto_reset = env.auto_reset_mode

    # Build a valid actor checkpoint matching `YamPickMeshVision`.
    entry = rl.env_registry.get("YamPickMeshVision")
    actor_cfg = dataclasses.asdict(entry.runner_cfg.actor)
    actor_class = rsl_rl_utils.resolve_callable(actor_cfg.pop("class_name"))
    obs_spec = env.observation_spec()
    assert isinstance(obs_spec, Mapping)
    dummy_obs = tensordict.TensorDict(
        {
            k: torch.zeros(s.shape)
            for k, s in obs_spec.items()
            if isinstance(s, specs.Array)
        },
        batch_size=[env.nworld],
    )
    ref_actor = actor_class(
        dummy_obs,
        {"actor": list(pick_mesh_env.OBSERVATION_GROUPS)},
        "actor",
        len(constant.JOINTS),
        **actor_cfg,
    )
    ckpt_dir = self.enterContext(tempfile.TemporaryDirectory())
    torch.save(
        {"actor_state_dict": ref_actor.state_dict()},
        os.path.join(ckpt_dir, "model_0.pt"),
    )

    with mock.patch.object(env, "reset", wraps=env.reset) as mock_reset:
      actor_fn = deploy_run.load_actor(env, ckpt_dir)
      mock_reset.assert_not_called()

    self.assertEqual(env.auto_reset_mode, initial_auto_reset)
    timestep = env.reset()
    action = actor_fn(timestep.observation)
    self.assertEqual(tuple(action.shape), (1, len(constant.JOINTS)))

  def test_closing_parks_the_arm_and_releases_the_hardware(self) -> None:
    robot = FakeRobot()
    camera = FakeCamera(sim_constant.WRIST_CAM_RGB)
    env = self.create_real_env(robot, camera)

    env.close()

    self.assertTrue(robot._stop_event.is_set())
    self.assertFalse(robot.motor_chain.running)
    self.assertTrue(robot.closed)
    self.assertTrue(camera.closed)
    assert robot.written is not None
    np.testing.assert_allclose(robot.written, constant.REST_POSE, atol=1e-5)

  def test_real_env_forwards_camera_config_and_handles_640x480(self) -> None:
    robot = FakeRobot()
    camera = FakeCamera(sim_constant.WRIST_CAM_RGB, height=480, width=640)
    camera_cfg = real_device.OpenCVCameraConfig(width=640, height=480)
    with (
        mock.patch.object(
            real_device, "connect_robot", return_value=robot
        ) as mock_connect,
        mock.patch.object(
            real_device, "create_wrist_camera_device", return_value=camera
        ) as mock_create_cam,
    ):
      env = pick_mesh_env.create_real_env(
          target_pos=(0.25, 0.0, 0.15),
          channel="can1",
          episode_length_secs=_EPISODE_LENGTH_SECS,
          homing_duration_secs=0.0,
          camera_config=camera_cfg,
      )

    mock_connect.assert_called_once_with(channel="can1")
    mock_create_cam.assert_called_once_with(
        name=sim_constant.WRIST_CAM_RGB,
        config=camera_cfg,
    )
    timestep = env.reset()
    self.assertEqual(
        tuple(timestep.observation["camera"].shape), (1, 3, 64, 64)
    )


if __name__ == "__main__":
  absltest.main()
