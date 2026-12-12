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
r"""Runs a trained YAM pick-mesh policy, in simulation or on the real arm.

  On hardware:
    uv run --extra yam --extra rl playground deploy yam_pick_mesh \
        --mode=real --checkpoint=/path/to/model_*.pt

  In simulation:
    uv run --extra yam --extra rl playground deploy yam_pick_mesh \
        --mode=sim --impl=cpp --checkpoint=/path/to/model_*.pt
"""

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import contextlib
import dataclasses
import math
import time
from typing import Literal

from absl import app
from absl import flags
import dm_env
from dm_env import specs
from etils import epath
from gdm_robotics.interfaces import policy as policy_lib
from gdm_robotics.interfaces import types as gdmr_types
from gdm_robotics.runtime import runloop as runloop_lib
from mujoco_playground import paths
from mujoco_playground import real
from mujoco_playground import rl
from mujoco_playground.robots.yam.real import constant
from mujoco_playground.robots.yam.real import device as real_device
from mujoco_playground.tasks.manipulation.pick_mesh.yam.deploy import env as pick_mesh_env
from mujoco_playground.tasks.manipulation.pick_mesh.yam.deploy import viewer as deploy_viewer
from reaf.simulation.torch import environment as torch_environment
import torch


def default_log_dir() -> epath.Path:
  """Returns the default directory for sim2real deploy logs."""
  return paths.local_dir() / f"{constant.ROBOT}_sim2real_deploy_logs"


class TorchPolicy(policy_lib.Policy[torch.Tensor]):
  """Runs a torch network against the environment's single-world batch."""

  def __init__(
      self,
      network: Callable[[Mapping[str, torch.Tensor]], torch.Tensor],
      action_spec: Mapping[str, specs.Array],
      action_scale: float = 1.0,
  ) -> None:
    self._network = network
    self._action_spec = action_spec
    self._action_scale = action_scale
    (self._action_key,) = action_spec

  def initial_state(self) -> tuple[()]:
    return ()

  def step_spec(self, timestep_spec: gdmr_types.TimeStepSpec) -> tuple[
      tuple[Mapping[str, specs.Array], Mapping[str, specs.Array]],
      tuple[()],
  ]:
    del timestep_spec
    return (self._action_spec, {}), ()

  def action_spec(self) -> Mapping[str, specs.Array]:
    return self._action_spec

  def policy_extra_spec(self) -> Mapping[str, specs.Array]:
    return {}

  @torch.no_grad()
  def step(
      self,
      timestep: dm_env.TimeStep,
      prev_state: gdmr_types.StateStructure[torch.Tensor] = (),
  ) -> tuple[
      tuple[
          Mapping[str, torch.Tensor],
          gdmr_types.ExtraOutputStructure[torch.Tensor],
      ],
      gdmr_types.StateStructure[torch.Tensor],
  ]:
    action = self._network(timestep.observation)
    if self._action_scale != 1.0:
      action = action * self._action_scale
    return ({self._action_key: action}, {}), prev_state


def create_env(
    *,
    mode: Literal["sim", "real"] = "sim",
    impl: Literal["cpp", "warp"] = "cpp",
    channel: str = constant.CAN_CHANNEL,
    episode_length_secs: float = 20.0,
    target_pos: Sequence[float] = (0.25, 0.0, 0.15),
    homing_duration_secs: float = 2.0,
    control_freq_hz: float | None = None,
    camera_width: int = constant.CAMERA_WIDTH,
    camera_height: int = constant.CAMERA_HEIGHT,
) -> torch_environment.Environment:
  """Builds the deployment environment for the requested mode."""
  if mode == "sim":
    return pick_mesh_env.create_sim_env(
        impl=impl,
        episode_length_secs=episode_length_secs,
        control_freq_hz=control_freq_hz,
    )
  elif mode == "real":
    return pick_mesh_env.create_real_env(
        target_pos=target_pos,
        channel=channel,
        episode_length_secs=episode_length_secs,
        homing_duration_secs=homing_duration_secs,
        control_freq_hz=control_freq_hz,
        camera_config=real_device.OpenCVCameraConfig(
            width=camera_width,
            height=camera_height,
        ),
    )
  else:
    raise ValueError(f"Unsupported mode {mode!r}; expected 'sim' or 'real'.")


def resolve_checkpoint(checkpoint: str | None) -> epath.Path | None:
  """Expands `--checkpoint` and resolves directories before touching hardware."""
  if checkpoint is None:
    return None
  path = epath.Path(checkpoint).expanduser()
  if not path.exists():
    raise FileNotFoundError(f"Checkpoint not found: {path}")
  if path.is_dir():
    from mujoco_playground.rl import rsl_rl  # pylint: disable=g-import-not-at-top

    resolved = rsl_rl.get_latest_checkpoint(path)
    if resolved is None:
      raise FileNotFoundError(f"No checkpoint found in: {path}")
    return epath.Path(resolved)
  return path


def load_actor(
    env: torch_environment.Environment,
    checkpoint: epath.Path | str,
    env_id: str = "YamPickMeshVision",
) -> Callable[[Mapping[str, torch.Tensor]], torch.Tensor]:
  """Loads the trained actor from a checkpoint as an observations -> action map."""
  from mujoco_playground.rl import rsl_rl  # pylint: disable=g-import-not-at-top
  from rsl_rl import utils as rsl_rl_utils  # pylint: disable=g-import-not-at-top
  import tensordict  # pylint: disable=g-import-not-at-top

  device = env.xpu_device
  ckpt_buf = rsl_rl.read_checkpoint(epath.Path(checkpoint).expanduser())
  loaded_dict = torch.load(ckpt_buf, weights_only=True, map_location=device)

  entry = rl.env_registry.get(env_id)
  actor_cfg = dataclasses.asdict(entry.runner_cfg.actor)
  actor_class = rsl_rl_utils.resolve_callable(actor_cfg.pop("class_name"))

  obs_spec = env.observation_spec()
  assert isinstance(obs_spec, Mapping)
  dummy_obs = tensordict.TensorDict(
      {
          key: torch.zeros(spec.shape, device=device)
          for key, spec in obs_spec.items()
          if isinstance(spec, specs.Array)
      },
      batch_size=[env.nworld],
  )
  action_spec = env.action_spec()
  assert isinstance(action_spec, Mapping)
  num_actions = sum(math.prod(spec.shape[1:]) for spec in action_spec.values())

  obs_groups = {"actor": list(pick_mesh_env.OBSERVATION_GROUPS)}
  actor = actor_class(
      dummy_obs, obs_groups, "actor", num_actions, **actor_cfg
  ).to(device)
  actor.load_state_dict(loaded_dict["actor_state_dict"], strict=True)
  actor.eval()

  return lambda obs: actor(
      tensordict.TensorDict(dict(obs), batch_size=[env.nworld])  # pyrefly: ignore[bad-argument-type, bad-specialization]
  )


def create_policy(
    env: torch_environment.Environment,
    checkpoint: epath.Path | None,
    action_scale: float = 1.0,
) -> TorchPolicy:
  """The trained actor, or a zero-action stand-in when no checkpoint is given."""
  action_spec = env.action_spec()
  assert isinstance(action_spec, Mapping)
  if checkpoint is None:
    print("No checkpoint: commanding zero actions.")
    (spec,) = action_spec.values()
    zeros = torch.zeros(spec.shape, device=env.xpu_device)
    network = lambda obs: zeros
  else:
    network = load_actor(env, checkpoint)
  return TorchPolicy(network, action_spec, action_scale=action_scale)


def _resolve_log_dir(mcap_log_dir: str | None) -> epath.Path | None:
  if mcap_log_dir is not None:
    return epath.Path(mcap_log_dir).expanduser() if mcap_log_dir else None
  return default_log_dir()


def create_logger(
    env: torch_environment.Environment,
    policy: TorchPolicy,
    *,
    log_dir: epath.Path,
) -> real.create_logger:
  """The episodic MCAP logger, writing under `log_dir`."""
  return real.create_logger(
      timestep_spec=env.timestep_spec(),
      action_spec=policy.action_spec(),
      policy_extra_spec=policy.policy_extra_spec(),
      image_observation_keys=[],
      timestamp_key=constant.TIMESTAMP,
      task_id="yam_pick_mesh",
      agent_id=constant.ROBOT,
      output_directory=log_dir,
      control_timestep_seconds=env.device_layer.control_timestep,
  )


class RateLimiterOperation(runloop_lib.RunloopRuntimeOperations):
  """Paces the simulation loop to match real-time control frequency."""

  def __init__(self, period_seconds: float) -> None:
    self._period_seconds = period_seconds
    self._last_time = time.perf_counter()

  def before_episode_reset(self) -> bool:
    self._last_time = time.perf_counter()
    return True

  def inspect_timestep(self, timestep: dm_env.TimeStep) -> None:
    del timestep
    target_time = self._last_time + self._period_seconds
    time.sleep(max(0.0, target_time - time.perf_counter()))
    self._last_time = max(target_time, time.perf_counter())


def run_deploy(
    *,
    mode: Literal["sim", "real"] = "sim",
    impl: Literal["cpp", "warp"] = "cpp",
    channel: str = constant.CAN_CHANNEL,
    checkpoint: str | None = None,
    episode_length_secs: float = 20.0,
    num_episodes: int | None = None,
    target_pos: Sequence[float] = (0.25, 0.0, 0.15),
    homing_duration_secs: float = 2.0,
    mcap_log_dir: str | None = None,
    control_freq_hz: float | None = None,
    action_scale: float = 1.0,
    camera_width: int = constant.CAMERA_WIDTH,
    camera_height: int = constant.CAMERA_HEIGHT,
    viewer: bool = True,
    gfx: str = "web",
    private_viewer: bool = True,
) -> None:
  """Runs the deployment loop, always parking and closing hardware on exit."""
  # Resolve the checkpoint before any hardware is touched.
  resolved_checkpoint = resolve_checkpoint(checkpoint)

  with contextlib.ExitStack() as stack:
    env = create_env(
        mode=mode,
        impl=impl,
        channel=channel,
        episode_length_secs=episode_length_secs,
        target_pos=target_pos,
        homing_duration_secs=homing_duration_secs,
        control_freq_hz=control_freq_hz,
        camera_width=camera_width,
        camera_height=camera_height,
    )
    stack.callback(env.close)
    policy = create_policy(env, resolved_checkpoint, action_scale=action_scale)
    log_dir = _resolve_log_dir(mcap_log_dir)
    loggers: list[real.create_logger] = []
    if log_dir is not None:
      logger = create_logger(env, policy, log_dir=log_dir)
      stack.callback(logger.close)
      loggers.append(logger)

    if viewer:
      deploy_viewer.launch(
          env, policy, loggers=loggers, gfx=gfx, private=private_viewer
      )
    else:
      operations: list[runloop_lib.RunloopRuntimeOperations] = []
      if mode == "sim":
        operations.append(
            RateLimiterOperation(env.device_layer.control_timestep)
        )
      runloop = runloop_lib.Runloop(
          environment=env,
          policy=policy,
          loggers=loggers,
          handle_sigint=True,
          runloop_runtime_operations=operations,
      )
      runloop.run(num_episodes=num_episodes)


if __name__ == "__main__":
  _MODE = flags.DEFINE_enum(
      "mode", "sim", ["sim", "real"], "Where to run the policy."
  )
  _IMPL = flags.DEFINE_enum(
      "impl",
      "cpp",
      ["cpp", "warp"],
      "Simulation backend, when --mode=sim (cpp uses the base cube on CPU; "
      "warp runs the full multi-mesh pool on GPU).",
  )
  _CHANNEL = flags.DEFINE_string(
      "channel",
      constant.CAN_CHANNEL,
      "SocketCAN interface for the real YAM arm, when --mode=real.",
  )
  _CHECKPOINT = flags.DEFINE_string(
      "checkpoint",
      None,
      "A model_*.pt checkpoint, or a run directory to take the latest from."
      " Without one the policy commands zero actions, holding the hover pose.",
  )
  _EPISODE_LENGTH_SECS = flags.DEFINE_float(
      "episode_length_secs", 20.0, "Episode length, in seconds."
  )
  _NUM_EPISODES = flags.DEFINE_integer(
      "num_episodes",
      None,
      "Episodes to run when --noviewer; unset runs until Ctrl-C.",
  )
  _TARGET_POS = flags.DEFINE_list(
      "target_pos",
      ["0.25", "0.0", "0.15"],
      "Where to lift the object to, in the arm's base frame, when --mode=real.",
  )
  _HOMING_DURATION_SECS = flags.DEFINE_float(
      "homing_duration_secs",
      2.0,
      "How long the real arm takes to reach its start pose, in seconds.",
  )
  _LOG_DIR = flags.DEFINE_string(
      "mcap_log_dir",
      None,
      "Where to write episode MCAP logs; pass empty string to disable.",
  )
  _CONTROL_FREQ_HZ = flags.DEFINE_float(
      "control_freq_hz",
      None,
      "Control frequency in Hz sent to the robot or sim (e.g. 25.0). "
      "Unset uses the default environment rate.",
  )
  _ACTION_SCALE = flags.DEFINE_float(
      "action_scale",
      1.0,
      "Multiplier applied to policy action outputs before sending to the"
      " environment.",
  )
  _CAMERA_WIDTH = flags.DEFINE_integer(
      "camera_width",
      constant.CAMERA_WIDTH,
      "Capture width in pixels for the real wrist camera. Defaults to"
      f" {constant.CAMERA_WIDTH}.",
  )
  _CAMERA_HEIGHT = flags.DEFINE_integer(
      "camera_height",
      constant.CAMERA_HEIGHT,
      "Capture height in pixels for the real wrist camera. Defaults to"
      f" {constant.CAMERA_HEIGHT}.",
  )
  _VIEWER = flags.DEFINE_bool(
      "viewer", True, "Whether to show the deployment in an interactive viewer."
  )
  _GFX = flags.DEFINE_string(
      "gfx", "web", 'Graphics mode ("" for native, "web" for browser).'
  )
  _PRIVATE_VIEWER = flags.DEFINE_bool(
      "private_viewer",
      True,
      "Bind the web viewer to loopback (127.0.0.1) only; pass"
      " --noprivate_viewer to allow remote connections.",
  )

  def main(argv: Sequence[str]) -> None:
    del argv
    run_deploy(
        mode=_MODE.value,  # pyrefly: ignore[bad-argument-type]
        impl=_IMPL.value,  # pyrefly: ignore[bad-argument-type]
        channel=_CHANNEL.value,
        checkpoint=_CHECKPOINT.value,
        episode_length_secs=_EPISODE_LENGTH_SECS.value,
        num_episodes=_NUM_EPISODES.value,
        target_pos=[float(x) for x in _TARGET_POS.value],
        homing_duration_secs=_HOMING_DURATION_SECS.value,
        mcap_log_dir=_LOG_DIR.value,
        control_freq_hz=_CONTROL_FREQ_HZ.value,
        action_scale=_ACTION_SCALE.value,
        camera_width=_CAMERA_WIDTH.value,
        camera_height=_CAMERA_HEIGHT.value,
        viewer=_VIEWER.value,
        gfx=_GFX.value,
        private_viewer=_PRIVATE_VIEWER.value,
    )

  app.run(main)
