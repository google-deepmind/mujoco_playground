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
"""REAF device and composable task wrapper for box taping."""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import math

from dm_env import specs
import mujoco
from mujoco_playground import evaluation
from mujoco_playground.tasks.evaluation.mujoco.box_taping import scene as scene_lib
from mujoco_playground.tasks.evaluation.mujoco.box_taping import scorer as scorer_lib
import numpy as np
from reaf.simulation import torch as reaf_sim
from reaf.simulation.torch import flat_scene
import torch

BOX_TAPING_DEVICE = "box_taping"


@dataclasses.dataclass(frozen=True)
class BoxTapingRobot:
  """Attached robot metadata required by `BoxTapingTask`.

  `root_bodies` are expanded to their descendant subtrees by `BoxTapingScorer`.
  """

  name: str
  root_bodies: tuple[str, ...]
  grasp_sites: tuple[str, ...] = ()


def _sim_time(simulator: reaf_sim.Simulator) -> float:
  return float(simulator.mj_data.time)


def _control_dt(simulator: reaf_sim.Simulator) -> float:
  dt = float(simulator.clock.control_dt)
  return dt if math.isfinite(dt) and dt > 0.0 else scene_lib.CONTROL_TIMESTEP


def _clock_at_zero(simulator: reaf_sim.Simulator) -> bool:
  return int(simulator.clock.episode_substep.reshape(-1)[0].item()) == 0


def _terminate_on_flag(
    features: Mapping[str, torch.Tensor], *, key: str
) -> torch.Tensor:
  return torch.where(
      features[key].reshape(-1).to(torch.bool),
      int(reaf_sim.TerminationResult.TERMINATE),
      int(reaf_sim.TerminationResult.DO_NOT_TERMINATE),
  ).to(torch.int32)


class BoxTapingDevice(reaf_sim.Device):
  """CPU-only device exposing `box_taping/{success,failure,progress}` metrics.

  Mutable scorer state updates strictly inside `on_begin_stepping()` (masked by
  `env_mask`) and `on_step()`. `reset()` never reads `simulator.data`, and
  `get_measurements()` is strictly side-effect-free.
  """

  def __init__(
      self,
      *,
      task_config: scorer_lib.TaskConfig,
      robot_bodies: Sequence[str] = (),
      grasp_sites: Sequence[str] = (),
      dwell_seconds: float = 0.8,
      name: str = BOX_TAPING_DEVICE,
      nworld: int = 1,
      xpu_device: str = "cpu",
  ) -> None:
    super().__init__()
    self._name = name
    self._nworld = nworld
    self._xpu_device = xpu_device
    self._scorer = scorer_lib.BoxTapingScorer(
        task_config,
        dwell_seconds=dwell_seconds,
        robot_body_names=robot_bodies,
        grasp_site_names=grasp_sites,
    )
    self._all_worlds = torch.ones(nworld, dtype=torch.bool, device=xpu_device)
    self._success = torch.zeros(nworld, dtype=torch.bool, device=xpu_device)
    self._failure = torch.zeros(nworld, dtype=torch.bool, device=xpu_device)
    self._progress = torch.zeros(nworld, dtype=torch.float32, device=xpu_device)
    self._last_debug: scorer_lib.ScoreDebug = {}
    self._specs: dict[str, specs.Array] = {
        f"{name}/success": specs.Array(shape=(), dtype=bool),
        f"{name}/failure": specs.Array(shape=(), dtype=bool),
        f"{name}/progress": specs.Array(shape=(), dtype=np.float32),
    }

  @property
  def name(self) -> str:
    return self._name

  @property
  def last_debug(self) -> scorer_lib.ScoreDebug:
    """Read-only debug dictionary from the most recent evaluation."""
    return self._last_debug

  def initialize(self, simulator: reaf_sim.Simulator) -> None:
    if not isinstance(simulator.data.obj, mujoco.MjData):
      raise ValueError(
          f"{self._name} requires CPU MuJoCo IPC (mujoco.MjData), got"
          f" {type(simulator.data.obj).__name__}."
      )
    if simulator.nworld != 1 or self._nworld != 1:
      raise ValueError(
          f"{self._name} requires nworld=1, got"
          f" simulator.nworld={simulator.nworld} (device"
          f" nworld={self._nworld})."
      )

  def _resolve_mask(self, env_mask: torch.Tensor | None) -> torch.Tensor:
    if env_mask is None:
      return self._all_worlds
    return env_mask.to(device=self._xpu_device, dtype=torch.bool).reshape(
        self._nworld
    )

  def reset(
      self,
      simulator: reaf_sim.Simulator,
      env_mask: torch.Tensor | None = None,
  ) -> None:
    del simulator
    mask = self._resolve_mask(env_mask)
    self._success.masked_fill_(mask, False)
    self._failure.masked_fill_(mask, False)
    self._progress.masked_fill_(mask, 0.0)
    if bool(mask[0]):
      self._scorer.reset()
      self._last_debug = {}

  def _evaluate_world0(
      self, simulator: reaf_sim.Simulator, *, at_episode_start: bool
  ) -> None:
    result = self._scorer.evaluate(
        simulator.mj_model,
        simulator.mj_data,
        sim_time=_sim_time(simulator),
        control_dt=_control_dt(simulator),
        at_episode_start=at_episode_start,
    )
    self._success[0] = result.success
    self._failure[0] = result.failure
    self._progress[0] = result.progress
    self._last_debug = result.debug

  def on_begin_stepping(
      self,
      simulator: reaf_sim.Simulator,
      env_mask: torch.Tensor | None = None,
  ) -> None:
    mask = self._resolve_mask(env_mask)
    if not bool(mask[0]):
      return
    self._scorer.reset()
    self._evaluate_world0(simulator, at_episode_start=True)

  def on_step(self, simulator: reaf_sim.Simulator) -> None:
    self._evaluate_world0(simulator, at_episode_start=_clock_at_zero(simulator))

  def substep_measurements_spec(self) -> Mapping[str, specs.Array]:
    return self._specs

  def get_measurements(
      self, simulator: reaf_sim.Simulator
  ) -> Mapping[str, torch.Tensor]:
    del simulator
    return {
        f"{self._name}/success": self._success,
        f"{self._name}/failure": self._failure,
        f"{self._name}/progress": self._progress,
    }


@dataclasses.dataclass(frozen=True)
class BoxTapingTask:
  """Composable box taping task structurally matching `TaskFn`."""

  episode_length_secs: float | None = None

  def __call__(
      self,
      env_config: flat_scene.Environment,
      scene_info: scene_lib.BoxTapingScene,
      robots: tuple[BoxTapingRobot, ...] = (),
  ) -> flat_scene.Environment:
    robot_bodies: list[str] = []
    grasp_sites: list[str] = []
    for robot in robots:
      robot_bodies.extend(robot.root_bodies)
      grasp_sites.extend(robot.grasp_sites)
    env_config.device_layer.devices[BOX_TAPING_DEVICE] = flat_scene.Component(
        BoxTapingDevice,
        task_config=scene_info.task_config,
        robot_bodies=tuple(robot_bodies),
        grasp_sites=tuple(grasp_sites),
    ).mark_privileged()
    env_config.episode_length_secs = (
        float(scene_info.config.duration_seconds)
        if self.episode_length_secs is None
        else self.episode_length_secs
    )
    env_config.nan_termination = True
    env_config.task_layer.terminations["success"] = flat_scene.Term(
        _terminate_on_flag, key=f"{BOX_TAPING_DEVICE}/success"
    )
    env_config.task_layer.terminations["failure"] = flat_scene.Term(
        _terminate_on_flag, key=f"{BOX_TAPING_DEVICE}/failure"
    )
    return evaluation.add_eval_metrics(
        env_config, feature_prefix=BOX_TAPING_DEVICE
    )
