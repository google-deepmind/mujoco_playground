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

"""Batched evaluation rollout runner."""

import dataclasses

from gdm_robotics.interfaces import policy as gdmr_policy
from gdm_robotics.interfaces import types as gdmr_types
from mujoco_playground._src.evaluation import evaluation
from reaf.simulation.torch import environment
import torch


@dataclasses.dataclass(frozen=True)
class EvalSummary:
  """Aggregate metrics across one or more evaluation episodes."""

  episodes: int
  success_rate: float
  failure_rate: float
  mean_final_progress: float
  mean_max_progress: float
  mean_episode_steps: float


class _EpisodeTotals:
  """Per-world running sums of completed-episode metrics on device."""

  def __init__(self, nworld: int, device: str | torch.device) -> None:
    self.success_sum = torch.zeros(nworld, dtype=torch.float32, device=device)
    self.failure_sum = torch.zeros(nworld, dtype=torch.float32, device=device)
    self.final_progress_sum = torch.zeros(
        nworld, dtype=torch.float32, device=device
    )
    self.max_progress_sum = torch.zeros(
        nworld, dtype=torch.float32, device=device
    )
    self.steps_sum = torch.zeros(nworld, dtype=torch.float32, device=device)

  def record_done_episodes(
      self,
      env: environment.Environment,
      done: torch.Tensor,
      steps: torch.Tensor,
  ) -> None:
    """Records episode-end metrics only for worlds where `done` is True."""
    ep = env.task_layer.get_episode_metrics(reduce=False)
    raw_succ = ep[evaluation.SUCCESS_KEY]
    if evaluation.FAILURE_KEY in ep:
      fail = ep[evaluation.FAILURE_KEY] > 0.5
    else:
      fail = torch.zeros_like(raw_succ, dtype=torch.bool)
    succ = (raw_succ > 0.5) & ~fail
    prog = (
        ep[evaluation.PROGRESS_KEY]
        if evaluation.PROGRESS_KEY in ep
        else succ.to(torch.float32)
    )
    max_prog = (
        ep[evaluation.MAX_PROGRESS_KEY]
        if evaluation.MAX_PROGRESS_KEY in ep
        else prog
    )
    done_f = done.to(torch.float32)
    self.success_sum += succ.to(torch.float32) * done_f
    self.failure_sum += fail.to(torch.float32) * done_f
    self.final_progress_sum += prog.to(torch.float32) * done_f
    self.max_progress_sum += max_prog.to(torch.float32) * done_f
    self.steps_sum += steps.to(torch.float32) * done_f


def _update_active_slots(
    done: torch.Tensor,
    active: torch.Tensor,
    steps: torch.Tensor,
    started: int,
    remaining_active: int,
    total_episodes: int,
) -> tuple[int, int]:
  """Deactivates finished worlds and schedules remaining episodes in-place."""
  done_ids = done.nonzero(as_tuple=False).reshape(-1)
  n_done = int(done_ids.numel())
  active[done] = False
  n_refill = min(n_done, total_episodes - started)
  remaining_active += n_refill - n_done
  if n_refill > 0:
    refill = torch.zeros_like(active)
    refill[done_ids[:n_refill]] = True
    active[refill] = True
    started += n_refill
    steps[refill] = 0
  return started, remaining_active


def run_episodes(
    env: environment.Environment,
    policy: gdmr_policy.Policy[gdmr_types.PolicyDataType],
    *,
    episodes: int | None = None,
) -> EvalSummary:
  """Runs evaluation episodes in parallel across `env.nworld` worlds.

  Finished worlds auto-reset under `AutoResetMode.SYNC` until `episodes`
  episodes have started, then remaining active worlds run to completion so
  varying episode lengths do not bias the summary. Temporarily sets
  `env.auto_reset_mode = AutoResetMode.SYNC` during rollout and restores it on
  exit.

  Args:
    env: Environment exposing `eval/success` on `task_layer`.
    policy: `gdm_robotics.interfaces.policy.Policy` stepped with batched
      `dm_env.TimeStep`s following `FIRST -> MID* -> LAST -> FIRST`.
    episodes: Total number of episodes to run. Defaults to `env.nworld`.

  Returns:
    An `EvalSummary` aggregated over `episodes`.
  """
  total_episodes = env.nworld if episodes is None else episodes
  if total_episodes <= 0:
    raise ValueError(f"episodes must be positive, got {total_episodes}.")
  evaluation.validate_eval_env(env)

  device = env.xpu_device
  nworld = env.nworld
  totals = _EpisodeTotals(nworld, device)

  prev_auto_reset = env.auto_reset_mode
  env.auto_reset_mode = environment.AutoResetMode.SYNC
  try:
    timestep = env.reset()
    policy_state = policy.initial_state()
    started = min(nworld, total_episodes)
    remaining_active = started
    active = torch.arange(nworld, device=device) < started
    steps = torch.zeros(nworld, dtype=torch.int32, device=device)

    while remaining_active > 0:
      was_last = torch.as_tensor(
          timestep.last(), dtype=torch.bool, device=device
      ).reshape(nworld)
      (action, _), policy_state = policy.step(timestep, policy_state)
      timestep = env.step(action)
      steps += (active & ~was_last).to(torch.int32)
      done = active & torch.as_tensor(
          timestep.last(), dtype=torch.bool, device=device
      ).reshape(nworld)
      if done.any():
        totals.record_done_episodes(env, done, steps)
        started, remaining_active = _update_active_slots(
            done, active, steps, started, remaining_active, total_episodes
        )
  finally:
    env.auto_reset_mode = prev_auto_reset

  return EvalSummary(
      episodes=total_episodes,
      success_rate=float(totals.success_sum.sum().item()) / total_episodes,
      failure_rate=float(totals.failure_sum.sum().item()) / total_episodes,
      mean_final_progress=(
          float(totals.final_progress_sum.sum().item()) / total_episodes
      ),
      mean_max_progress=(
          float(totals.max_progress_sum.sum().item()) / total_episodes
      ),
      mean_episode_steps=float(totals.steps_sum.sum().item()) / total_episodes,
  )
