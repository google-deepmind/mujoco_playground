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

from absl.testing import absltest
import dm_env
from gdm_robotics.interfaces import policy as gdmr_policy
from gdm_robotics.interfaces import types as gdmr_types
import mujoco
from mujoco_playground import evaluation
from mujoco_playground._src.evaluation import runner
from reaf.simulation.torch import environment
from reaf.simulation.torch import flat_scene
import torch

_EMPTY_XML = "<mujoco><worldbody/></mujoco>"
_CONTROL_DT = 0.02


class _EmptyPolicy(gdmr_policy.Policy[torch.Tensor]):
  """Minimal stateless policy returning an empty action dict."""

  def __init__(self) -> None:
    self.step_calls = 0
    self.step_types: list[list[int]] = []

  def initial_state(self) -> tuple[()]:
    return ()

  def step(
      self,
      timestep: dm_env.TimeStep,
      prev_state: gdmr_types.StateStructure[torch.Tensor],
  ) -> tuple[
      tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]],
      gdmr_types.StateStructure[torch.Tensor],
  ]:
    self.step_types.append(
        torch.as_tensor(timestep.step_type).reshape(-1).tolist()
    )
    self.step_calls += 1
    return ({}, {}), prev_state

  def step_spec(self, timestep_spec: gdmr_types.TimeStepSpec) -> tuple[
      tuple[
          dict[str, gdmr_types.UnboundedArraySpec],
          dict[str, gdmr_types.UnboundedArraySpec],
      ],
      tuple[()],
  ]:
    del timestep_spec
    return (({}, {}), ())


def _batched_env(
    limits: list[int],
    *,
    successes: list[float],
    failures: list[float] | None = None,
) -> environment.Environment:
  """Builds a real CPU-Warp reaf-sim env with per-world episode lengths."""
  nworld = len(limits)
  limit_secs = torch.tensor(limits, dtype=torch.float32) * _CONTROL_DT - 1e-3
  succ_mask = torch.tensor(successes, dtype=torch.float32) > 0.5
  fail_mask = (
      torch.tensor(failures, dtype=torch.float32) > 0.5
      if failures is not None
      else torch.zeros(nworld, dtype=torch.bool)
  )

  def _cfg() -> flat_scene.Environment:
    cfg = flat_scene.Environment(
        base_scene=mujoco.MjSpec.from_string(_EMPTY_XML),
        sim=flat_scene.Sim(
            nworld=nworld,
            xpu_device="cpu",
            impl="warp",
            simulation_timestep=0.01,
            control_timestep=_CONTROL_DT,
        ),
        episode_length_secs=10.0,
    )
    cfg.task_layer.terminations["limit"] = flat_scene.Term(
        lambda features: features["time"].reshape(-1) >= limit_secs
    )
    return evaluation.add_eval_metrics(
        cfg,
        success=lambda features: (
            (features["time"].reshape(-1) >= limit_secs) & succ_mask
        ),
        failure=lambda features: (
            (features["time"].reshape(-1) >= limit_secs) & fail_mask
        ),
    )

  return evaluation.build_env(
      evaluation.EvalSpec(id="test/batched", config_fn=_cfg)
  )


class RunnerTest(absltest.TestCase):

  def test_run_episodes_slot_refill_avoids_wave_stalls_and_bias(self) -> None:
    env = _batched_env(limits=[2, 6], successes=[1.0, 0.0])
    policy = _EmptyPolicy()
    summary = runner.run_episodes(env, policy, episodes=4)
    # World 0 finishes at steps 2, 5, 8 (with LAST -> FIRST auto-reset on steps
    # 3 and 6); world 1 finishes once at step 6.
    self.assertEqual(policy.step_calls, 8)
    self.assertEqual(
        [st[0] for st in policy.step_types],
        [
            dm_env.StepType.FIRST,
            dm_env.StepType.MID,
            dm_env.StepType.LAST,
            dm_env.StepType.FIRST,
            dm_env.StepType.MID,
            dm_env.StepType.LAST,
            dm_env.StepType.FIRST,
            dm_env.StepType.MID,
        ],
    )
    self.assertEqual(env.auto_reset_mode, environment.AutoResetMode.SYNC)
    self.assertEqual(summary.episodes, 4)
    self.assertAlmostEqual(summary.success_rate, 0.75)
    self.assertAlmostEqual(summary.failure_rate, 0.0)
    self.assertAlmostEqual(summary.mean_episode_steps, (2 + 2 + 2 + 6) / 4.0)

  def test_run_episodes_non_multiple_of_nworld(self) -> None:
    env = _batched_env(limits=[2, 2], successes=[1.0, 0.0])
    summary = runner.run_episodes(env, _EmptyPolicy(), episodes=3)
    self.assertEqual(summary.episodes, 3)
    self.assertAlmostEqual(summary.success_rate, 2.0 / 3.0)
    self.assertAlmostEqual(summary.mean_episode_steps, 2.0)

  def test_run_episodes_fewer_episodes_than_worlds(self) -> None:
    env = _batched_env(limits=[2, 4, 6], successes=[1.0, 0.0, 0.0])
    policy = _EmptyPolicy()
    summary = runner.run_episodes(env, policy, episodes=1)
    self.assertEqual(policy.step_calls, 2)
    self.assertEqual(summary.episodes, 1)
    self.assertAlmostEqual(summary.success_rate, 1.0)
    self.assertAlmostEqual(summary.mean_episode_steps, 2.0)

  def test_run_episodes_masks_success_by_failure_per_world(self) -> None:
    env = _batched_env(
        limits=[2, 2],
        successes=[1.0, 1.0],
        failures=[1.0, 0.0],
    )
    summary = runner.run_episodes(env, _EmptyPolicy(), episodes=2)
    self.assertAlmostEqual(summary.success_rate, 0.5)
    self.assertAlmostEqual(summary.failure_rate, 0.5)
    self.assertAlmostEqual(summary.mean_episode_steps, 2.0)

  def test_run_episodes_validation(self) -> None:
    env = _batched_env(limits=[2], successes=[1.0])
    with self.assertRaisesRegex(ValueError, "episodes must be positive"):
      runner.run_episodes(env, _EmptyPolicy(), episodes=0)


if __name__ == "__main__":
  absltest.main()
