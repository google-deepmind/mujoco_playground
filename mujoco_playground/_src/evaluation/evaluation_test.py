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

from collections.abc import Mapping
import functools

from absl.testing import absltest
from dm_env import specs
import mujoco
from mujoco_playground import evaluation
from mujoco_playground.tasks.manipulation.pick_cube import mdp as pick_cube_mdp
from mujoco_playground.tasks.manipulation.pick_cube.so101 import task as so101_pick_cube
from reaf.simulation.torch import device as device_base
from reaf.simulation.torch import flat_scene
from reaf.simulation.torch import simulator as simulator_module
import torch


def _minimal_scene() -> flat_scene.Environment:
  """Returns a tiny CPU scene config."""
  spec = mujoco.MjSpec.from_string("""
      <mujoco model="eval_test">
        <worldbody>
          <body name="box" pos="0 0 0.5">
            <geom type="box" size="0.05 0.05 0.05"/>
          </body>
        </worldbody>
      </mujoco>
  """)
  return flat_scene.Environment(
      base_scene=spec,
      sim=flat_scene.Sim(
          nworld=1,
          xpu_device="cpu",
          impl="cpp",
          simulation_timestep=0.005,
          control_timestep=0.02,
      ),
      observation_adapter={
          "time": flat_scene.ObsGroup(
              terms={
                  "time": (
                      flat_scene.Obs("time").configure(
                          output_shape=(1,), dtype="float32"
                      )
                  )
              }
          )
      },
  )


def _short_scene() -> flat_scene.Environment:
  """Returns the tiny scene with 80 ms episodes."""
  cfg = _minimal_scene()
  cfg.episode_length_secs = 0.08
  return cfg


def _time_reached(
    features: Mapping[str, torch.Tensor], *, threshold_secs: float
) -> torch.Tensor:
  return features["time"].reshape(-1) >= threshold_secs


class _GoalDevice(device_base.Device):
  """Minimal device emitting `<name>/success` and optional failure/progress."""

  def __init__(
      self,
      *,
      name: str = "goal",
      nworld: int = 1,
      xpu_device: str = "cpu",
      threshold_secs: float = 0.059,
      include_all: bool = True,
  ) -> None:
    self._name = name
    self._threshold_secs = threshold_secs
    self._include_all = include_all
    self._success = torch.zeros(nworld, dtype=torch.bool, device=xpu_device)
    self._failure = torch.zeros(nworld, dtype=torch.bool, device=xpu_device)
    self._progress = torch.zeros(nworld, dtype=torch.float32, device=xpu_device)

  @property
  def name(self) -> str:
    return self._name

  def reset(
      self,
      simulator: simulator_module.Simulator,
      env_mask: torch.Tensor | None = None,
  ) -> None:
    del simulator
    if env_mask is None:
      self._success.zero_()
      self._failure.zero_()
      self._progress.zero_()
    else:
      self._success.masked_fill_(env_mask, False)
      self._failure.masked_fill_(env_mask, False)
      self._progress.masked_fill_(env_mask, 0.0)

  def on_step(self, simulator: simulator_module.Simulator) -> None:
    t = simulator.data.time.reshape(-1)
    self._success.copy_(t >= self._threshold_secs)
    self._progress.copy_((t / self._threshold_secs).clamp(max=1.0))

  def substep_measurements_spec(self) -> Mapping[str, specs.Array]:
    out = {f"{self._name}/success": specs.Array(shape=(), dtype=bool)}
    if self._include_all:
      out[f"{self._name}/failure"] = specs.Array(shape=(), dtype=bool)
      out[f"{self._name}/progress"] = specs.Array(shape=(), dtype="float32")
    return out

  def get_measurements(
      self, simulator: simulator_module.Simulator
  ) -> Mapping[str, torch.Tensor]:
    del simulator
    out = {f"{self._name}/success": self._success}
    if self._include_all:
      out[f"{self._name}/failure"] = self._failure
      out[f"{self._name}/progress"] = self._progress
    return out


class EvaluationTest(absltest.TestCase):

  def test_build_env_rejects_missing_eval_metric(self) -> None:
    spec = evaluation.EvalSpec(id="test/none", config_fn=_minimal_scene)
    with self.assertRaisesRegex(
        evaluation.EvalContractError, "missing required eval metric"
    ):
      evaluation.build_env(spec)

  def test_build_env_rejects_missing_feature_key(self) -> None:
    def cfg_fn() -> flat_scene.Environment:
      return evaluation.add_eval_metrics(_minimal_scene(), device="goal")

    spec = evaluation.EvalSpec(id="test/missing_key", config_fn=cfg_fn)
    with self.assertRaisesRegex(
        evaluation.EvalContractError, "missing required eval feature"
    ):
      evaluation.build_env(spec)

  def test_explicit_missing_failure_or_progress_key_raises(self) -> None:
    def bad_failure_cfg() -> flat_scene.Environment:
      return evaluation.add_eval_metrics(
          _short_scene(),
          success=functools.partial(_time_reached, threshold_secs=0.05),
          failure="typo/failure",
      )

    def bad_progress_cfg() -> flat_scene.Environment:
      return evaluation.add_eval_metrics(
          _short_scene(),
          success=functools.partial(_time_reached, threshold_secs=0.05),
          progress="typo/progress",
      )

    for label, cfg_fn, missing_key in (
        ("failure", bad_failure_cfg, "typo/failure"),
        ("progress", bad_progress_cfg, "typo/progress"),
    ):
      with self.subTest(signal=label):
        spec = evaluation.EvalSpec(id=f"test/{label}", config_fn=cfg_fn)
        with self.assertRaisesRegex(evaluation.EvalContractError, missing_key):
          evaluation.build_env(spec)
        raw_env = flat_scene.build_env(cfg_fn())
        raw_env.reset()
        with self.assertRaises(KeyError):
          raw_env.step({})

  def test_device_prefix_requires_all_three_keys(self) -> None:
    def partial_cfg() -> flat_scene.Environment:
      cfg = _short_scene()
      cfg.device_layer.devices["goal"] = flat_scene.Component(
          _GoalDevice, threshold_secs=0.059, include_all=False
      )
      return evaluation.add_eval_metrics(cfg, device="goal")

    with self.assertRaisesRegex(
        evaluation.EvalContractError, "goal/failure.*goal/progress"
    ):
      evaluation.build_env(
          evaluation.EvalSpec(id="test/partial_device", config_fn=partial_cfg)
      )

    def full_cfg() -> flat_scene.Environment:
      cfg = _short_scene()
      cfg.device_layer.devices["goal"] = flat_scene.Component(
          _GoalDevice, threshold_secs=0.059, include_all=True
      )
      return evaluation.add_eval_metrics(cfg, device="goal")

    env = evaluation.build_env(
        evaluation.EvalSpec(id="test/full_device", config_fn=full_cfg)
    )
    ts = env.reset()
    while not bool(ts.last()):
      ts = env.step({})

    self.assertEqual(
        evaluation.get_episode_metrics(env, ts.last()),
        evaluation.EvalMetrics(
            success=True,
            failure=False,
            final_progress=1.0,
            max_progress=1.0,
        ),
    )

  def test_add_eval_metrics_rejects_overwrite_and_empty_args(self) -> None:
    cfg = _short_scene()
    with self.assertRaisesRegex(ValueError, "Provide either"):
      evaluation.add_eval_metrics(cfg)

    evaluation.add_eval_metrics(
        cfg, success=functools.partial(_time_reached, threshold_secs=0.05)
    )
    with self.assertRaisesRegex(ValueError, "already defines"):
      evaluation.add_eval_metrics(
          cfg, success=functools.partial(_time_reached, threshold_secs=0.05)
      )

  def test_get_episode_metrics_rejects_env_without_eval_metrics(self) -> None:
    env = flat_scene.build_env(_minimal_scene())
    with self.assertRaisesRegex(
        evaluation.EvalContractError, "missing required eval metric"
    ):
      evaluation.get_episode_metrics(env)

  def test_add_eval_metrics_wires_only_provided_signals(self) -> None:
    def cfg_fn() -> flat_scene.Environment:
      return evaluation.add_eval_metrics(
          _short_scene(),
          success=functools.partial(_time_reached, threshold_secs=0.059),
      )

    spec = evaluation.EvalSpec(
        id="test/success_fn",
        config_fn=cfg_fn,
        description="Reach 60 ms.",
    )
    env = evaluation.build_env(spec)
    seen_obs_keys: set[str] = set()
    ts = env.reset()
    steps = 0
    while not bool(ts.last()):
      seen_obs_keys.update(ts.observation.keys())
      ts = env.step({})
      steps += 1

    raw = env.task_layer.get_episode_metrics(
        torch.ones(1, dtype=torch.bool, device=env.xpu_device)
    )
    self.assertEqual(set(raw.keys()), {evaluation.SUCCESS_KEY})

    metrics = evaluation.get_episode_metrics(env, ts.last())
    self.assertEqual(steps, 4)
    self.assertNotIn(evaluation.SUCCESS_KEY, evaluation.get_feature_keys(env))
    self.assertNotIn(evaluation.SUCCESS_KEY, seen_obs_keys)
    self.assertEqual(
        metrics,
        evaluation.EvalMetrics(
            success=True,
            failure=False,
            final_progress=1.0,
            max_progress=1.0,
        ),
    )

  def test_fallback_progress_reflects_failure_masked_success(self) -> None:
    def cfg_fn() -> flat_scene.Environment:
      return evaluation.add_eval_metrics(
          _short_scene(),
          success=functools.partial(_time_reached, threshold_secs=0.075),
          failure=lambda f: (
              (f["time"].reshape(-1) >= 0.035)
              & (f["time"].reshape(-1) <= 0.045)
          ),
      )

    env = evaluation.build_env(
        evaluation.EvalSpec(id="test/fallback_progress", config_fn=cfg_fn)
    )
    ts = env.reset()
    while not bool(ts.last()):
      ts = env.step({})

    self.assertEqual(
        evaluation.get_episode_metrics(env, ts.last()),
        evaluation.EvalMetrics(
            success=False,
            failure=True,
            final_progress=0.0,
            max_progress=0.0,
        ),
    )

  def test_failure_latches_and_masks_success_with_peak_progress(self) -> None:
    def cfg_fn() -> flat_scene.Environment:
      # Progress peaks at step 2 (t=0.04s -> 0.8), drops to 0.3 at step 4;
      # failure triggers at step 2 (t=0.04s) while success becomes true at
      # step 4 (t=0.08s), and failure still forces success=False.
      return evaluation.add_eval_metrics(
          _short_scene(),
          success=functools.partial(_time_reached, threshold_secs=0.075),
          failure=lambda f: (
              (f["time"].reshape(-1) >= 0.035)
              & (f["time"].reshape(-1) <= 0.045)
          ),
          progress=lambda f: torch.where(
              f["time"].reshape(-1) <= 0.045, 0.8, 0.3
          ),
      )

    spec = evaluation.EvalSpec(id="test/failure_mask", config_fn=cfg_fn)
    env = evaluation.build_env(spec)
    ts = env.reset()
    while not bool(ts.last()):
      ts = env.step({})

    metrics = evaluation.get_episode_metrics(env, ts.last())

    self.assertFalse(metrics.success)
    self.assertTrue(metrics.failure)
    self.assertAlmostEqual(metrics.final_progress, 0.3, places=5)
    self.assertAlmostEqual(metrics.max_progress, 0.8, places=5)

  def test_get_episode_metrics_validates_mask(self) -> None:
    def cfg_fn() -> flat_scene.Environment:
      return evaluation.add_eval_metrics(
          _short_scene(),
          success=functools.partial(_time_reached, threshold_secs=0.05),
      )

    env = evaluation.build_env(
        evaluation.EvalSpec(id="test/mask", config_fn=cfg_fn)
    )
    self.assertFalse(evaluation.get_episode_metrics(env, True).success)
    with self.assertRaisesRegex(ValueError, "exactly 1 world"):
      evaluation.get_episode_metrics(env, False)
    with self.assertRaisesRegex(ValueError, "exactly 1 world"):
      evaluation.get_episode_metrics(env, torch.tensor([False]))
    with self.assertRaisesRegex(ValueError, "Expected done_mask of shape"):
      evaluation.get_episode_metrics(env, torch.tensor([True, False]))

  def test_so101_pick_cube_eval_example(self) -> None:
    def cfg_fn() -> flat_scene.Environment:
      cfg = so101_pick_cube.so101_pick_cube_env()
      for group in cfg.observation_adapter.values():
        group.enable_noise = False
      return evaluation.add_eval_metrics(
          cfg,
          success=functools.partial(
              pick_cube_mdp.reward_success, distance_threshold=0.05
          ),
      )

    spec = evaluation.EvalSpec(
        id="playground/SO101PickCube",
        config_fn=cfg_fn,
        description="Pick up the cube and bring it to the target.",
    )
    env = evaluation.build_env(spec, nworld=1, device="cpu", impl="cpp")
    zero_action = {
        k: torch.zeros(s.shape, dtype=torch.float32)
        for k, s in env.action_spec().items()
    }
    ts = env.reset()
    seen_obs_keys = set(ts.observation.keys())
    for _ in range(3):
      ts = env.step(zero_action)
      seen_obs_keys.update(ts.observation.keys())

    metrics = evaluation.get_episode_metrics(env)

    self.assertNotIn(evaluation.SUCCESS_KEY, evaluation.get_feature_keys(env))
    self.assertNotIn(evaluation.SUCCESS_KEY, seen_obs_keys)
    self.assertFalse(metrics.success)


if __name__ == "__main__":
  absltest.main()
