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
from unittest import mock

from absl.testing import absltest
import dm_env
from dm_env import specs
from mujoco_playground import evaluation
from mujoco_playground._src.evaluation import run
from mujoco_playground._src.evaluation import runner
import numpy as np
from reaf.simulation.torch import environment
import torch


def _fake_env(action_spec: object = None) -> environment.Environment:
  env = mock.create_autospec(environment.Environment, instance=True)
  env.xpu_device = "cpu"
  env.action_spec.return_value = (
      action_spec
      if action_spec is not None
      else {
          "arm": specs.BoundedArray(
              shape=(1, 3), dtype=np.float32, minimum=-0.5, maximum=0.5
          ),
          "free": specs.Array(shape=(1, 2), dtype=np.float32),
      }
  )
  return env


class RunTest(absltest.TestCase):

  def test_launch_viewer_forwards_policy_and_options(self) -> None:
    env = _fake_env()
    policy = run.make_zero_policy(env)
    fake_viewer = mock.Mock()
    with mock.patch.object(
        run.importlib, "import_module", return_value=fake_viewer
    ) as import_mock:
      run.launch_viewer(
          env,
          policy,
          instruction="Insert plug.",
          port=8123,
          gfx="web",
      )

    import_mock.assert_called_once_with("reaf.simulation.torch.viewer")
    fake_viewer.launch.assert_called_once()
    args, kwargs = fake_viewer.launch.call_args
    self.assertIs(args[0], env)
    self.assertIs(kwargs["policy"], policy)
    self.assertEqual(kwargs["gfx"], "web")
    self.assertEqual(kwargs["http_port"], 8123)
    self.assertEqual(kwargs["initial_instruction"], "Insert plug.")

  def test_policy_factories(self) -> None:
    env = _fake_env()
    timestep = dm_env.TimeStep(
        step_type=dm_env.StepType.FIRST,
        reward=None,
        discount=None,
        observation={},
    )
    zero_policy = run.make_zero_policy(env)
    (zero_action, extra), _ = zero_policy.step(
        timestep, zero_policy.initial_state()
    )
    self.assertEqual(extra, {})
    self.assertIsInstance(zero_action, Mapping)
    assert isinstance(zero_action, Mapping)
    zero_arm, zero_free = zero_action["arm"], zero_action["free"]
    assert isinstance(zero_arm, torch.Tensor)
    assert isinstance(zero_free, torch.Tensor)
    self.assertTrue(torch.all(zero_arm == 0.0))
    self.assertTrue(torch.all(zero_free == 0.0))

    rand_policy = run.make_random_policy(env, seed=42)
    (rand_action, _), _ = rand_policy.step(
        timestep, rand_policy.initial_state()
    )
    self.assertIsInstance(rand_action, Mapping)
    assert isinstance(rand_action, Mapping)
    arm, free = rand_action["arm"], rand_action["free"]
    assert isinstance(arm, torch.Tensor) and isinstance(free, torch.Tensor)
    self.assertTrue(torch.all(arm >= -0.5))
    self.assertTrue(torch.all(arm <= 0.5))
    self.assertTrue(torch.all(free >= -1.0))
    self.assertTrue(torch.all(free <= 1.0))

    # Leaf action_spec (e.g. custom ActionSpaceAdapter).
    leaf_env = _fake_env(
        specs.BoundedArray(
            shape=(1, 2), dtype=np.float32, minimum=-0.25, maximum=0.25
        )
    )
    (leaf_zero, _), _ = run.make_zero_policy(leaf_env).step(timestep, ())
    assert isinstance(leaf_zero, torch.Tensor)
    self.assertTrue(torch.all(leaf_zero == 0.0))
    (leaf_rand, _), _ = run.make_random_policy(leaf_env, seed=0).step(
        timestep, ()
    )
    assert isinstance(leaf_rand, torch.Tensor)
    self.assertTrue(torch.all(leaf_rand >= -0.25))
    self.assertTrue(torch.all(leaf_rand <= 0.25))

  def test_formatters(self) -> None:
    eval_specs = {
        "task_a": evaluation.EvalSpec(
            id="task_a", config_fn=mock.Mock(), description="First task."
        ),
        "task_b": evaluation.EvalSpec(
            id="task_b", config_fn=mock.Mock(), description="Second task."
        ),
    }
    self.assertEqual(run.format_eval_list({}), "(no evaluations registered)")
    listed = run.format_eval_list(eval_specs)
    self.assertIn("task_a  First task.", listed)
    self.assertIn("task_b  Second task.", listed)

    summary = runner.EvalSummary(
        episodes=2,
        success_rate=0.5,
        failure_rate=0.0,
        mean_final_progress=0.75,
        mean_max_progress=0.8,
        mean_episode_steps=50.0,
    )
    formatted = run.format_summary(
        "test/task_a", summary, num_envs=16, wall_time_secs=2.0
    )
    self.assertIn("eval_id:             test/task_a", formatted)
    self.assertIn("num_envs:            16", formatted)
    self.assertIn("50.0%", formatted)
    self.assertIn("2.00s (1.0 ep/s, 50 steps/s)", formatted)


if __name__ == "__main__":
  absltest.main()
