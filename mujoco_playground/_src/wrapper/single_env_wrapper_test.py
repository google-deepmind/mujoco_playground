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

"""Tests for SingleEnvWrapper."""

from absl.testing import absltest
import dm_env
from dm_env import specs
from mujoco_playground._src.wrapper import single_env_wrapper
import numpy as np


class FakeBatchedEnv:

  def __init__(self):
    self.custom_attr = "custom_value"

  def reset_with_options(self, *, options=None):
    return dm_env.TimeStep(
        step_type=dm_env.StepType.FIRST,
        reward=np.array([0.0]),
        discount=np.array([1.0]),
        observation={"obs": np.array([[1.0, 2.0]])},
    )

  def default_reset_options(self):
    return {"opt": 123}

  def step(self, action):
    return dm_env.TimeStep(
        step_type=dm_env.StepType.MID,
        reward=np.array([1.0]),
        discount=np.array([0.9]),
        observation={"obs": np.array([[3.0, 4.0]])},
    )

  def action_spec(self):
    return specs.Array(shape=(1, 2), dtype=np.float32, name="action")

  def timestep_spec(self):
    return dm_env.TimeStep(
        step_type=None,
        reward=specs.Array(shape=(1,), dtype=np.float32),
        discount=specs.Array(shape=(1,), dtype=np.float32),
        observation={"obs": specs.Array(shape=(1, 2), dtype=np.float32)},
    )


class SingleEnvWrapperTest(absltest.TestCase):

  def test_single_env_wrapper_unwrapped(self):
    base_env = FakeBatchedEnv()
    wrapped_env = single_env_wrapper.SingleEnvWrapper(base_env)
    self.assertIs(wrapped_env.unwrapped, base_env)

  def test_single_env_wrapper_squeezes_batch_dims(self):
    base_env = FakeBatchedEnv()
    wrapped_env = single_env_wrapper.SingleEnvWrapper(base_env)

    # Test reset_with_options squeezes batch dim
    ts = wrapped_env.reset_with_options(options=None)
    self.assertEqual(ts.reward, 0.0)
    self.assertEqual(ts.discount, 1.0)
    self.assertEqual(ts.observation["obs"].shape, (2,))

    # Test step squeezes observation and adds batch dim to action
    action = np.array([0.5, 0.5])
    ts_step = wrapped_env.step(action)
    self.assertEqual(ts_step.reward, 1.0)
    self.assertEqual(ts_step.observation["obs"].shape, (2,))

    # Test timestep_spec squeezes leading batch dim
    spec = wrapped_env.timestep_spec()
    self.assertEqual(spec.observation["obs"].shape, (2,))

  def test_single_env_wrapper_squeezes_action_spec(self):
    wrapped_env = single_env_wrapper.SingleEnvWrapper(FakeBatchedEnv())

    # step() takes unbatched actions, so the spec has to describe them.
    spec = wrapped_env.action_spec()
    self.assertEqual(spec.shape, (2,))
    self.assertEqual(spec.name, "action")
    spec.validate(np.array([0.5, 0.5], dtype=np.float32))


if __name__ == "__main__":
  absltest.main()
