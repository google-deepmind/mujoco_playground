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

"""Tests for the manipulation environments."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jp

from mujoco import mjx
import numpy as np

from mujoco_playground._src import manipulation


class TestSuite(parameterized.TestCase):
  """Tests for the manipulation environments."""

  @parameterized.named_parameters(
      {"testcase_name": f"test_can_create_{env_name}", "env_name": env_name}
      for env_name in manipulation.ALL_ENVS
  )
  def test_can_create_all_environments(self, env_name: str) -> None:
    config = manipulation.get_default_config(env_name)
    overrides = {"impl": "jax"} if "impl" in config else {}
    env = manipulation.load(env_name, config_overrides=overrides)
    state = jax.jit(env.reset)(jax.random.PRNGKey(42))
    state = jax.jit(env.step)(state, jp.zeros(env.action_size))
    self.assertIsNotNone(state)
    obs_shape = jax.tree_util.tree_map(lambda x: x.shape, state.obs)
    obs_shape = obs_shape[0] if isinstance(obs_shape, tuple) else obs_shape
    self.assertEqual(obs_shape, env.observation_size)
    self.assertFalse(jp.isnan(state.data.qpos).any())

  def _randomize(self, env_name: str):
    config = manipulation.get_default_config(env_name)
    overrides = {"impl": "jax"} if "impl" in config else {}
    env = manipulation.load(env_name, config_overrides=overrides)
    model = mjx.put_model(env.mj_model, impl="jax")
    rng = jax.random.split(jax.random.PRNGKey(0), 32)
    randomized, _ = manipulation.get_domain_randomizer(env_name)(model, rng)
    return env.mj_model, randomized

  @parameterized.parameters(
      "LeapCubeReorient", "LeapCubeRotateZAxis", "AeroCubeRotateZAxis"
  )
  def test_hand_cube_mass_is_randomized(self, env_name: str) -> None:
    mj_model, model = self._randomize(env_name)
    cube = mj_model.body("cube").id
    mass_scale = model.body_mass[:, cube] / mj_model.body_mass[cube]
    inertia_scale = (
        model.body_inertia[:, cube, 0] / mj_model.body_inertia[cube, 0]
    )
    self.assertGreater(np.ptp(mass_scale), 0.1)
    np.testing.assert_allclose(mass_scale, inertia_scale, rtol=1e-4)

  def test_aero_hand_cube_friction_is_randomized(self) -> None:
    mj_model, model = self._randomize("AeroCubeRotateZAxis")
    cube = np.array(model.geom_friction[:, mj_model.geom("cube").id, 0])
    tip = np.array(model.geom_friction[:, mj_model.geom("if_tip").id, 0])
    self.assertGreater(np.ptp(cube), 0.1)
    self.assertBetween(cube.min(), 0.1, 0.5)
    self.assertBetween(cube.max(), 0.1, 0.5)
    # The cube and the fingertips use independent samples.
    self.assertLess(abs(np.corrcoef(cube, tip)[0, 1]), 0.9)


if __name__ == "__main__":
  absltest.main()
