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

"""Checks that Taku costumes are visual only."""

from absl.testing import absltest
import mujoco
from mujoco_playground.robots.dyna_taku.sim import laundry
from mujoco_playground.robots.dyna_taku.sim import scene
from mujoco_playground.robots.dyna_taku.sim import wardrobe
import numpy as np


class WardrobeTest(absltest.TestCase):

  def test_costumes_preserve_robot(self) -> None:
    original = scene.taku()
    baseline = original.compile()
    for outfit in wardrobe.OUTFITS:
      with self.subTest(outfit=outfit):
        spec = original.copy()
        wardrobe.dress(spec, outfit)
        model = spec.compile()
        self.assertGreater(model.ngeom, baseline.ngeom)
        self.assertEqual(model.nu, baseline.nu)
        for field in (
            "body_mass",
            "body_inertia",
            "body_ipos",
            "key_qpos",
            "jnt_range",
        ):
          np.testing.assert_allclose(
              getattr(model, field), getattr(baseline, field)
          )
        contacts = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        original_contacts = (baseline.geom_contype != 0) | (
            baseline.geom_conaffinity != 0
        )
        for field in (
            "geom_type",
            "geom_size",
            "geom_pos",
            "geom_quat",
            "geom_bodyid",
        ):
          np.testing.assert_allclose(
              getattr(model, field)[contacts],
              getattr(baseline, field)[original_contacts],
          )

  def test_costume_in_laundry_scene(self) -> None:
    spec = laundry.laundry_scene()
    baseline = spec.compile()
    wardrobe.dress(spec, "chef")
    model = spec.compile()
    np.testing.assert_array_equal(model.key_qpos, baseline.key_qpos)
    self.assertGreater(model.ngeom, baseline.ngeom)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_step(model, data)
    self.assertTrue(np.isfinite(data.qpos).all())

  def test_rejects_unknown_outfit(self) -> None:
    with self.assertRaisesRegex(ValueError, "Unknown outfit"):
      wardrobe.dress(mujoco.MjSpec(), "unknown")


if __name__ == "__main__":
  absltest.main()
