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

"""Tests for the Taku laundry scene."""

from absl.testing import absltest
import mujoco
from mujoco_playground.robots.dyna_taku.sim import constant
from mujoco_playground.robots.dyna_taku.sim import laundry
from mujoco_playground.robots.dyna_taku.sim import scene
import numpy as np


class LaundryTest(absltest.TestCase):

  def test_preserves_taku_home_and_actuators(self) -> None:
    robot = scene.taku().compile()
    model = laundry.laundry_scene().compile()
    self.assertEqual(model.nq, robot.nq + 2)
    self.assertEqual(
        tuple(model.actuator(i).name for i in range(model.nu)),
        constant.ACTUATORS,
    )
    original = robot.key(constant.HOME_KEYFRAME)
    home = model.key(constant.HOME_KEYFRAME)
    np.testing.assert_allclose(home.qpos[: robot.nq], original.qpos)
    np.testing.assert_allclose(home.ctrl, original.ctrl)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, home.id)
    mujoco.mj_step(model, data, nstep=20)
    self.assertTrue(np.isfinite(data.qpos).all())
    for name in ("washer", "dryer"):
      self.assertGreater(data.joint(f"{name}_hinge").qpos[0], np.pi / 2)

  def test_doors_open_outward_and_expose_drum(self) -> None:
    model = laundry.laundry_scene().compile()
    data = mujoco.MjData(model)
    for name, side in (("washer", 1), ("dryer", -1)):
      with self.subTest(name=name):
        mujoco.mj_resetDataKeyframe(
            model, data, model.key(constant.HOME_KEYFRAME).id
        )
        mujoco.mj_forward(model, data)
        center = data.body(name).xpos.copy()
        self.assertGreater(
            side * (data.geom(f"{name}_handle").xpos[1] - center[1]), 0
        )
        # A ray down the drum axis should hit the back, then the closed door.
        hit = np.zeros(1, dtype=np.int32)
        for open_door in (True, False):
          if not open_door:
            data.joint(f"{name}_hinge").qpos[0] = 0
            mujoco.mj_forward(model, data)
          distance = mujoco.mj_ray(
              model,
              data,
              center - [0.35, 0, 0],
              np.array([1.0, 0.0, 0.0]),
              None,
              True,
              -1,
              hit,
          )
          self.assertGreater(distance, 0)
          if open_door:
            self.assertEqual(hit[0], model.geom(f"{name}_back").id)
          else:
            self.assertEqual(
                model.geom_bodyid[hit[0]], model.body(f"{name}_door").id
            )


if __name__ == "__main__":
  absltest.main()
