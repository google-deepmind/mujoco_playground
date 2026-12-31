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
"""Tests for the Trossen WidowX AI pick cube task."""

import re

from absl.testing import absltest
import mujoco
from mujoco_playground._src.objects import primitive
from mujoco_playground.tasks.manipulation.pick_cube.trossen_wxai import task
import numpy as np


class TaskTest(absltest.TestCase):

  def test_randomized_friction_reaches_cube_contacts(self) -> None:
    cfg = task.right_arm_pick_cube_env()
    randomization = cfg.resetters["domain_randomization"]
    term = randomization.runtime_params["terms"]["geom_friction"]
    pattern = term.params["pattern"]

    spec = cfg.base_scene
    spec.attach(
        primitive.cube("cube"),
        prefix="cube/",
        frame=spec.worldbody.add_frame(),
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    cube = model.geom("cube/cube").id
    qpos_adr = model.joint("cube/cube_freejoint").qposadr[0]
    finger_bodies = {
        model.body(f"right/gripper_{side}").id for side in ("left", "right")
    }
    finger_geoms = [
        i
        for i in range(model.ngeom)
        if model.geom_bodyid[i] in finger_bodies and model.geom_contype[i]
    ]
    self.assertNotEmpty(finger_geoms)

    # Below the cube's own friction, so that the cube must not override it.
    friction = np.array([0.3, 0.002, 0.00005])
    for geom in finger_geoms:
      name = model.geom(geom).name
      with self.subTest(geom=name or geom):
        self.assertIsNotNone(re.fullmatch(pattern, name))
        model.geom_friction[geom] = friction
        data.qpos[qpos_adr : qpos_adr + 3] = data.geom_xpos[geom]
        mujoco.mj_forward(model, data)
        contacts = [
            c.friction.copy()
            for c in data.contact
            if {c.geom1, c.geom2} == {geom, cube}
        ]
        self.assertNotEmpty(contacts)
        for contact_friction in contacts:
          np.testing.assert_allclose(contact_friction, friction[[0, 0, 1, 2, 2]])


if __name__ == "__main__":
  absltest.main()
