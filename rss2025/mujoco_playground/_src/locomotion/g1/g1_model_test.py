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

"""Tests for the G1 MuJoCo model."""

from absl.testing import absltest
import mujoco

from mujoco_playground._src.locomotion.g1 import base
from mujoco_playground._src.locomotion.g1 import g1_constants as consts


class G1ModelTest(absltest.TestCase):

  def test_lateral_joint_ranges_are_mirrored(self) -> None:
    model = mujoco.MjModel.from_xml_string(
        consts.FEET_ONLY_FLAT_TERRAIN_XML.read_text(),
        assets=base.get_assets(),
    )

    for left_name, right_name in (
        ("left_hip_roll_joint", "right_hip_roll_joint"),
        ("left_shoulder_roll_joint", "right_shoulder_roll_joint"),
    ):
      with self.subTest(joint_pair=(left_name, right_name)):
        left_range = model.jnt_range[model.joint(left_name).id]
        right_range = model.jnt_range[model.joint(right_name).id]
        self.assertSequenceAlmostEqual(left_range, -right_range[::-1])


if __name__ == "__main__":
  absltest.main()
