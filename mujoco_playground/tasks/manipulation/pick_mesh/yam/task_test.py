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
import mujoco
from mujoco_playground.tasks.manipulation.pick_mesh.yam import mdp
from mujoco_playground.tasks.manipulation.pick_mesh.yam import mesh
from mujoco_playground.tasks.manipulation.pick_mesh.yam import task
import torch


class MdpTest(absltest.TestCase):

  def test_reward_arm_pos_limits_ignores_open_gripper(self) -> None:
    joint_range = torch.tensor([[-1.0, 1.0]] * 6 + [[0.0, 0.0475]])
    features = {
        "robot_state/joint_pos": torch.tensor([
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0475],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0475],
        ]),
        "robot_state/joint_range": joint_range.unsqueeze(0).expand(2, -1, -1),
    }

    rew = mdp.reward_arm_pos_limits(features)

    self.assertAlmostEqual(float(rew[0]), 0.0, places=5)
    self.assertLess(float(rew[1]), 0.0)

  def test_per_object_rewards_use_per_world_table_z(self) -> None:
    features = {
        "ee/xpos": torch.tensor([
            [0.25, 0.0, 0.16],
            [0.25, 0.0, 0.03],
            [0.25, 0.0, 0.050],
        ]),
        "object/xpos": torch.tensor([
            [0.25, 0.0, 0.015],
            [0.25, 0.0, 0.015],
            [0.25, 0.0, 0.050],
        ]),
        "target/mocap_pos": torch.tensor([
            [0.25, 0.0, 0.10],
            [0.25, 0.0, 0.10],
            [0.25, 0.0, 0.06],
        ]),
        "object_table_z/table_z": torch.tensor([0.011, 0.020, 0.015]),
    }

    reach = mdp.reward_object_reaching(features)
    lift = mdp.reward_object_lift(features)
    bring = mdp.reward_object_to_target(features)
    lifted = mdp.metric_object_lifted(features)
    success = mdp.reward_object_success(features)

    self.assertGreater(float(reach[0]), 0.1)
    self.assertGreater(float(reach[1]), float(reach[0]))

    self.assertGreater(float(lift[0]), 0.0)
    self.assertAlmostEqual(float(lift[1]), 0.0, places=5)
    self.assertGreater(float(bring[0]), 0.0)
    self.assertAlmostEqual(float(bring[1]), 0.0, places=5)
    self.assertGreater(float(bring[2]), float(bring[0]))
    torch.testing.assert_close(lifted, torch.tensor([0.0, 0.0, 1.0]))
    torch.testing.assert_close(success, torch.tensor([0.0, 0.0, 1.0]))

  def test_empty_asset_pool_raises_value_error(self) -> None:
    with self.assertRaisesRegex(ValueError, "At least one object asset"):
      task.yam_pick_mesh_pixels_env(meshes=())

  def test_default_meshes_are_unique(self) -> None:
    self.assertLen(mesh.DEFAULT_MESHES, 110)
    self.assertLen(set(mesh.DEFAULT_MESHES), 110)

  def test_lay_flat_resolves_non_quat_geom_orientation(self) -> None:
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="obj", euler=[0.0, 90.0, 0.0])
    geom = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.01, 0.02, 0.10],
        euler=[0.0, 0.0, 45.0],
        contype=1,
        conaffinity=1,
    )
    rest_z = mesh._lay_flat_and_recenter(spec)

    self.assertEqual(body.alt.type, mujoco.mjtOrientation.mjORIENTATION_QUAT)
    self.assertEqual(geom.alt.type, mujoco.mjtOrientation.mjORIENTATION_QUAT)
    model = spec.compile()
    aabb = mesh._collision_aabb(model)
    assert aabb is not None
    mins, maxs = aabb
    self.assertLess(float((maxs - mins)[2]), 0.05)
    self.assertAlmostEqual(rest_z, max(-float(mins[2]), 0.0), places=5)

  def test_lay_flat_rejects_explicit_inertial_and_nested_frames(self) -> None:
    spec_inertial = mujoco.MjSpec()
    body = spec_inertial.worldbody.add_body(name="explicit")
    body.explicitinertial = True
    body.mass = 1.0
    body.inertia = [1e-3, 1e-3, 1e-3]
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.01, 0.01, 0.01],
        contype=1,
        conaffinity=1,
    )
    with self.assertRaisesRegex(ValueError, "explicit <inertial>"):
      mesh._lay_flat_and_recenter(spec_inertial)

    spec_frame = mujoco.MjSpec()
    body_f = spec_frame.worldbody.add_body(name="framed")
    body_f.add_frame().add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.01, 0.01, 0.01],
        contype=1,
        conaffinity=1,
    )
    with self.assertRaisesRegex(ValueError, "nested <frame>s"):
      mesh._lay_flat_and_recenter(spec_frame)

  def test_object_table_z_feature_producer_lookup(self) -> None:
    producer = mdp.ObjectTableZ(table_z_table=(0.015, 0.035, 0.055))
    self.assertEqual(producer.required_features_keys(), {"shape/asset_index"})
    out = producer.produce_features(
        {"shape/asset_index": torch.tensor([2, 0, 1], dtype=torch.int64)}
    )
    torch.testing.assert_close(
        out["object_table_z/table_z"], torch.tensor([0.055, 0.015, 0.035])
    )


if __name__ == "__main__":
  absltest.main()
