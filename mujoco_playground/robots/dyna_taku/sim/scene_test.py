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

"""Tests for the Dyna Robotics Taku scene and constants."""

from absl.testing import absltest
import mujoco
from mujoco_playground.robots.dyna_taku.sim import constant
from mujoco_playground.robots.dyna_taku.sim import scene


class SceneTest(absltest.TestCase):

  def test_taku_matches_constants(self) -> None:
    model = scene.taku().compile()

    self.assertLen(constant.ACTUATORS, model.nu)
    actuator_names = tuple(model.actuator(i).name for i in range(model.nu))
    self.assertEqual(actuator_names, constant.ACTUATORS)

    self.assertIsNotNone(model.body(constant.ROOT_BODY))
    self.assertIsNotNone(model.joint(constant.FLOATING_BASE_JOINT))

    for joint_name in (
        constant.BASE_JOINTS
        + constant.TORSO_JOINTS
        + constant.HEAD_JOINTS
        + constant.LEFT_ARM_JOINTS
        + constant.LEFT_GRIPPER_JOINTS
        + constant.RIGHT_ARM_JOINTS
        + constant.RIGHT_GRIPPER_JOINTS
    ):
      with self.subTest(joint=joint_name):
        self.assertGreaterEqual(model.joint(joint_name).id, 0)

    for camera_name in constant.CAMERAS:
      with self.subTest(camera=camera_name):
        self.assertGreaterEqual(model.camera(camera_name).id, 0)

    for site_name in (
        constant.LEFT_EE_SITE,
        constant.RIGHT_EE_SITE,
        *constant.LEFT_GRIPPER_TIP_SITES,
        *constant.RIGHT_GRIPPER_TIP_SITES,
        *constant.LIDAR_SITES,
        constant.IMU_SITE,
    ):
      with self.subTest(site=site_name):
        self.assertGreaterEqual(model.site(site_name).id, 0)

    self.assertGreaterEqual(model.key(constant.HOME_KEYFRAME).id, 0)

  def test_attach_taku_to_plane_scene(self) -> None:
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
    )
    spec.attach(scene.taku(), prefix="taku/", frame=spec.worldbody.add_frame())
    model = spec.compile()

    self.assertLen(constant.ACTUATORS, model.nu)
    self.assertGreaterEqual(model.geom("floor").id, 0)
    self.assertGreaterEqual(model.body(f"taku/{constant.ROOT_BODY}").id, 0)


if __name__ == "__main__":
  absltest.main()
