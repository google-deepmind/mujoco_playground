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

from typing import Literal

from absl.testing import absltest
from absl.testing import parameterized
import mujoco
from mujoco_playground.tasks.evaluation import reset
from mujoco_playground.tasks.evaluation import scene_utils
import numpy as np
from reaf.simulation import torch as sim_device
from reaf.simulation.torch import environment
from reaf.simulation.torch import flat_scene
import torch

_POINTER_XML = """
<mujoco model="pointer">
  <worldbody>
    <body name="base">
      <joint name="yaw" type="hinge" axis="0 0 1"/>
      <geom type="capsule" size="0.02" fromto="0 0 0 0 0 0.2"/>
      <body name="link" pos="0 0 0.2">
        <joint name="lift" type="slide" axis="0 0 1" range="0 0.1"/>
        <geom type="sphere" size="0.02"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="yaw" joint="yaw"/>
    <position name="lift" joint="lift"/>
  </actuator>
</mujoco>
"""


def _attach_pointer(
    cfg: flat_scene.Environment,
    *,
    home_qpos: tuple[float, float] = (0.5, 0.05),
    home_ctrl: tuple[float, float] = (0.4, 0.04),
) -> None:
  prefix = scene_utils.attach(
      cfg, mujoco.MjSpec.from_string(_POINTER_XML), name="robot"
  )
  cfg.device_layer.devices["robot_state"] = flat_scene.Component(
      sim_device.ArticulatedDevice,
      joint_names=[f"{prefix}yaw", f"{prefix}lift"],
      home_qpos=list(home_qpos),
      measurements=["joint_pos", "joint_vel"],
  )
  cfg.device_layer.devices["robot"] = flat_scene.Component(
      sim_device.ActuatorDevice,
      targets=[f"{prefix}yaw", f"{prefix}lift"],
      home_ctrl=list(home_ctrl),
  )
  cfg.observation_adapter["robot_joint_pos"] = flat_scene.ObsGroup(
      terms={
          "joint_pos": (
              flat_scene.Obs("robot_state/joint_pos").configure(
                  output_shape=(2,), dtype="float32"
              )
          )
      }
  )
  cfg.resetters["robot_home"] = flat_scene.Component(
      reset.HomeResetter,
      joint_names=[f"{prefix}yaw", f"{prefix}lift"],
      qpos_poses=[home_qpos],
      actuator_names=[f"{prefix}yaw", f"{prefix}lift"],
      ctrl_poses=[home_ctrl],
  )


class ResetTest(parameterized.TestCase):

  @parameterized.parameters(("cpp", 1), ("warp", 2))
  def test_home_resetter_cycles_multiple_poses(
      self, impl: Literal["cpp", "warp"], nworld: int
  ) -> None:
    cfg = flat_scene.Environment(
        base_scene=mujoco.MjSpec(),
        sim=flat_scene.Sim(nworld=nworld, xpu_device="cpu", impl=impl),
        episode_length_secs=10.0,
    )
    _attach_pointer(cfg)
    poses = ((0.5, 0.05), (-0.5, 0.01), (0.2, 0.03))
    cfg.resetters["robot_home"] = flat_scene.Component(
        reset.HomeResetter,
        joint_names=["robot/yaw", "robot/lift"],
        qpos_poses=poses,
        actuator_names=["robot/yaw", "robot/lift"],
        ctrl_poses=((0.4, 0.04), (-0.4, 0.0), (0.2, 0.03)),
    )
    env = flat_scene.build_env(cfg)
    env.auto_reset_mode = environment.AutoResetMode.DISABLED
    obs0 = env.reset().observation["robot_joint_pos"].clone()
    np.testing.assert_allclose(obs0, poses[:nworld], atol=1e-5)

    # Partial reset on world 0 advances only world 0; other worlds stay intact.
    mask0 = torch.tensor([True] + [False] * (nworld - 1))
    obs1 = (
        env.reset_with_options(
            options=env.default_reset_options(),
            env_mask=mask0,
        )
        .observation["robot_joint_pos"]
        .clone()
    )
    np.testing.assert_allclose(obs1[0], poses[nworld % len(poses)], atol=1e-5)
    if nworld > 1:
      np.testing.assert_allclose(obs1[1], poses[1], atol=1e-5)

    # Empty mask leaves all worlds unchanged without advancing the counter.
    obs2 = (
        env.reset_with_options(
            options=env.default_reset_options(),
            env_mask=torch.zeros(nworld, dtype=torch.bool),
        )
        .observation["robot_joint_pos"]
        .clone()
    )
    np.testing.assert_allclose(obs2, obs1, atol=1e-5)

  @parameterized.parameters(("cpp", 1), ("warp", 2))
  def test_home_resetter_sets_act_poses(
      self, impl: Literal["cpp", "warp"], nworld: int
  ) -> None:
    spec = mujoco.MjSpec.from_string("""
        <mujoco>
          <worldbody>
            <body name="arm">
              <joint name="j" type="hinge" axis="0 0 1"/>
              <geom type="capsule" size="0.02" fromto="0 0 0 0 0 0.2"/>
            </body>
          </worldbody>
          <actuator>
            <general name="a" joint="j" dyntype="integrator"/>
          </actuator>
        </mujoco>
    """)
    cfg = flat_scene.Environment(
        base_scene=mujoco.MjSpec(),
        sim=flat_scene.Sim(nworld=nworld, xpu_device="cpu", impl=impl),
        episode_length_secs=10.0,
    )
    prefix = scene_utils.attach(cfg, spec, name="robot")
    cfg.resetters["robot_home"] = flat_scene.Component(
        reset.HomeResetter,
        joint_names=[f"{prefix}j"],
        qpos_poses=((0.1,), (0.2,)),
        actuator_names=[f"{prefix}a"],
        ctrl_poses=((0.3,), (0.4,)),
        act_poses=((0.5,), (0.6,)),
    )
    env = flat_scene.build_env(cfg)
    sim = env.device_layer.sim
    assert sim is not None
    env.reset()
    np.testing.assert_allclose(
        sim.data.act.cpu().numpy(), [[0.5], [0.6]][:nworld], atol=1e-5
    )

  @parameterized.parameters(("cpp", 1), ("warp", 2))
  def test_keyframe_resetter_cycles_scene_without_touching_robot(
      self, impl: Literal["cpp", "warp"], nworld: int
  ) -> None:
    spec = mujoco.MjSpec.from_string("""
        <mujoco>
          <worldbody>
            <body name="box" pos="0 0 0.1">
              <freejoint/>
              <geom type="box" size="0.02 0.02 0.02"/>
            </body>
          </worldbody>
          <keyframe>
            <key name="p0" qpos="0.1 0 0.1 1 0 0 0"/>
            <key name="p1" qpos="0.2 0 0.1 1 0 0 0"/>
            <key name="p2" qpos="0.3 0 0.1 1 0 0 0"/>
          </keyframe>
        </mujoco>
    """)
    cfg = flat_scene.Environment(
        base_scene=spec,
        sim=flat_scene.Sim(nworld=nworld, xpu_device="cpu", impl=impl),
        episode_length_secs=10.0,
    )
    cfg.resetters["scene"] = flat_scene.Component(reset.KeyframeResetter)
    _attach_pointer(cfg)
    env = flat_scene.build_env(cfg)
    env.auto_reset_mode = environment.AutoResetMode.DISABLED
    sim = env.device_layer.sim
    assert sim is not None
    box_id = sim.mj_model.body("box").id
    xs = [0.1, 0.2, 0.3]

    obs0 = env.reset().observation
    np.testing.assert_allclose(
        sim.data.xpos[:, box_id, 0].cpu().numpy(), xs[:nworld], atol=1e-5
    )
    np.testing.assert_allclose(
        obs0["robot_joint_pos"].cpu().numpy(),
        [[0.5, 0.05]] * nworld,
        atol=1e-5,
    )

    # Partial reset on world 0 advances only world 0; other worlds stay intact.
    mask0 = torch.tensor([True] + [False] * (nworld - 1))
    obs1 = env.reset_with_options(
        options=env.default_reset_options(),
        env_mask=mask0,
    ).observation
    expected_x = [xs[nworld % len(xs)]] + xs[1:nworld]
    np.testing.assert_allclose(
        sim.data.xpos[:, box_id, 0].cpu().numpy(), expected_x, atol=1e-5
    )
    np.testing.assert_allclose(
        obs1["robot_joint_pos"].cpu().numpy(),
        [[0.5, 0.05]] * nworld,
        atol=1e-5,
    )

  @parameterized.parameters(("cpp", 1), ("warp", 2))
  def test_keyframe_resetter_applies_mocap_ctrl_act_and_time(
      self, impl: Literal["cpp", "warp"], nworld: int
  ) -> None:
    spec = mujoco.MjSpec.from_string("""
        <mujoco>
          <worldbody>
            <body name="target" mocap="true" pos="0 0 0">
              <geom type="sphere" size="0.02"/>
            </body>
            <body name="arm">
              <joint name="j" type="hinge" axis="0 0 1"/>
              <geom type="capsule" size="0.02" fromto="0 0 0 0 0 0.2"/>
            </body>
          </worldbody>
          <actuator>
            <general name="a" joint="j" dyntype="integrator"/>
          </actuator>
          <keyframe>
            <key name="k0" time="1.5" qpos="0.2" qvel="0.3" act="0.4"
                 ctrl="0.5" mpos="1 2 3" mquat="0 1 0 0"/>
          </keyframe>
        </mujoco>
    """)
    cfg = flat_scene.Environment(
        base_scene=spec,
        sim=flat_scene.Sim(nworld=nworld, xpu_device="cpu", impl=impl),
        episode_length_secs=10.0,
    )
    cfg.resetters["scene"] = flat_scene.Component(reset.KeyframeResetter)
    env = flat_scene.build_env(cfg)
    env.reset()
    sim = env.device_layer.sim
    assert sim is not None
    np.testing.assert_allclose(
        sim.data.time.cpu().numpy(), [1.5] * nworld, atol=1e-5
    )
    np.testing.assert_allclose(
        sim.data.qpos.cpu().numpy(), [[0.2]] * nworld, atol=1e-5
    )
    np.testing.assert_allclose(
        sim.data.qvel.cpu().numpy(), [[0.3]] * nworld, atol=1e-5
    )
    np.testing.assert_allclose(
        sim.data.act.cpu().numpy(), [[0.4]] * nworld, atol=1e-5
    )
    np.testing.assert_allclose(
        sim.data.ctrl.cpu().numpy(), [[0.5]] * nworld, atol=1e-5
    )
    np.testing.assert_allclose(
        sim.data.mocap_pos[:, 0].cpu().numpy(),
        [[1.0, 2.0, 3.0]] * nworld,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        sim.data.mocap_quat[:, 0].cpu().numpy(),
        [[0.0, 1.0, 0.0, 0.0]] * nworld,
        atol=1e-5,
    )

  def test_keyframe_resetter_covers_all_mujoco_key_fields(self) -> None:
    model = mujoco.MjSpec().compile()
    mj_key_fields = {
        attr
        for attr in dir(model)
        if attr.startswith("key_") and not attr.startswith("key_name")
    }
    self.assertEqual(mj_key_fields, reset.KEYFRAME_MODEL_FIELDS)


if __name__ == "__main__":
  absltest.main()
