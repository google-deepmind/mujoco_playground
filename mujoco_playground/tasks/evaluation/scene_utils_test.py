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
from mujoco_playground.tasks.evaluation import scene_utils
import numpy as np
from reaf.simulation import torch as sim_device
from reaf.simulation.torch import flat_scene

_POINTER_XML = """
<mujoco model="pointer">
  <worldbody>
    <body name="base">
      <joint name="yaw" type="hinge" axis="0 0 1"/>
      <geom type="capsule" size="0.02" fromto="0 0 0 0 0 0.2"/>
    </body>
  </worldbody>
  <keyframe>
    <key name="rest" qpos="0"/>
  </keyframe>
</mujoco>
"""


def _scene_config(*frames: str) -> flat_scene.Environment:
  spec = mujoco.MjSpec()
  for name in frames:
    spec.worldbody.add_frame(name=name)
  return flat_scene.Environment(
      base_scene=spec,
      sim=flat_scene.Sim(nworld=1, xpu_device="cpu", impl="cpp"),
  )


class SceneUtilsTest(absltest.TestCase):

  def test_attaches_to_named_frame_strips_keys_and_returns_prefix(self) -> None:
    cfg = _scene_config("left")
    assert isinstance(cfg.base_scene, mujoco.MjSpec)
    cfg.base_scene.worldbody.add_frame(name="right", pos=(0.0, -0.3, 0.0))

    prefix = scene_utils.attach(
        cfg,
        mujoco.MjSpec.from_string(_POINTER_XML),
        name="arm",
        frame="right",
    )

    self.assertEqual(prefix, "arm/")
    self.assertEmpty(cfg.base_scene.keys)
    model = cfg.base_scene.compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    np.testing.assert_allclose(data.body("arm/base").xpos, (0.0, -0.3, 0.0))

  def test_attaches_to_worldbody_when_frame_omitted(self) -> None:
    cfg = _scene_config()
    prefix = scene_utils.attach(
        cfg,
        mujoco.MjSpec.from_string(_POINTER_XML),
        name="arm",
        pos=(0.2, 0.1, 0.0),
    )
    self.assertEqual(prefix, "arm/")
    assert isinstance(cfg.base_scene, mujoco.MjSpec)
    model = cfg.base_scene.compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    np.testing.assert_allclose(data.body("arm/base").xpos, (0.2, 0.1, 0.0))

  def test_missing_frame_raises(self) -> None:
    cfg = _scene_config()
    with self.assertRaisesRegex(ValueError, "Frame 'missing'"):
      scene_utils.attach(
          cfg, mujoco.MjSpec.from_string(_POINTER_XML), frame="missing"
      )

  def test_rejects_empty_or_slashed_name(self) -> None:
    cfg = _scene_config()
    for bad in ("", "a/b"):
      with self.assertRaisesRegex(ValueError, "name must be non-empty"):
        scene_utils.attach(
            cfg, mujoco.MjSpec.from_string(_POINTER_XML), name=bad
        )

  def test_auto_names_unnamed_freejoint(self) -> None:
    floating = mujoco.MjSpec.from_string("""
        <mujoco model="floating">
          <worldbody>
            <body name="chassis" pos="0 0 0.5">
              <freejoint/>
              <geom type="box" size="0.1 0.1 0.05"/>
            </body>
          </worldbody>
        </mujoco>
    """)
    cfg = _scene_config()
    prefix = scene_utils.attach(cfg, floating, name="bot")
    self.assertEqual(prefix, "bot/")
    assert isinstance(cfg.base_scene, mujoco.MjSpec)
    model = cfg.base_scene.compile()
    self.assertEqual(model.joint(0).name, "bot/chassis_freejoint")

  def test_cameras_registers_device_and_mode_obs(self) -> None:
    cfg = _scene_config()
    mode = sim_device.RenderMode.RGB | sim_device.RenderMode.DEPTH
    scene_utils.add_cameras(
        cfg,
        "scene_cameras",
        ["overhead", "wrist"],
        image_size=(64, 48),
        render_rate_hz=15.0,
        render_mode=mode,
    )
    dev = cfg.device_layer.devices["scene_cameras"]
    self.assertEqual(dev.runtime_params["render_rate_hz"], 15.0)
    self.assertEqual(dev.runtime_params["render_mode"], mode)
    self.assertIn("overhead_rgb", cfg.observation_adapter)
    self.assertIn("overhead_depth", cfg.observation_adapter)
    self.assertIn("wrist_rgb", cfg.observation_adapter)
    self.assertIn("wrist_depth", cfg.observation_adapter)
    self.assertNotIn("overhead_segmentation", cfg.observation_adapter)


if __name__ == "__main__":
  absltest.main()
