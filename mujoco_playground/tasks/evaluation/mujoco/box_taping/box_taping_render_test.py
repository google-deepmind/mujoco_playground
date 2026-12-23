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
"""Offscreen camera rendering tests for box taping scenes."""

import os

from absl.testing import absltest
from absl.testing import parameterized
from mujoco_playground.tasks.evaluation.mujoco.box_taping import config as cfg_mod
from mujoco_playground.tasks.evaluation.mujoco.box_taping import evals as evals_mod
import numpy as np
from reaf.simulation.torch import flat_scene


def setUpModule() -> None:
  os.environ.setdefault("MUJOCO_GL", "osmesa")


class BoxTapingRenderTest(parameterized.TestCase):

  def _render_all_cameras(
      self,
      preset: cfg_mod.DifficultyPreset,
      theme: cfg_mod.VisualTheme,
  ) -> dict[str, np.ndarray]:
    env_cfg = evals_mod.make_eval(
        preset, theme=theme, include_cameras=True, image_size=(160, 120)
    )
    env = flat_scene.build_env(env_cfg)
    try:
      ts = env.reset()
      obs = ts.observation
      cam_keys = sorted(k for k in obs if k.endswith("_rgb"))
      self.assertNotEmpty(cam_keys)
      self.assertIn("left/wrist_cam_rgb", cam_keys)
      self.assertIn("right/wrist_cam_rgb", cam_keys)
      frames: dict[str, np.ndarray] = {}
      for key in cam_keys:
        frame = obs[key].detach().cpu().numpy().copy()
        self.assertEqual(frame.shape, (1, 120, 160, 3), key)
        self.assertEqual(frame.dtype, np.uint8, key)
        self.assertGreater(int(frame.max()), int(frame.min()), key)
        frames[key] = frame
      return frames
    finally:
      env.close()

  @parameterized.named_parameters(("easy", "easy"), ("hard", "hard"))
  def test_scene_cameras_render_non_constant_rgb(
      self, preset: cfg_mod.DifficultyPreset
  ) -> None:
    default_frames = self._render_all_cameras(preset, "default")
    holiday_frames = self._render_all_cameras(preset, "holiday")
    self.assertEqual(set(default_frames), set(holiday_frames))
    for key in ("overview_iso_rgb", "seam_overhead_rgb", "holster_close_rgb"):
      self.assertFalse(
          np.array_equal(default_frames[key], holiday_frames[key]), key
      )


if __name__ == "__main__":
  absltest.main()
