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

"""Offscreen rendering tests for `CarvingCameraDevice` (overhead/side/wrist)."""

from __future__ import annotations

from collections.abc import Mapping
import os

from absl.testing import absltest
from mujoco_playground import evaluation
from mujoco_playground.tasks.evaluation.mujoco.printmaking import carving_device
from mujoco_playground.tasks.evaluation.mujoco.printmaking import evals
from mujoco_playground.tasks.evaluation.mujoco.printmaking import fr3
from mujoco_playground.tasks.evaluation.mujoco.printmaking import task
import numpy as np
import torch


def setUpModule() -> None:  # pylint: disable=invalid-name
  os.environ.setdefault('MUJOCO_GL', 'osmesa')


def _obs_rgb(obs: Mapping[str, object], key: str) -> np.ndarray:
  val = obs[key]
  if isinstance(val, Mapping):
    val = val[key]
  arr = torch.as_tensor(val).detach().cpu().numpy()
  if arr.ndim == 4:
    arr = arr[0]
  return arr.astype(np.uint8, copy=True)


class PrintmakingRenderTest(absltest.TestCase):

  def test_all_three_cameras_render_update_and_reset(self) -> None:
    spec = evaluation.EvalSpec(
        id='printmaking/test_cam',
        config_fn=lambda: evals.make_eval(
            'straight_line',
            include_cameras=True,
            image_size=(160, 120),
            render_rate_hz=None,
        ),
    )
    env = evaluation.build_env(spec)
    cam_dev = env.device_layer.get_device('cameras')
    self.assertIsInstance(cam_dev, carving_device.CarvingCameraDevice)
    self.addCleanup(cam_dev.close)
    ts0 = env.reset()
    for key in ('overhead_rgb', 'closeup_side_rgb', 'wrist_cam_rgb'):
      self.assertIn(key, ts0.observation)
      frame = _obs_rgb(ts0.observation, key)
      self.assertEqual(frame.shape, (120, 160, 3))
      self.assertGreater(float(frame.std()), 2.0, msg=f'{key} looks constant')
    img0 = _obs_rgb(ts0.observation, 'overhead_rgb')
    carving = task.find_carving_device(env)
    r_mid = carving.block.nrow // 2
    c_mid = carving.block.ncol // 2
    top = carving.carving_config.substrate.thickness_m
    carving.block.height_m[r_mid - 20 : r_mid + 20, c_mid - 60 : c_mid + 60] = (
        top - 0.0018
    )
    carving.block.mark_all_dirty()
    sim = env.device_layer.sim
    img1 = (
        cam_dev.render_now(sim, output_names=['overhead'])['overhead_rgb'][0]
        .detach()
        .cpu()
        .numpy()
    )
    cached = (
        cam_dev.get_measurements(sim)['overhead_rgb'][0].detach().cpu().numpy()
    )
    np.testing.assert_array_equal(cached, img0)
    self.assertTrue(bool(carving.block.hfield_dirty_tiles.any()))
    self.assertGreater(
        float(np.abs(img1.astype(np.float32) - img0.astype(np.float32)).mean()),
        1.0,
    )
    with self.assertRaisesRegex(ValueError, 'non-empty sequence'):
      cam_dev.render_now(sim, output_names='overhead')
    with self.assertRaisesRegex(ValueError, 'non-empty sequence'):
      cam_dev.render_now(sim, output_names=[])
    with self.assertRaisesRegex(ValueError, 'Unknown camera output names'):
      cam_dev.render_now(sim, output_names=['missing'])

    # All-False env_mask preserves the cached frame without re-rendering.
    false_mask = torch.tensor([False], dtype=torch.bool)
    cam_dev.reset(sim, env_mask=false_mask)
    cam_dev.on_begin_stepping(sim, env_mask=false_mask)
    np.testing.assert_array_equal(
        cam_dev.get_measurements(sim)['overhead_rgb'][0].detach().cpu().numpy(),
        img0,
    )

    ts2 = env.reset()
    img2 = _obs_rgb(ts2.observation, 'overhead_rgb')
    self.assertLess(
        float(np.abs(img2.astype(np.float32) - img0.astype(np.float32)).mean()),
        0.5,
    )
    cam_dev.close()
    cam_dev.close()
    with self.assertRaisesRegex(RuntimeError, 'not initialized'):
      cam_dev.render_now(sim)

  def test_periodic_render_rate_updates_on_schedule(self) -> None:
    spec = evaluation.EvalSpec(
        id='printmaking/test_cam_rate',
        config_fn=lambda: evals.make_eval(
            'straight_line',
            include_cameras=True,
            image_size=(160, 120),
            render_rate_hz=10.0,
        ),
    )
    env = evaluation.build_env(spec)
    cam_dev = env.device_layer.get_device('cameras')
    self.assertIsInstance(cam_dev, carving_device.CarvingCameraDevice)
    self.addCleanup(cam_dev.close)
    ts0 = env.reset()
    img0 = _obs_rgb(ts0.observation, 'overhead_rgb')
    carving = task.find_carving_device(env)
    r_mid = carving.block.nrow // 2
    c_mid = carving.block.ncol // 2
    top = carving.carving_config.substrate.thickness_m
    carving.block.height_m[r_mid - 20 : r_mid + 20, c_mid - 60 : c_mid + 60] = (
        top - 0.0018
    )
    carving.block.mark_all_dirty()
    hold = {
        'arm/ctrl': torch.tensor(
            [fr3.FR3_READY_QPOS], dtype=torch.float32, device='cpu'
        )
    }
    # At 50 Hz control (20 substeps) and 10 Hz render (100 substeps), step 1
    # holds the cached frame and step 5 renders the carved patch.
    ts1 = env.step(hold)
    np.testing.assert_array_equal(
        _obs_rgb(ts1.observation, 'overhead_rgb'), img0
    )
    ts5 = ts1
    for _ in range(4):
      ts5 = env.step(hold)
    img5 = _obs_rgb(ts5.observation, 'overhead_rgb')
    self.assertGreater(
        float(np.abs(img5.astype(np.float32) - img0.astype(np.float32)).mean()),
        1.0,
    )


if __name__ == '__main__':
  absltest.main()
