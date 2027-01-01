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

"""CPU-only unit tests for the printmaking evaluation suite (no GL deps)."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import gc
import math
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import dm_env
import mujoco
from mujoco_playground import evaluation
from mujoco_playground.evaluation import registry as eval_registry
from mujoco_playground.tasks.evaluation.mujoco.printmaking import carving_device
from mujoco_playground.tasks.evaluation.mujoco.printmaking import carving_physics
from mujoco_playground.tasks.evaluation.mujoco.printmaking import config
from mujoco_playground.tasks.evaluation.mujoco.printmaking import evals
from mujoco_playground.tasks.evaluation.mujoco.printmaking import fr3
from mujoco_playground.tasks.evaluation.mujoco.printmaking import scene
from mujoco_playground.tasks.evaluation.mujoco.printmaking import targets
from mujoco_playground.tasks.evaluation.mujoco.printmaking import task
import numpy as np
from reaf.simulation import torch as reaf_sim
from reaf.simulation.torch import flat_scene
import torch


def _target_print_array(obs: Mapping[str, object]) -> np.ndarray:
  """Extracts the `(H, W, 3)` uint8 `target_print_rgb` observation."""
  val = obs['target_print_rgb']
  if isinstance(val, Mapping):
    val = val['target_print_rgb']
  arr = torch.as_tensor(val).detach().cpu().numpy()
  if arr.ndim == 4:
    arr = arr[0]
  return arr.astype(np.uint8, copy=True)


class PrintmakingEvalTest(parameterized.TestCase):

  def test_registry_loads_and_lists_expected_evals(self) -> None:
    reg = eval_registry.load(
        'mujoco_playground.tasks.evaluation.mujoco.printmaking.evals'
    )
    ids = reg.list_ids()
    self.assertLen(ids, 9)
    self.assertIn('printmaking/straight_line/fr3', ids)
    self.assertIn('printmaking/clear_rect/fr3', ids)
    self.assertIn('printmaking/curved_arc/fr3', ids)
    self.assertIn('printmaking/softcut_stained/straight_line/fr3', ids)
    self.assertIn('printmaking/traditional_lino/straight_line/fr3', ids)
    self.assertIn('target_print_rgb', reg.eval_spec(ids[0]).description)

  def test_default_config_declares_drawing_wrist_cam_and_vga_resolution(
      self,
  ) -> None:
    cfg = evals.make_eval('straight_line')
    obs = cfg.observation_adapter
    for key in ('overhead_rgb', 'closeup_side_rgb', 'wrist_cam_rgb'):
      self.assertIn(key, obs)
      self.assertEqual(obs[key].terms[key].output_shape, (480, 640, 3))
    self.assertIn('target_print_rgb', obs)
    self.assertEqual(
        obs['target_print_rgb'].terms['target_print_rgb'].output_shape,
        (320, 480, 3),
    )

  def test_rejects_non_cpp_and_multiworld(self) -> None:
    spec = evaluation.EvalSpec(
        id='printmaking/test_nworld',
        config_fn=lambda: evals.make_eval(
            'straight_line', include_cameras=False
        ),
    )
    with self.assertRaisesRegex(ValueError, 'nworld=1'):
      evaluation.build_env(spec, nworld=2, impl='cpp', device='cpu')
    with self.assertRaises((ValueError, NotImplementedError)):
      evaluation.build_env(spec, nworld=1, impl='warp', device='cpu')
    dev = carving_device.CarvingDevice(
        carving_config=config.make_config(),
        target=targets.get_target('straight_line'),
    )
    self.assertEqual(dev.name, carving_device.DEFAULT_CARVING_DEVICE_NAME)
    self.assertIn('carving/ft_wrench', dev.substep_measurements_spec())
    with self.assertRaisesRegex(ValueError, "xpu_device='cpu'"):
      carving_device.CarvingDevice(
          carving_config=config.make_config(),
          target=targets.get_target('straight_line'),
          xpu_device='cuda',
      )
    fake_warp = mock.create_autospec(reaf_sim.Simulator, instance=True)
    fake_warp.impl = reaf_sim.Impl.WARP
    fake_warp.nworld = 1
    with self.assertRaisesRegex(ValueError, 'impl="cpp"'):
      dev.initialize(fake_warp)
    with self.assertRaisesRegex(RuntimeError, 'not initialized'):
      dev.set_substep_commands(fake_warp, {})
    with self.assertRaisesRegex(RuntimeError, 'not initialized'):
      dev.reset(fake_warp)
    with self.assertRaisesRegex(RuntimeError, 'not initialized'):
      dev.on_substep(fake_warp)

  def test_carving_camera_device_validation_and_guards(self) -> None:
    bridge = carving_device.CarvingVisualBridge()
    cam_cfgs = [{'camera_name': 'overhead', 'output_name': 'overhead'}]
    cam = carving_device.CarvingCameraDevice(
        visual_bridge=bridge,
        camera_configs=cam_cfgs,
        render_rate_hz=10.0,
        width=64,
        height=48,
    )
    self.assertIsInstance(cam, reaf_sim.Device)
    self.assertEqual(cam.name, 'cameras')
    self.assertEqual(
        cam.substep_measurements_spec()['overhead_rgb'].shape, (48, 64, 3)
    )
    with self.assertRaisesRegex(ValueError, 'nworld=1'):
      carving_device.CarvingCameraDevice(
          visual_bridge=bridge,
          camera_configs=cam_cfgs,
          render_rate_hz=None,
          nworld=2,
      )
    with self.assertRaisesRegex(ValueError, "xpu_device='cpu'"):
      carving_device.CarvingCameraDevice(
          visual_bridge=bridge,
          camera_configs=cam_cfgs,
          render_rate_hz=None,
          xpu_device='cuda',
      )
    with self.assertRaisesRegex(ValueError, 'width and height'):
      carving_device.CarvingCameraDevice(
          visual_bridge=bridge,
          camera_configs=cam_cfgs,
          render_rate_hz=None,
          width=0,
      )
    for bad_rate in (0.0, -5.0, float('nan'), float('inf')):
      with self.assertRaisesRegex(ValueError, 'render_rate_hz'):
        carving_device.CarvingCameraDevice(
            visual_bridge=bridge,
            camera_configs=cam_cfgs,
            render_rate_hz=bad_rate,
        )
    with self.assertRaisesRegex(ValueError, 'Duplicate camera output name'):
      carving_device.CarvingCameraDevice(
          visual_bridge=bridge,
          camera_configs=cam_cfgs + cam_cfgs,
          render_rate_hz=None,
      )
    fake_warp = mock.create_autospec(reaf_sim.Simulator, instance=True)
    fake_warp.impl = reaf_sim.Impl.WARP
    fake_warp.nworld = 1
    with self.assertRaisesRegex(ValueError, 'impl="cpp"'):
      cam.initialize(fake_warp)
    with self.assertRaisesRegex(RuntimeError, 'not initialized'):
      cam.on_substep(fake_warp)
    with self.assertRaisesRegex(RuntimeError, 'not initialized'):
      cam.render_now(fake_warp)
    with self.assertRaisesRegex(RuntimeError, 'nothing was rendered'):
      cam.get_measurements(fake_warp)

  def test_make_deployment_config_builds(self) -> None:
    cfg = evals.make_eval('straight_line', include_cameras=False)
    deploy_cfg = flat_scene.make_deployment_config(
        cfg,
        observation_groups=['arm_joint_pos', 'ft_wrench', 'target_print_rgb'],
    )
    self.assertEmpty(deploy_cfg.task_layer.rewards)
    self.assertEmpty(deploy_cfg.task_layer.metrics)
    env = flat_scene.build_env(deploy_cfg)
    ts = env.reset()
    self.assertIn('ft_wrench', ts.observation)
    self.assertIn('target_print_rgb', ts.observation)

  @parameterized.parameters('straight_line', 'clear_rect', 'curved_arc')
  def test_target_print_observation_present_and_matches_mask(
      self, target_name: str
  ) -> None:
    spec = evaluation.EvalSpec(
        id=f'printmaking/test_print_{target_name}',
        config_fn=lambda: evals.make_eval(target_name, include_cameras=False),
    )
    env = evaluation.build_env(spec)
    ts = env.reset()
    img = _target_print_array(ts.observation)
    self.assertEqual(img.shape, (320, 480, 3))
    self.assertEqual(img.dtype, np.uint8)
    # Corners stay dark ink; interior target prints bright paper white.
    self.assertLess(int(img[0, 0].mean()), 40)
    self.assertGreater(int(img.max()), 230)
    # `get_measurements` stays side-effect-free and matches `compiled_target`.
    carving = task.find_carving_device(env)
    np.testing.assert_array_equal(img, carving.compiled_target.target_print_rgb)

  def test_target_print_orientation_and_mirror(self) -> None:
    asym = dataclasses.replace(
        targets.get_target('straight_line'),
        name='asym',
        # Negative inside the (+x, +y) quadrant.
        signed_distance_fn=lambda x, y: np.maximum(0.01 - x, 0.01 - y),
    )
    normal = targets.render_target_print(
        asym, (0.15, 0.10), image_size=(120, 80), mirror_x=False
    )
    mirrored = targets.render_target_print(
        asym, (0.15, 0.10), image_size=(120, 80), mirror_x=True
    )
    # Row 0 is +Y, col -1 is +X -> top-right is white in unmirrored print.
    self.assertGreater(int(normal[5, -5].mean()), 220)
    self.assertLess(int(normal[-5, 5].mean()), 40)
    np.testing.assert_array_equal(mirrored, np.fliplr(normal))

  def test_ft_tare_hold_and_zero_reward_failure_latch(self) -> None:
    spec = evaluation.EvalSpec(
        id='printmaking/test_hold',
        config_fn=lambda: evals.make_eval(
            'straight_line',
            include_cameras=False,
            include_dense_reward=False,
            terminate_on_failure=False,
        ),
    )
    env = evaluation.build_env(spec)
    ts = env.reset()
    carving = task.find_carving_device(env)
    m = env.device_layer.sim.mj_model
    self.assertEmpty(env.device_layer.sim.mj_spec.assets)
    self.assertEqual(m.nmocap, 0)
    self.assertEqual(
        int(m.opt.integrator), int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
    )
    self.assertEqual(int(m.opt.cone), int(mujoco.mjtCone.mjCONE_ELLIPTIC))
    self.assertAlmostEqual(float(m.opt.impratio), 5.0)
    t0 = carving.tiles[0]
    adr = int(m.hfield_adr[t0.hfield_id])
    n = int(m.hfield_nrow[t0.hfield_id] * m.hfield_ncol[t0.hfield_id])
    self.assertTrue(np.allclose(m.hfield_data[adr : adr + n], 1.0))

    hold = {
        'arm/ctrl': torch.tensor(
            [fr3.FR3_READY_QPOS], dtype=torch.float32, device='cpu'
        )
    }
    for _ in range(3):
      ts = env.step(hold)
    ov = carving.overlay_state()
    self.assertLess(float(np.linalg.norm(ov.ft_force_n)), 0.1)
    self.assertEqual(ov.progress, 0.0)
    self.assertEqual(float(ts.reward.item()), 0.0)
    self.assertAlmostEqual(
        carving.carving_config.substrate.thickness_m, 0.011, places=6
    )

    # A single-cell pinhole does not fail an unbacked block.
    carving.block.lower_bilinear_footprint(
        np.array([[0.0, 0.0, -0.001]], dtype=np.float64), radius_cells=0.85
    )
    carving._recompute_print_metrics()  # pylint: disable=protected-access
    env.step(hold)
    self.assertFalse(carving.overlay_state().failure)

    # Carve target cleanly, then pierce > max_pierced_area_m2: failure latches
    # with `success=False`, while partial-credit `progress` reflects the print.
    top = carving.carving_config.substrate.thickness_m
    carving.block.height_m[carving.compiled_target.target_mask] = top - 0.0015
    carving.block.height_m[10:26, 10:26] = 0.0
    carving.block.mark_all_dirty()
    carving._recompute_print_metrics()  # pylint: disable=protected-access
    env.step(hold)
    ep = evaluation.get_episode_metrics(env)
    self.assertTrue(ep.failure)
    self.assertFalse(ep.success)
    self.assertGreater(ep.final_progress, 0.5)
    self.assertLessEqual(ep.final_progress, 0.9)
    self.assertGreater(carving.overlay_state().pierced_area_mm2, 10.0)
    env.reset()
    self.assertFalse(carving.overlay_state().failure)
    self.assertEqual(carving.overlay_state().pierced_area_mm2, 0.0)

  def test_compose_contract_and_unknown_robot(self) -> None:
    with self.assertRaisesRegex(KeyError, 'Unknown robot'):
      evals.make_eval('straight_line', robot='unknown')
    cfg = config.make_config(evals.DEFAULT_SUBSTRATE_NAME, 'v_60_3mm')
    composed = evaluation.compose(
        task.printmaking_scene(target_name='straight_line', carving_config=cfg),
        (evals.fr3_embodiment(gouge=cfg.gouge, include_wrist_cam=False),),
        task.PrintmakingTask(include_cameras=False),
    )
    self.assertIn(task.CARVING_DEVICE_NAME, composed.device_layer.devices)
    self.assertIn('arm', composed.device_layer.devices)
    self.assertIn(evaluation.SUCCESS_KEY, composed.task_layer.metrics)
    self.assertEqual(
        composed.episode_length_secs,
        targets.get_target('straight_line').episode_length_s,
    )
    self.assertTrue(composed.nan_termination)

    custom = evals.make_eval(
        'straight_line',
        robot='custom',
        embodiments=(
            evals.fr3_embodiment(
                gouge=cfg.gouge, name='custom_arm', include_wrist_cam=False
            ),
        ),
    )
    self.assertIn('custom_arm', custom.device_layer.devices)
    self.assertNotIn('arm', custom.device_layer.devices)
    self.assertNotIn('wrist_cam_rgb', custom.observation_adapter)
    with self.assertRaisesRegex(ValueError, 'exactly 1 robot'):
      evals.make_eval('straight_line', robot='none', embodiments=())

  def _grade_at_tip(
      self,
      env: reaf_sim.Environment,
      carving: carving_device.CarvingDevice,
      tip_world: tuple[float, float, float],
      *,
      max_force_n: float = 0.0,
  ) -> carving_device.OverlayState:
    sim = env.device_layer.sim
    assert sim is not None
    carving.block.mark_all_dirty()
    carving._recompute_print_metrics()  # pylint: disable=protected-access
    carving._substep_max_force_n = max_force_n  # pylint: disable=protected-access
    sim.mj_data.site_xpos[carving.tip_site_id] = tip_world
    carving.on_step(sim)
    return carving.overlay_state()

  def test_grading_success_retract_and_outside_ratio_near_misses(self) -> None:
    spec = evaluation.EvalSpec(
        id='printmaking/test_grading_near_miss',
        config_fn=lambda: evals.make_eval(
            'straight_line',
            include_cameras=False,
            terminate_on_failure=False,
        ),
    )
    env = evaluation.build_env(spec)
    env.reset()
    carving = task.find_carving_device(env)
    cfg = carving.carving_config
    tgt = carving.compiled_target
    top = cfg.substrate.thickness_m
    bx, by = cfg.block_center_xy_m
    high_tip = (bx, by, cfg.block_top_z_m + 0.020)

    # Partial recall below min_recall does not succeed or fail.
    t_rows, t_cols = np.nonzero(tgt.target_mask)
    half = len(t_rows) // 2
    carving.block.height_m[t_rows[:half], t_cols[:half]] = top - 0.0015
    ov = self._grade_at_tip(env, carving, high_tip)
    self.assertLess(ov.recall, tgt.spec.min_recall)
    self.assertFalse(ov.success)
    self.assertFalse(ov.failure)

    # Full target carved, tip halfway retracted -> partial retract credit only.
    carving.block.height_m[tgt.target_mask] = top - 0.0015
    half_tip = (bx, by, cfg.block_top_z_m + 0.5 * tgt.spec.retract_clearance_m)
    ov = self._grade_at_tip(env, carving, half_tip)
    self.assertFalse(ov.success)
    self.assertFalse(ov.failure)
    self.assertAlmostEqual(ov.progress, 0.95, places=3)

    # Retracting clear of the block achieves success and fires just_succeeded
    # only once even if the tip dips back down and retracts again.
    sim = env.device_layer.sim
    assert sim is not None
    ov = self._grade_at_tip(env, carving, high_tip)
    self.assertTrue(ov.success)
    self.assertAlmostEqual(ov.progress, 1.0, places=3)
    self.assertTrue(
        bool(carving.get_measurements(sim)['carving/just_succeeded'][0])
    )
    self.assertFalse(self._grade_at_tip(env, carving, half_tip).success)
    self.assertTrue(self._grade_at_tip(env, carving, high_tip).success)
    self.assertFalse(
        bool(carving.get_measurements(sim)['carving/just_succeeded'][0])
    )

    # Carving strictly inside the tolerance collar incurs zero outside penalty.
    collar = (~tgt.target_mask) & (~tgt.forbidden_mask)
    collar[0, :] = collar[-1, :] = collar[:, 0] = collar[:, -1] = False
    carving.block.height_m[collar] = top - 0.0015
    ov = self._grade_at_tip(env, carving, high_tip)
    self.assertEqual(ov.outside_carved_ratio, 0.0)
    self.assertTrue(ov.success)

    # Outside ratio between max_outside_ratio and max_failure_outside_ratio
    # blocks success without latching failure.
    f_rows, f_cols = np.nonzero(tgt.forbidden_mask)
    n_mid = tgt.target_count
    carving.block.height_m[f_rows[:n_mid], f_cols[:n_mid]] = top - 0.0015
    ov = self._grade_at_tip(env, carving, high_tip)
    self.assertGreater(ov.outside_carved_ratio, tgt.spec.max_outside_ratio)
    self.assertLess(ov.outside_carved_ratio, tgt.spec.max_failure_outside_ratio)
    self.assertFalse(ov.success)
    self.assertFalse(ov.failure)

    # Exceeding max_failure_outside_ratio latches failure with 0.90 * F1 credit.
    n_fail = 3 * tgt.target_count
    carving.block.height_m[f_rows[:n_fail], f_cols[:n_fail]] = top - 0.0015
    ov = self._grade_at_tip(env, carving, high_tip)
    self.assertTrue(ov.failure)
    self.assertFalse(ov.success)
    self.assertAlmostEqual(ov.progress, 0.90 * ov.f1, places=5)
    self.assertGreater(ov.progress, 0.0)

  def test_clear_rect_chatter_near_miss_and_deep_clear(self) -> None:
    spec = evaluation.EvalSpec(
        id='printmaking/test_chatter',
        config_fn=lambda: evals.make_eval('clear_rect', include_cameras=False),
    )
    env = evaluation.build_env(spec)
    env.reset()
    carving = task.find_carving_device(env)
    cfg = carving.carving_config
    tgt = carving.compiled_target
    top = cfg.substrate.thickness_m
    bx, by = cfg.block_center_xy_m
    high_tip = (bx, by, cfg.block_top_z_m + 0.020)

    # Shallow 0.5 mm pocket (including collar so the brayer cannot bridge across
    # the 4 mm radius) flags chatter and blocks success without failing.
    pocket = ~tgt.forbidden_mask
    pocket[0, :] = pocket[-1, :] = pocket[:, 0] = pocket[:, -1] = False
    carving.block.height_m[pocket] = top - 0.0005
    ov = self._grade_at_tip(env, carving, high_tip)
    self.assertEqual(ov.outside_carved_ratio, 0.0)
    self.assertGreater(ov.chatter_fraction, tgt.spec.max_chatter_fraction)
    self.assertFalse(ov.success)
    self.assertFalse(ov.failure)

    # Deepening the target past soft_sag_depth_m clears chatter and succeeds.
    carving.block.height_m[tgt.target_mask] = top - 0.0013
    ov = self._grade_at_tip(env, carving, high_tip)
    self.assertEqual(ov.chatter_fraction, 0.0)
    self.assertTrue(ov.success)

  def test_backing_force_platen_and_masked_reset(self) -> None:
    spec = evaluation.EvalSpec(
        id='printmaking/test_lino_failures',
        config_fn=lambda: evals.make_eval(
            'straight_line',
            substrate_name='essdee_traditional_lino',
            include_cameras=False,
            terminate_on_failure=False,
        ),
    )
    env = evaluation.build_env(spec)
    env.reset()
    sim = env.device_layer.sim
    assert sim is not None
    carving = task.find_carving_device(env)
    cfg = carving.carving_config
    bx, by = cfg.block_center_xy_m
    high_tip = (bx, by, cfg.block_top_z_m + 0.020)
    backing_h = cfg.substrate.backing_height_m

    # 0.10 mm into backing stays within the 0.25 mm limit; 0.35 mm fails.
    carving.block.height_m[20, 20] = backing_h - 0.00010
    self.assertFalse(self._grade_at_tip(env, carving, high_tip).failure)
    carving.block.height_m[20, 20] = backing_h - 0.00035
    self.assertTrue(self._grade_at_tip(env, carving, high_tip).failure)

    # All-False env_mask must leave device state untouched (NO_SYNC resets).
    false_mask = torch.tensor([False], dtype=torch.bool)
    carving.reset(sim, env_mask=false_mask)
    carving.on_begin_stepping(sim, env_mask=false_mask)
    self.assertTrue(carving.overlay_state().failure)

    # Side dip beside the pedestal is safe; platen and pedestal plunges fail.
    env.reset()
    side_tip = (bx + 0.15, by, cfg.block_base_z_m - 0.006)
    self.assertFalse(self._grade_at_tip(env, carving, side_tip).failure)
    platen_tip = (bx, by, cfg.block_base_z_m - 0.006)
    self.assertTrue(self._grade_at_tip(env, carving, platen_tip).failure)
    env.reset()
    pedestal_tip = (bx, by, cfg.block_base_z_m - cfg.platen_height_m - 0.005)
    self.assertTrue(self._grade_at_tip(env, carving, pedestal_tip).failure)

    # Dropping below the tabletop and exceeding max_safe_force_n both fail.
    env.reset()
    below_table = (bx + 0.15, by, cfg.table_top_z_m - 0.020)
    self.assertTrue(self._grade_at_tip(env, carving, below_table).failure)
    env.reset()
    self.assertFalse(
        self._grade_at_tip(env, carving, high_tip, max_force_n=75.0).failure
    )
    self.assertTrue(
        self._grade_at_tip(env, carving, high_tip, max_force_n=85.0).failure
    )

  def test_cropped_print_metrics_match_full_brayer_and_cache_invalidation(
      self,
  ) -> None:
    cfg = config.make_config()
    sub = cfg.substrate
    hx = 0.5 * sub.size_x_m
    hy = 0.5 * sub.size_y_m
    border_target = dataclasses.replace(
        targets.get_target('straight_line'),
        name='border_corner',
        signed_distance_fn=lambda x, y: np.maximum(
            x - (-hx + 0.012), y - (-hy + 0.010)
        ),
    )
    dev = carving_device.CarvingDevice(
        carving_config=cfg, target=border_target, show_target_guide=False
    )
    xs = np.linspace(-hx, -hx + 0.018, 60)
    ys = np.linspace(-hy, -hy + 0.014, 40)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack(
        [gx.ravel(), gy.ravel(), np.full(gx.size, sub.thickness_m - 0.0005)]
    )
    dev.block.lower_bilinear_footprint(pts, radius_cells=0.85)
    dev._recompute_print_metrics()  # pylint: disable=protected-access
    self._assert_metrics_match_full_grid(dev, border_target)

    dev.block.height_m[-5:, -5:] = np.float32(sub.thickness_m - 0.0028)
    dev.block.mark_all_dirty()
    dev._recompute_print_metrics()  # pylint: disable=protected-access
    self._assert_metrics_match_full_grid(dev, border_target)

  def _assert_metrics_match_full_grid(
      self,
      dev: carving_device.CarvingDevice,
      spec: targets.CarvingTargetSpec,
  ) -> None:
    vprint = carving_physics.evaluate_virtual_brayer_print(
        dev.block,
        brayer_bridge_radius_m=spec.brayer_bridge_radius_m,
        soft_sag_depth_m=spec.soft_sag_depth_m,
        proud_tol_m=spec.proud_tol_m,
    )
    depth = dev.block.initial_height_m.astype(
        np.float64
    ) - dev.block.height_m.astype(np.float64)
    tgt = dev.compiled_target
    carved = depth > spec.proud_tol_m
    tp = int((tgt.target_mask & (~vprint.inked_mask)).sum())
    fp = int((tgt.forbidden_mask & carved).sum())
    n_tc = int((tgt.target_mask & carved).sum())
    expected_chatter = (
        float((tgt.target_mask & vprint.chatter_mask).sum()) / n_tc
        if n_tc > 0
        else 0.0
    )
    expected_vol_mm3 = float(
        np.maximum(
            0.0,
            dev.block.initial_height_m.astype(np.float64)
            - dev.block.height_m.astype(np.float64),
        ).sum()
        * dev.block.dx_m
        * dev.block.dy_m
        * 1.0e9
    )
    self.assertAlmostEqual(
        dev._recall, tp / tgt.target_count, places=12  # pylint: disable=protected-access
    )
    self.assertAlmostEqual(
        dev._outside_ratio, fp / tgt.target_count, places=12  # pylint: disable=protected-access
    )
    self.assertAlmostEqual(
        dev._chatter_frac, expected_chatter, places=12  # pylint: disable=protected-access
    )
    self.assertAlmostEqual(
        dev._removed_vol_mm3, expected_vol_mm3, places=9  # pylint: disable=protected-access
    )
    self.assertAlmostEqual(
        dev.block.min_height_m, float(dev.block.height_m.min()), places=12
    )

  def test_default_dense_reward_termination_and_fr3_bitmasks(self) -> None:
    env = flat_scene.build_env(
        evals.make_eval('straight_line', include_cameras=False)
    )
    model = env.device_layer.sim.mj_model
    platen_id = int(model.geom('platen').id)
    bezel_id = int(model.geom('bezel_nx').id)
    tile_id = int(model.geom('tile_geom_0_0').id)
    for idx in range(8):
      gid = int(model.geom(f'arm/fr3_link{idx}_collision').id)
      ct = int(model.geom_contype[gid])
      ca = int(model.geom_conaffinity[gid])
      self.assertEqual(ct, scene.BIT_ROBOT)
      self.assertEqual(ca, scene.ROBOT_AFFINITY)
      for other in (platen_id, bezel_id):
        oct_ = int(model.geom_contype[other])
        oca = int(model.geom_conaffinity[other])
        self.assertTrue(bool((ct & oca) or (oct_ & ca)))
      self.assertFalse(
          bool(
              (ct & int(model.geom_conaffinity[tile_id]))
              or (int(model.geom_contype[tile_id]) & ca)
          )
      )
    vis_id = int(model.geom('arm/fr3_link0_geom_0').id)
    self.assertEqual(int(model.geom_contype[vis_id]), 0)
    self.assertEqual(int(model.geom_conaffinity[vis_id]), 0)

    hold = {
        'arm/ctrl': torch.tensor(
            [fr3.FR3_READY_QPOS], dtype=torch.float32, device='cpu'
        )
    }
    carving = task.find_carving_device(env)
    top = carving.carving_config.substrate.thickness_m

    # DISABLED mode: success terminates with positive dense + terminal reward.
    env.auto_reset_mode = reaf_sim.AutoResetMode.DISABLED
    env.reset()
    ts_mid = env.step(hold)
    self.assertEqual(int(ts_mid.step_type[0]), int(dm_env.StepType.MID))
    self.assertAlmostEqual(float(ts_mid.reward['reward'].item()), 0.0, places=4)
    carving.block.height_m[carving.compiled_target.target_mask] = top - 0.0015
    carving.block.mark_all_dirty()
    carving._recompute_print_metrics()  # pylint: disable=protected-access
    ts_ok = env.step(hold)
    self.assertEqual(int(ts_ok.step_type[0]), int(dm_env.StepType.LAST))
    self.assertAlmostEqual(
        float(ts_ok.reward['reward'].item()), 16.0, delta=0.5
    )
    self.assertAlmostEqual(
        float(ts_ok.reward['terms']['weighted/terminal_success'].item()),
        5.0,
        places=3,
    )
    self.assertTrue(carving.overlay_state().success)

    # SYNC mode: failure emits LAST with negative reward, then next step resets.
    env.auto_reset_mode = reaf_sim.AutoResetMode.SYNC
    env.reset()
    self.assertFalse(carving.overlay_state().success)
    carving.block.height_m[10:26, 10:26] = 0.0
    carving.block.mark_all_dirty()
    carving._recompute_print_metrics()  # pylint: disable=protected-access
    ts_fail = env.step(hold)
    self.assertEqual(int(ts_fail.step_type[0]), int(dm_env.StepType.LAST))
    self.assertLess(float(ts_fail.reward['reward'].item()), -9.0)
    self.assertTrue(carving.overlay_state().failure)
    ts_after = env.step(hold)
    self.assertEqual(int(ts_after.step_type[0]), int(dm_env.StepType.FIRST))
    self.assertFalse(carving.overlay_state().failure)

  def _make_standalone_sim(
      self, cfg: config.CarvingConfig
  ) -> tuple[mujoco.MjSpec, reaf_sim.Simulator, carving_device.CarvingDevice]:
    block = carving_physics.BlockState(cfg.substrate, cfg.tile_cells)
    spec = scene.build_arena_spec(
        cfg, block, include_shaving_pool=True, include_camera_arm=False
    )
    bx, by = cfg.block_center_xy_m
    scene.attach_gouge_tool(
        spec,
        spec.worldbody,
        cfg.gouge,
        pos=(bx, by, cfg.block_top_z_m + 0.08),
        tcp_offset_tool_m=cfg.tcp_offset_tool_m,
        add_freejoint=True,
    )
    sim = reaf_sim.Simulator(mj_spec=spec, nworld=1, impl=reaf_sim.Impl.CPP)
    dev = carving_device.CarvingDevice(
        carving_config=cfg, target=targets.get_target('straight_line')
    )
    dev.initialize(sim)
    sim.forward()
    dev.reset(sim)
    sim.forward()
    dev.on_begin_stepping(sim)
    return spec, sim, dev

  @parameterized.named_parameters(
      ('softcut_hinged', 'essdee_softcut_stained', ('hinged', 'tear')),
      ('lino_snap', 'essdee_traditional_lino', ('snap',)),
  )
  def test_engaged_cut_ft_and_vertical_lift_exit(
      self, substrate_name: str, expected_events: tuple[str, ...]
  ) -> None:
    cfg = dataclasses.replace(
        config.make_config(substrate_name, 'v_60_3mm'),
        enable_chip_breakage=False,
    )
    _, sim, dev = self._make_standalone_sim(cfg)
    model = sim.mj_model
    data = sim.mj_data
    tip_pos_b, tip_rot_b = scene.default_tip_frame_in_body(cfg.gouge)
    pitch = math.radians(24.0)
    cp, sp = math.cos(pitch), math.sin(pitch)
    tip_rot = np.array(
        [[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64
    )
    body_rot = tip_rot @ tip_rot_b.T
    body_quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(body_quat, body_rot.ravel())
    jnt = model.joint('tool_free')
    qadr, dadr = int(jnt.qposadr[0]), int(jnt.dofadr[0])
    bx, by = cfg.block_center_xy_m
    top_z = cfg.block_top_z_m

    def _step_tip(
        tx: float, tz: float, vel: tuple[float, float, float]
    ) -> None:
      tip_w = np.array([tx, by, tz], dtype=np.float64)
      data.qpos[qadr : qadr + 3] = tip_w - body_rot @ tip_pos_b
      data.qpos[qadr + 3 : qadr + 7] = body_quat
      data.qvel[dadr : dadr + 3] = vel
      data.qvel[dadr + 3 : dadr + 6] = 0.0
      dev.set_substep_commands(sim, {})
      np.testing.assert_allclose(
          data.xfrc_applied[dev.block_body_id, :3],
          -data.xfrc_applied[dev.tool_body_id, :3],
          atol=1e-12,
      )
      mujoco.mj_step(model, data)
      dev.on_substep(sim)

    x_end = bx - 0.015
    for i in range(40):
      x_end = bx - 0.015 + 0.00025 * i
      _step_tip(x_end, top_z - 0.0012, (0.025, 0.0, 0.0))
    dev.on_step(sim)
    ov_cut = dev.overlay_state()
    self.assertTrue(ov_cut.is_cutting)
    self.assertGreater(ov_cut.removed_volume_mm3, 0.5)
    self.assertGreater(float(np.linalg.norm(ov_cut.ft_force_n)), 0.5)
    self.assertGreaterEqual(dev.ribbons.active_node_count, 6)

    # Pause in place while still engaged, then lift vertically straight out.
    for _ in range(3):
      _step_tip(x_end, top_z - 0.0012, (0.0, 0.0, 0.0))
    events: list[str] = []
    for dz in (0.002, 0.012):
      _step_tip(x_end, top_z + dz, (0.0, 0.0, 0.02))
      dev.on_step(sim)
      ev = dev.overlay_state().exit_event
      if ev:
        events.append(ev)
    self.assertEqual(tuple(events), expected_events)
    self.assertEqual(dev.overlay_state().active_shavings, 1)
    self.assertEqual(dev.ribbons.active_node_count, 0)

  def test_shaving_spawn_omega_copy_park_and_zero_debris_overflow(
      self,
  ) -> None:
    cfg = config.make_config('essdee_softcut_stained')
    spec, sim, dev = self._make_standalone_sim(cfg)
    model = sim.mj_model
    data = sim.mj_data
    scratch = mujoco.MjData(model)
    m = cfg.debris_nodes_per_curl
    t = np.linspace(0.0, 1.0, m)
    # Tilted 3D curve so principal-axis frame `evecs` is not aligned with world.
    centers_b = np.column_stack([
        0.012 * t,
        0.009 * t + 0.003 * np.sin(math.pi * t),
        cfg.substrate.thickness_m + 0.005 + 0.004 * t,
    ])
    normals_b = np.tile(np.array([0.0, 0.0, 1.0]), (m, 1))
    widths_m = np.full(m, 0.0015, dtype=np.float64)
    sh = carving_physics.SpawnedShaving(
        slot=0,
        centers_b=centers_b,
        widths_m=widths_m,
        normals_b=normals_b,
        left_b=np.array([-0.6, 0.8, 0.0]),
        volume_m3=2.0e-8,
        mass_kg=2.5e-5,
        is_midcut_break=False,
    )
    # Negative slot is rejected without touching active_curl_skin.
    self.assertIsNone(
        scene.spawn_shaving_in_model(
            model,
            data,
            scratch,
            dev.block,
            dev.ribbons,
            cfg,
            dev.block_body_id,
            dev.debris_skin_id,
            dev.shaving_slots,
            dataclasses.replace(sh, slot=-2),
        )
    )
    omega_w = np.array([1.7, -2.3, 0.9], dtype=np.float64)
    mass = scene.spawn_shaving_in_model(
        model,
        data,
        scratch,
        dev.block,
        dev.ribbons,
        cfg,
        dev.block_body_id,
        dev.debris_skin_id,
        dev.shaving_slots,
        sh,
        init_vel_world=np.array([0.01, -0.02, 0.03]),
        init_omega_world=omega_w,
    )
    self.assertIsNotNone(mass)
    slot = dev.shaving_slots[0]
    # Body pose is immediately refreshed (not left at park_pos).
    np.testing.assert_allclose(
        data.xpos[slot.body_id],
        data.qpos[slot.qpos_adr : slot.qpos_adr + 3],
        atol=1e-12,
    )
    # World-frame angular velocity matches `init_omega_world` after rotation.
    mujoco.mj_comPos(model, data)
    mujoco.mj_comVel(model, data)
    vel_buf = np.zeros(6, dtype=np.float64)
    mujoco.mj_objectVelocity(
        model, data, mujoco.mjtObj.mjOBJ_BODY, slot.body_id, vel_buf, 0
    )
    np.testing.assert_allclose(vel_buf[:3], omega_w, atol=1e-9)
    self.assertFalse(
        np.allclose(data.qvel[slot.dof_adr + 3 : slot.dof_adr + 6], omega_w)
    )

    # copy_dynamic_fields_to preserves geom_sameframe, subtreemass, dof_length.
    dst_model = spec.compile()
    dev.copy_dynamic_fields_to(dst_model)
    dst_data = mujoco.MjData(dst_model)
    dst_data.qpos[:] = data.qpos
    mujoco.mj_kinematics(dst_model, dst_data)
    self.assertEqual(
        float(dst_model.body_subtreemass[0]), float(model.body_subtreemass[0])
    )
    np.testing.assert_allclose(
        dst_model.dof_length[slot.dof_adr : slot.dof_adr + 6],
        model.dof_length[slot.dof_adr : slot.dof_adr + 6],
    )
    for gid in slot.geom_ids:
      self.assertEqual(
          int(dst_model.geom_sameframe[gid]), int(model.geom_sameframe[gid])
      )
      np.testing.assert_allclose(
          dst_data.geom_xpos[gid], data.geom_xpos[gid], atol=1e-12
      )
    self.assertGreater(
        float(
            np.linalg.norm(
                dst_data.geom_xpos[slot.geom_ids[0]]
                - dst_data.xpos[slot.body_id]
            )
        ),
        1e-3,
    )

    # park_all_shavings restores capsule pose, size, sameframe, and fluid flag.
    scene.park_all_shavings(model, data, dev.shaving_slots, scratch)
    for gid in slot.geom_ids:
      np.testing.assert_allclose(model.geom_pos[gid], 0.0)
      np.testing.assert_allclose(model.geom_quat[gid], (1.0, 0.0, 0.0, 0.0))
      np.testing.assert_allclose(model.geom_size[gid], (0.0004, 0.0008, 0.0))
      self.assertEqual(float(model.geom_fluid[gid, 0]), 0.0)
      np.testing.assert_allclose(model.geom_fluid[gid, 6:12], 0.0)
      self.assertEqual(
          int(model.geom_sameframe[gid]),
          int(mujoco.mjtSameFrame.mjSAMEFRAME_BODY),
      )

    # max_debris_curls=0 overflow does not divide by zero and conserves volume.
    cfg_no_debris = dataclasses.replace(
        cfg,
        max_debris_curls=0,
        max_active_ribbon_nodes=12,
        enable_chip_breakage=True,
    )
    rib = carving_physics.RibbonCurlState(cfg_no_debris)
    wrench = carving_physics.StepWrench(
        force_on_block_world=np.zeros(3),
        torque_on_block_world=np.zeros(3),
        contact_point_world=np.zeros(3),
        cut_area_m2=1e-6,
        cut_width_m=0.0015,
        mean_depth_m=0.001,
        advance_m=0.001,
        clog_state=0.0,
        hitting_backing=False,
        is_cutting=True,
        exit_event='',
    )
    for _ in range(30):
      self.assertEmpty(
          rib.update(
              dev.block,
              np.array([0.0, 0.0, cfg.substrate.thickness_m]),
              np.eye(3),
              wrench,
              removed_volume_m3=1e-9,
          )
      )
    self.assertEmpty(
        rib.update(
            dev.block,
            np.array([0.0, 0.0, cfg.substrate.thickness_m]),
            np.eye(3),
            dataclasses.replace(wrench, advance_m=100.0),
            removed_volume_m3=5e-9,
        )
    )
    self.assertEmpty(
        rib.update(
            dev.block,
            np.array([0.0, 0.0, cfg.substrate.thickness_m]),
            np.eye(3),
            dataclasses.replace(wrench, advance_m=float('inf')),
            removed_volume_m3=0.0,
        )
    )
    self.assertAlmostEqual(
        float(rib._active_vols.sum()), 35e-9, delta=1e-18  # pylint: disable=protected-access
    )
    with self.assertRaisesRegex(ValueError, 'ribbon_step_m'):
      carving_physics.RibbonCurlState(dataclasses.replace(cfg, ribbon_step_m=0))

  def test_domain_randomize_reset_and_boundary_guards(self) -> None:
    base = config.make_config(evals.DEFAULT_SUBSTRATE_NAME, 'v_60_3mm')
    dr_cfg = config.domain_randomize(base, np.random.default_rng(7))
    dr_cfg = dataclasses.replace(
        dr_cfg,
        substrate=dataclasses.replace(
            dr_cfg.substrate, thickness_variation_m=0.00025
        ),
    )
    _, sim, dev = self._make_standalone_sim(dr_cfg)
    ov = dev.overlay_state()
    self.assertFalse(ov.failure)
    self.assertEqual(ov.outside_carved_ratio, 0.0)
    self.assertEqual(ov.recall, 0.0)
    self._assert_metrics_match_full_grid(dev, dev.target_spec)

    # Mismatched model is rejected by CarvingDevice hooks.
    other_sim = mock.create_autospec(reaf_sim.Simulator, instance=True)
    other_sim.mj_model = mujoco.MjSpec().compile()
    with self.assertRaisesRegex(RuntimeError, 'not initialized'):
      dev.set_substep_commands(other_sim, {})
    with self.assertRaisesRegex(ValueError, 'Missing tile asset'):
      scene.resolve_tiles(other_sim.mj_model, dev.block)

    # Renderer upload guards missing mjr_context and out-of-range IDs.
    fake_renderer = mock.create_autospec(mujoco.Renderer, instance=True)
    fake_renderer._gl_context = None  # pylint: disable=protected-access
    fake_renderer._mjr_context = None  # pylint: disable=protected-access
    gens = np.full(dev.num_tiles, -1, dtype=np.int64)
    n_up, rib_gen = dev.sync_renderer(fake_renderer, gens, -1)
    self.assertEqual((n_up, rib_gen), (0, -1))
    self.assertTrue(bool((gens == -1).all()))
    fake_ctx = mock.create_autospec(mujoco.MjrContext, instance=True)
    fake_ctx.ntexture = 0
    fake_ctx.rangeHField = 0
    fake_renderer._mjr_context = fake_ctx  # pylint: disable=protected-access
    with self.assertRaisesRegex(ValueError, 'out of range'):
      dev.sync_renderer(fake_renderer, gens, -1)

    # NaN coordinates/depths do not raise or poison height_m.
    vals, in_b = dev.block.bilinear_sample(
        np.array([float('nan'), 0.0]), np.array([0.0, float('nan')])
    )
    self.assertFalse(bool(in_b.any()))
    self.assertTrue(bool(np.all(np.isfinite(vals))))
    self.assertEqual(
        dev.block.lower_bilinear_footprint(
            np.array([[0.0, 0.0, float('nan')]], dtype=np.float64)
        ),
        0.0,
    )
    self.assertTrue(bool(np.all(np.isfinite(dev.block.height_m))))

    # 1-cell remainder tile texture matches sync_visuals_cpu dimensions.
    tiny_sub = dataclasses.replace(
        base.substrate, size_x_m=0.008, size_y_m=0.008, grid_spacing_m=0.001
    )
    tiny_cfg = dataclasses.replace(
        base, substrate=tiny_sub, tile_cells=7, texels_per_cell=1
    )
    tiny_block = carving_physics.BlockState(tiny_sub, tiny_cfg.tile_cells)
    tiny_model = scene.build_arena_spec(
        tiny_cfg, tiny_block, include_shaving_pool=False
    ).compile()
    tiny_tiles = scene.resolve_tiles(tiny_model, tiny_block)
    updated = scene.sync_visuals_cpu(
        tiny_model,
        tiny_block,
        carving_physics.RibbonCurlState(tiny_cfg),
        tiny_cfg,
        tiny_tiles,
        -1,
        -1,
    )
    self.assertLen(updated, 4)
    with self.assertRaisesRegex(ValueError, 'texels_per_cell'):
      scene.build_arena_spec(
          dataclasses.replace(tiny_cfg, texels_per_cell=0), tiny_block
      )

    # CarvingVisualBridge drops dead entries once the device is collected.
    bridge = carving_device.CarvingVisualBridge()
    bridge.register(sim.mj_model, dev)
    self.assertIs(bridge.get(sim.mj_model), dev)
    del dev
    gc.collect()
    self.assertEmpty(bridge._devices)  # pylint: disable=protected-access

  def test_subthreshold_lowering_marks_tiles_dirty_and_reports_volume(
      self,
  ) -> None:
    sub = config.SubstrateSpec(
        name='test_subthreshold',
        size_x_m=0.015,
        size_y_m=0.015,
        grid_spacing_m=0.001,
        thickness_m=0.005,
    )
    block = carving_physics.BlockState(sub, tile_cells=8)
    block.dirty_tiles[:] = False
    block.hfield_dirty_tiles[:] = False

    pts = np.array([[0.0, 0.0, sub.thickness_m - 5e-8]], dtype=np.float64)
    removed = block.lower_bilinear_footprint(pts, radius_cells=2.0)

    self.assertGreater(removed, 0.0)
    self.assertAlmostEqual(block.last_removed_volume_m3, removed, places=15)
    self.assertAlmostEqual(block.carved_volume_m3(), removed, places=15)
    self.assertTrue(bool(block.dirty_tiles.any()))
    self.assertTrue(bool(block.hfield_dirty_tiles.any()))


if __name__ == '__main__':
  absltest.main()
