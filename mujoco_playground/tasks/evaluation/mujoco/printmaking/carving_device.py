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

"""REAF `Device` wrappers for CPU MuJoCo block carving and live camera uploads.

`CarvingDevice` adapts `BlockState`, `CarvingMechanics`, `RibbonCurlState`, and
the pooled `freejoint` shaving helpers from `scene.py` into `reaf-sim`'s
substep loop (`set_substep_commands -> mj_step -> on_substep -> on_step`). It
strictly requires `impl="cpp"` and `nworld=1` because heightfield carving,
dynamic per-tile albedo textures, and pooled shaving `mj_setConst` mutate the
live CPU `MjModel`.

`CarvingCameraDevice` is a standalone `reaf_sim.Device` owning its own
`mujoco.Renderer` that lazily uploads only the tiles whose generation counter
advanced since that renderer's last upload, so multiple camera devices (each
owning its own OpenGL context) stay in sync without double-uploading unchanged
tiles.
"""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
import math
import weakref

from dm_env import specs
import mujoco
from mujoco_playground.tasks.evaluation.mujoco.printmaking import carving_physics
from mujoco_playground.tasks.evaluation.mujoco.printmaking import config
from mujoco_playground.tasks.evaluation.mujoco.printmaking import scene as scene_mod
from mujoco_playground.tasks.evaluation.mujoco.printmaking import targets
import numpy as np
from reaf.simulation import torch as reaf_sim
import torch

_logger = logging.getLogger(__name__)

DEFAULT_CARVING_DEVICE_NAME = 'carving'
_BLOCK_BODY_NAME = 'block'
_FT_FORCE_SENSOR_NAME = 'block_ft_force'
_FT_TORQUE_SENSOR_NAME = 'block_ft_torque'
_ACTIVE_SKIN_NAME = 'active_curl_skin'
_DEBRIS_SKIN_NAME = 'debris_curls_skin'
_RIBBON_TEX_NAME = 'ribbon_two_tone'
_PLATEN_MARGIN_M = 0.010
_PEDESTAL_RADIUS_M = 0.042
# Remaining height at or below which an unbacked block is considered pierced
# (`BlockState.lower_bilinear_footprint` clamps `height_m >= 0.0`).
_UNBACKED_CUT_THROUGH_HEIGHT_M = 1.0e-4


@dataclasses.dataclass(frozen=True)
class OverlayState:
  """Lightweight snapshot of live carving telemetry for Studio visualization."""

  ft_force_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
  ft_torque_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)
  cop_valid: bool = False
  cop_xy_m: tuple[float, float] = (0.0, 0.0)
  tip_pos_world: tuple[float, float, float] = (0.0, 0.0, 0.0)
  is_cutting: bool = False
  depth_mm: float = 0.0
  clog: float = 0.0
  progress: float = 0.0
  recall: float = 0.0
  precision: float = 1.0
  f1: float = 0.0
  chatter_fraction: float = 0.0
  outside_carved_ratio: float = 0.0
  removed_volume_mm3: float = 0.0
  pierced_area_mm2: float = 0.0
  active_shavings: int = 0
  success: bool = False
  failure: bool = False
  exit_event: str = ''
  model_version: int = 0
  reset_version: int = 0
  stroke_end_version: int = 0
  target_name: str = ''
  target_contours_xy_m: tuple[tuple[tuple[float, float], ...], ...] = ()
  block_center_xy_m: tuple[float, float] = (0.48, 0.0)
  block_top_z_m: float = 0.055
  ft_site_z_m: float = 0.032


class CarvingVisualBridge:
  """Links a `CarvingDevice` to sibling `CarvingCameraDevice` instances.

  Keyed by `id(simulator.mj_model)` with weak references so repeated
  `build_env()` calls on the same config stay isolated and leak-free.
  """

  def __init__(self) -> None:
    self._devices: weakref.WeakValueDictionary[int, CarvingDevice] = (
        weakref.WeakValueDictionary()
    )

  def register(self, model: mujoco.MjModel, device: CarvingDevice) -> None:
    """Associates compiled `model` with its `CarvingDevice`."""
    self._devices[id(model)] = device

  def get(self, model: mujoco.MjModel) -> CarvingDevice | None:
    """Returns the `CarvingDevice` bound to `model`, or `None` if absent."""
    dev = self._devices.get(id(model))
    if dev is None:
      return None
    if dev.mj_model is not model:
      self._devices.pop(id(model), None)
      return None
    return dev


class CarvingDevice(reaf_sim.Device):
  """CPU MuJoCo carving mechanics, 6-axis F/T sensor, and target grader."""

  def __init__(
      self,
      *,
      carving_config: config.CarvingConfig,
      target: targets.CarvingTargetSpec,
      tool_body_name: str = 'tool_body',
      tip_site_name: str = 'blade_tip',
      visual_bridge: CarvingVisualBridge | None = None,
      show_target_guide: bool = True,
      seed: int = 0,
      name: str = '',
      nworld: int = 1,
      xpu_device: str = 'cpu',
  ) -> None:
    super().__init__()
    if nworld != 1:
      raise ValueError(
          f'CarvingDevice only supports nworld=1; got nworld={nworld}.'
      )
    if xpu_device != 'cpu':
      raise ValueError(
          f"CarvingDevice only supports xpu_device='cpu'; got {xpu_device!r}."
      )
    self._name = name or DEFAULT_CARVING_DEVICE_NAME
    self._xpu_device = xpu_device
    self._cfg = carving_config
    self._target_spec = target
    self._tool_body_name = tool_body_name
    self._tip_site_name = tip_site_name
    self._visual_bridge = visual_bridge
    self._seed = seed
    self._rng = np.random.default_rng(seed)
    self._reset_count = 0

    self.block = carving_physics.BlockState(
        carving_config.substrate, carving_config.tile_cells
    )
    self.mechanics = carving_physics.CarvingMechanics(carving_config)
    self.ribbons = carving_physics.RibbonCurlState(carving_config)
    self.compiled_target = targets.compile_target(target, self.block)
    self._guide_mask = (
        self.compiled_target.guide_mask if show_target_guide else None
    )
    # Precompute tight target and padded virtual-brayer crop bounds so print
    # grading matches `evaluate_virtual_brayer_print` without scanning untouched
    # cells across the full grid.
    self._brayer_rad_x = max(
        1, int(round(target.brayer_bridge_radius_m / self.block.dx_m))
    )
    self._brayer_rad_y = max(
        1, int(round(target.brayer_bridge_radius_m / self.block.dy_m))
    )
    t_mask = self.compiled_target.target_mask
    t_rows = np.flatnonzero(t_mask.any(axis=1))
    t_cols = np.flatnonzero(t_mask.any(axis=0))
    if t_rows.size > 0 and t_cols.size > 0:
      tr0, tr1 = int(t_rows[0]), int(t_rows[-1]) + 1
      tc0, tc1 = int(t_cols[0]), int(t_cols[-1]) + 1
    else:
      tr0 = tr1 = tc0 = tc1 = 0
    self._target_box = (tr0, tr1, tc0, tc1)
    self._target_mask_crop = np.ascontiguousarray(t_mask[tr0:tr1, tc0:tc1])
    br0 = max(0, tr0 - self._brayer_rad_y)
    br1 = min(self.block.nrow, tr1 + self._brayer_rad_y)
    bc0 = max(0, tc0 - self._brayer_rad_x)
    bc1 = min(self.block.ncol, tc1 + self._brayer_rad_x)
    self._brayer_box = (br0, br1, bc0, bc1)
    self._brayer_pad = (
        self._brayer_rad_y - (tr0 - br0),
        self._brayer_rad_y - (br1 - tr1),
        self._brayer_rad_x - (tc0 - bc0),
        self._brayer_rad_x - (bc1 - tc1),
    )
    self._full_fp_scan = target.proud_tol_m <= 1e-6

    self._tcp_offset_tool_m = np.asarray(
        carving_config.tcp_offset_tool_m, dtype=np.float64
    )
    self._has_tcp_offset = bool(np.linalg.norm(self._tcp_offset_tool_m) > 1e-12)
    self._vel_buf = np.zeros(6, dtype=np.float64)

    # Bound in initialize().
    self._mj_model: mujoco.MjModel | None = None
    self._const_scratch: mujoco.MjData | None = None
    self.block_body_id = -1
    self.tool_body_id = -1
    self.tip_site_id = -1
    self.active_skin_id = -1
    self.debris_skin_id = -1
    self.ribbon_tex_id = -1
    self._ft_force_adr = 0
    self._ft_torque_adr = 0
    self.tiles: tuple[scene_mod.TileHandle, ...] = ()
    self.shaving_slots: tuple[scene_mod.ShavingSlot, ...] = ()
    self._shaving_active = np.zeros(0, dtype=bool)
    self._shaving_masses_kg = np.zeros(0, dtype=np.float64)
    self._last_wind = np.zeros(3, dtype=np.float64)
    self._last_gravity = np.zeros(3, dtype=np.float64)
    self._tile_gen = np.zeros(0, dtype=np.int64)
    self._ribbon_tex_gen = 0

    # Sync / version counters read by Studio sync plugins.
    self._model_version = 0
    self._reset_version = 0
    self._stroke_end_version = 0

    # Substep accumulators reset at the start of every control step.
    self._tare_fx = 0.0
    self._tare_fy = 0.0
    self._tare_fz = 0.0
    self._tare_tx = 0.0
    self._tare_ty = 0.0
    self._tare_tz = 0.0
    self._substep_count = 0
    self._substep_fx = 0.0
    self._substep_fy = 0.0
    self._substep_fz = 0.0
    self._substep_tx = 0.0
    self._substep_ty = 0.0
    self._substep_tz = 0.0
    self._substep_max_force_n = 0.0
    self._substep_removed_vol_m3 = 0.0
    self._substep_hitting_backing = False
    self._substep_tip_violation = False
    self._substep_any_cutting = False
    self._substep_last_depth_m = 0.0
    self._substep_last_clog = 0.0
    self._substep_last_exit_event = ''
    self._pending_wrench: carving_physics.StepWrench | None = None
    self._pending_tip_vel_eff = np.zeros(3, dtype=np.float64)
    self._was_cutting_step = False

    # Cached virtual-brayer metrics (recomputed only on cut or reset).
    self._recall = 0.0
    self._precision = 1.0
    self._f1 = 0.0
    self._outside_ratio = 0.0
    self._chatter_frac = 0.0
    self._mean_target_depth_m = 0.0
    self._backing_pen_m = 0.0
    self._pierced_area_m2 = 0.0
    self._cut_through = False
    self._removed_vol_mm3 = 0.0
    self._prev_f1 = 0.0
    self._prev_retract_frac = 0.0
    self._prev_outside_ratio = 0.0
    self._prev_success = False
    self._prev_failure = False
    self._latched_failure = False
    self._last_overlay = OverlayState(
        target_name=target.name,
        target_contours_xy_m=target.contours_xy_m,
        block_center_xy_m=carving_config.block_center_xy_m,
        block_top_z_m=carving_config.block_top_z_m,
        ft_site_z_m=carving_config.ft_site_z_m,
    )

    p = self._name
    self._specs: dict[str, specs.Array] = {
        f'{p}/ft_force_n': specs.Array(shape=(3,), dtype=np.float32),
        f'{p}/ft_torque_nm': specs.Array(shape=(3,), dtype=np.float32),
        f'{p}/ft_wrench': specs.Array(shape=(6,), dtype=np.float32),
        f'{p}/cop_xy_m': specs.Array(shape=(2,), dtype=np.float32),
        f'{p}/cop_valid': specs.Array(shape=(), dtype=bool),
        f'{p}/recall': specs.Array(shape=(), dtype=np.float32),
        f'{p}/precision': specs.Array(shape=(), dtype=np.float32),
        f'{p}/f1': specs.Array(shape=(), dtype=np.float32),
        f'{p}/outside_carved_ratio': specs.Array(shape=(), dtype=np.float32),
        f'{p}/chatter_fraction': specs.Array(shape=(), dtype=np.float32),
        f'{p}/mean_target_depth_m': specs.Array(shape=(), dtype=np.float32),
        f'{p}/removed_volume_mm3': specs.Array(shape=(), dtype=np.float32),
        f'{p}/backing_penetration_m': specs.Array(shape=(), dtype=np.float32),
        f'{p}/pierced_area_mm2': specs.Array(shape=(), dtype=np.float32),
        f'{p}/hitting_backing': specs.Array(shape=(), dtype=bool),
        f'{p}/max_force_n': specs.Array(shape=(), dtype=np.float32),
        f'{p}/tip_clearance_m': specs.Array(shape=(), dtype=np.float32),
        f'{p}/is_cutting': specs.Array(shape=(), dtype=bool),
        f'{p}/active_shavings': specs.Array(shape=(), dtype=np.float32),
        f'{p}/pattern_done': specs.Array(shape=(), dtype=bool),
        f'{p}/progress': specs.Array(shape=(), dtype=np.float32),
        f'{p}/delta_f1': specs.Array(shape=(), dtype=np.float32),
        f'{p}/delta_retract': specs.Array(shape=(), dtype=np.float32),
        f'{p}/delta_outside_ratio': specs.Array(shape=(), dtype=np.float32),
        f'{p}/success': specs.Array(shape=(), dtype=bool),
        f'{p}/failure': specs.Array(shape=(), dtype=bool),
        f'{p}/just_succeeded': specs.Array(shape=(), dtype=bool),
        f'{p}/just_failed': specs.Array(shape=(), dtype=bool),
        f'{p}/target_print_rgb': specs.Array(
            shape=self.compiled_target.target_print_rgb.shape,
            dtype=np.uint8,
        ),
    }
    self._out: dict[str, torch.Tensor] = {
        k: torch.zeros(
            (1,) + s.shape,
            dtype=reaf_sim.NUMPY_TO_TORCH_DTYPE[s.dtype],
            device=xpu_device,
        )
        for k, s in self._specs.items()
    }
    self._out[f'{p}/precision'].fill_(1.0)
    self._out[f'{p}/target_print_rgb'][0].copy_(
        torch.from_numpy(self.compiled_target.target_print_rgb)
    )

  @property
  def name(self) -> str:
    return self._name

  @property
  def mj_model(self) -> mujoco.MjModel | None:
    return self._mj_model

  @property
  def carving_config(self) -> config.CarvingConfig:
    return self._cfg

  @property
  def target_spec(self) -> targets.CarvingTargetSpec:
    return self._target_spec

  @property
  def num_tiles(self) -> int:
    return len(self.tiles)

  def overlay_state(self) -> OverlayState:
    """Returns the latest immutable overlay snapshot for Studio rendering."""
    return self._last_overlay

  def substep_measurements_spec(self) -> Mapping[str, specs.Array]:
    return self._specs

  def initialize(self, simulator: reaf_sim.Simulator) -> None:
    """Validates CPU single-world execution and resolves compiled MuJoCo IDs."""
    if simulator.impl != reaf_sim.Impl.CPP:
      raise ValueError(
          'CarvingDevice only supports impl="cpp" (CPU MuJoCo with mutable'
          f' hfields and textures); got impl={simulator.impl!r}.'
      )
    if simulator.nworld != 1:
      raise ValueError(
          'CarvingDevice only supports nworld=1; got'
          f' nworld={simulator.nworld}.'
      )
    model = simulator.mj_model
    self._mj_model = None
    self._const_scratch = None

    def _require(obj_type: mujoco.mjtObj, obj_name: str, label: str) -> int:
      idx = int(mujoco.mj_name2id(model, obj_type, obj_name))
      if idx < 0:
        raise ValueError(f'{label} {obj_name!r} not found in compiled model.')
      return idx

    self.block_body_id = _require(
        mujoco.mjtObj.mjOBJ_BODY, _BLOCK_BODY_NAME, 'Block body'
    )
    self.tool_body_id = _require(
        mujoco.mjtObj.mjOBJ_BODY, self._tool_body_name, 'Tool body'
    )
    self.tip_site_id = _require(
        mujoco.mjtObj.mjOBJ_SITE, self._tip_site_name, 'Tip site'
    )
    frc_id = _require(
        mujoco.mjtObj.mjOBJ_SENSOR,
        _FT_FORCE_SENSOR_NAME,
        'F/T force sensor',
    )
    trq_id = _require(
        mujoco.mjtObj.mjOBJ_SENSOR,
        _FT_TORQUE_SENSOR_NAME,
        'F/T torque sensor',
    )
    self._ft_force_adr = int(model.sensor_adr[frc_id])
    self._ft_torque_adr = int(model.sensor_adr[trq_id])
    self.active_skin_id = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SKIN, _ACTIVE_SKIN_NAME)
    )
    self.debris_skin_id = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SKIN, _DEBRIS_SKIN_NAME)
    )
    self.ribbon_tex_id = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, _RIBBON_TEX_NAME)
    )
    self.tiles = scene_mod.resolve_tiles(model, self.block)
    self.shaving_slots = scene_mod.resolve_shaving_slots(model, self._cfg)
    self._shaving_active = np.zeros(len(self.shaving_slots), dtype=bool)
    self._shaving_masses_kg = np.zeros(
        len(self.shaving_slots), dtype=np.float64
    )
    self._tile_gen = np.zeros(len(self.tiles), dtype=np.int64)
    self._last_wind = np.array(model.opt.wind, dtype=np.float64, copy=True)
    self._last_gravity = np.array(
        model.opt.gravity, dtype=np.float64, copy=True
    )
    self._const_scratch = mujoco.MjData(model)
    self._mj_model = model
    scene_mod.paint_ribbon_texture(
        model, self.ribbon_tex_id, self._cfg.substrate
    )
    self._ribbon_tex_gen += 1
    if self._visual_bridge is not None:
      self._visual_bridge.register(model, self)

  def _require_initialized(
      self, simulator: reaf_sim.Simulator
  ) -> tuple[mujoco.MjModel, mujoco.MjData, mujoco.MjData]:
    """Returns `(model, data, scratch)` after verifying model identity."""
    if (
        self._mj_model is None
        or self._const_scratch is None
        or simulator.mj_model is not self._mj_model
        or self.tip_site_id < 0
        or self.block_body_id < 0
        or self.tool_body_id < 0
    ):
      raise RuntimeError('CarvingDevice is not initialized for this model.')
    return self._mj_model, simulator.mj_data, self._const_scratch

  def _clear_substep_accumulators(self) -> None:
    self._substep_count = 0
    self._substep_fx = 0.0
    self._substep_fy = 0.0
    self._substep_fz = 0.0
    self._substep_tx = 0.0
    self._substep_ty = 0.0
    self._substep_tz = 0.0
    self._substep_max_force_n = 0.0
    self._substep_removed_vol_m3 = 0.0
    self._substep_hitting_backing = False
    self._substep_tip_violation = False
    self._substep_any_cutting = False
    self._substep_last_depth_m = 0.0
    self._substep_last_clog = float(self.mechanics.clog_state)
    self._substep_last_exit_event = ''

  def reset(
      self,
      simulator: reaf_sim.Simulator,
      env_mask: torch.Tensor | None = None,
  ) -> None:
    """Restores flat 1.0f hfields, guide textures, and parked shavings."""
    if env_mask is not None and not bool(env_mask[0]):
      return
    model, data, scratch = self._require_initialized(simulator)
    self._rng = np.random.default_rng(self._seed + self._reset_count)
    self._reset_count += 1
    self.block.reset()
    self.mechanics.reset()
    self.ribbons.reset()
    scene_mod.park_all_shavings(
        model,
        data,
        self.shaving_slots,
        scratch,
        shaving_active=self._shaving_active,
        shaving_masses_kg=self._shaving_masses_kg,
    )
    data.xfrc_applied[self.block_body_id, :] = 0.0
    data.xfrc_applied[self.tool_body_id, :] = 0.0
    self._last_wind[:] = model.opt.wind
    self._last_gravity[:] = model.opt.gravity
    scene_mod.paint_ribbon_texture(
        model, self.ribbon_tex_id, self._cfg.substrate
    )
    self._ribbon_tex_gen += 1
    self.sync_cpu_visuals()
    # All shavings are parked on reset, so no sleeping-shaving wake is needed.
    self.block.hfield_dirty_tiles.fill(False)
    self._clear_substep_accumulators()
    self._pending_wrench = None
    self._was_cutting_step = False
    self._backing_pen_m = 0.0
    self._pierced_area_m2 = 0.0
    self._cut_through = False
    self._latched_failure = False
    self._prev_f1 = 0.0
    self._prev_retract_frac = 0.0
    self._prev_outside_ratio = 0.0
    self._prev_success = False
    self._prev_failure = False
    self._recompute_print_metrics()
    self._reset_version += 1
    self._model_version += 1

  def on_begin_stepping(
      self,
      simulator: reaf_sim.Simulator,
      env_mask: torch.Tensor | None = None,
  ) -> None:
    """Tares the 6-axis F/T baseline after resetters and `forward()` settle."""
    if env_mask is not None and not bool(env_mask[0]):
      return
    _, data, _ = self._require_initialized(simulator)
    sd = data.sensordata
    fa = self._ft_force_adr
    ta = self._ft_torque_adr
    self._tare_fx = -float(sd[fa])
    self._tare_fy = -float(sd[fa + 1])
    self._tare_fz = -float(sd[fa + 2])
    self._tare_tx = -float(sd[ta])
    self._tare_ty = -float(sd[ta + 1])
    self._tare_tz = -float(sd[ta + 2])
    self._clear_substep_accumulators()
    self._publish_step_outputs(data, frc_avg=np.zeros(3), trq_avg=np.zeros(3))

  def set_substep_commands(
      self,
      simulator: reaf_sim.Simulator,
      consumed_substep_commands: Mapping[str, torch.Tensor],
  ) -> None:
    """Computes analytical carving wrench and writes `xfrc_applied` pre-step."""
    del consumed_substep_commands
    model, data, _ = self._require_initialized(simulator)
    if self._shaving_active.any() and (
        not np.array_equal(model.opt.wind, self._last_wind)
        or not np.array_equal(model.opt.gravity, self._last_gravity)
    ):
      self._last_wind[:] = model.opt.wind
      self._last_gravity[:] = model.opt.gravity
      scene_mod.wake_active_shavings(
          data, self.shaving_slots, self._shaving_active
      )
    # Refresh kinematics and spatial velocities for current (qpos, qvel) without
    # running a redundant collision pass before `mj_step`.
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_comVel(model, data)

    tip_pos = data.site_xpos[self.tip_site_id]
    tip_rot = data.site_xmat[self.tip_site_id].reshape(3, 3)
    mujoco.mj_objectVelocity(
        model,
        data,
        mujoco.mjtObj.mjOBJ_SITE,
        self.tip_site_id,
        self._vel_buf,
        0,
    )
    tip_omega = self._vel_buf[:3]
    tip_vel = self._vel_buf[3:]
    if self._has_tcp_offset:
      off_w = tip_rot @ self._tcp_offset_tool_m
      tip_pos_eff = tip_pos + off_w
      tip_vel_eff = tip_vel + np.cross(tip_omega, off_w)
    else:
      tip_pos_eff = tip_pos
      tip_vel_eff = tip_vel
    block_pos = data.xpos[self.block_body_id]
    block_rot = data.xmat[self.block_body_id].reshape(3, 3)
    wrench = self.mechanics.compute_wrench_and_stage_cut(
        block=self.block,
        tip_pos_world=tip_pos_eff,
        tip_rot_world=tip_rot,
        tip_vel_world=tip_vel_eff,
        tip_omega_world=tip_omega,
        block_pos_world=block_pos,
        block_rot_world=block_rot,
        dt_s=float(model.opt.timestep),
    )
    scene_mod.apply_cutting_wrench(
        data, self.block_body_id, self.tool_body_id, wrench
    )
    self._pending_wrench = wrench
    if wrench.is_cutting or wrench.exit_event:
      self._pending_tip_vel_eff[:] = tip_vel_eff

  def on_substep(self, simulator: reaf_sim.Simulator) -> None:
    """Commits staged cut, updates ribbons/shavings, and accumulates F/T."""
    model, data, scratch = self._require_initialized(simulator)
    wrench = self._pending_wrench
    if wrench is None:
      return
    removed_vol = self.mechanics.commit_cut(self.block)
    if removed_vol > 0.0:
      scene_mod.sync_dirty_hfields_cpu(
          model,
          data,
          self.block,
          self.tiles,
          self.block_body_id,
          self.shaving_slots,
          self._shaving_active,
      )
      self._substep_removed_vol_m3 += removed_vol
      self._model_version += 1

    if (
        wrench.is_cutting
        or wrench.exit_event
        or self.ribbons.active_node_count > 0
    ):
      block_pos = data.xpos[self.block_body_id]
      block_rot = data.xmat[self.block_body_id].reshape(3, 3)
      tip_pos_after = data.site_xpos[self.tip_site_id]
      tip_rot_after = data.site_xmat[self.tip_site_id].reshape(3, 3)
      if self._has_tcp_offset:
        tip_pos_after = tip_pos_after + tip_rot_after @ self._tcp_offset_tool_m
      tip_pos_b = block_rot.T @ (tip_pos_after - block_pos)
      tip_rot_b = block_rot.T @ tip_rot_after
      root_pos_b = block_rot.T @ (wrench.contact_point_world - block_pos)
      spawned = self.ribbons.update(
          self.block,
          tip_pos_b,
          tip_rot_b,
          wrench,
          removed_volume_m3=removed_vol,
          root_pos_block=root_pos_b,
          rng=self._rng,
      )
    else:
      spawned = ()
    for sh in spawned:
      v_init = 0.20 * self._pending_tip_vel_eff + np.array([0.0, 0.0, 0.010])
      w_init = np.array([1.2 if (sh.slot % 2 == 0) else -1.2, -0.8, 0.4])
      v_init = v_init + self._rng.normal(0.0, 0.004, size=3)
      w_init = w_init + self._rng.normal(0.0, 0.6, size=3)
      mass_kg = scene_mod.spawn_shaving_in_model(
          model,
          data,
          scratch,
          self.block,
          self.ribbons,
          self._cfg,
          self.block_body_id,
          self.debris_skin_id,
          self.shaving_slots,
          sh,
          init_vel_world=v_init,
          init_omega_world=w_init,
      )
      if mass_kg is not None:
        self._shaving_active[sh.slot] = True
        self._shaving_masses_kg[sh.slot] = mass_kg
        self._model_version += 1
      if sh.is_midcut_break:
        self.mechanics.clog_state *= 0.65

    sd = data.sensordata
    fa = self._ft_force_adr
    ta = self._ft_torque_adr
    fx = -float(sd[fa]) - self._tare_fx
    fy = -float(sd[fa + 1]) - self._tare_fy
    fz = -float(sd[fa + 2]) - self._tare_fz
    tx = -float(sd[ta]) - self._tare_tx
    ty = -float(sd[ta + 1]) - self._tare_ty
    tz = -float(sd[ta + 2]) - self._tare_tz
    self._substep_count += 1
    self._substep_fx += fx
    self._substep_fy += fy
    self._substep_fz += fz
    self._substep_tx += tx
    self._substep_ty += ty
    self._substep_tz += tz
    f_norm = math.sqrt(fx * fx + fy * fy + fz * fz)
    if f_norm > self._substep_max_force_n:
      self._substep_max_force_n = f_norm
    self._substep_hitting_backing = (
        self._substep_hitting_backing or wrench.hitting_backing
    )
    if not self._substep_tip_violation:
      _, _, violated = self._effective_tip_state(data)
      if violated:
        self._substep_tip_violation = True
    self._substep_any_cutting = self._substep_any_cutting or wrench.is_cutting
    self._substep_last_depth_m = float(wrench.mean_depth_m)
    self._substep_last_clog = float(wrench.clog_state)
    if wrench.exit_event:
      self._substep_last_exit_event = wrench.exit_event
      self._stroke_end_version += 1

  def on_step(self, simulator: reaf_sim.Simulator) -> None:
    """Publishes boxcar-averaged F/T, virtual-brayer metrics, and sync state."""
    _, data, _ = self._require_initialized(simulator)
    inv_n = 1.0 / max(1, self._substep_count)
    frc_avg = np.array(
        (
            self._substep_fx * inv_n,
            self._substep_fy * inv_n,
            self._substep_fz * inv_n,
        ),
        dtype=np.float64,
    )
    trq_avg = np.array(
        (
            self._substep_tx * inv_n,
            self._substep_ty * inv_n,
            self._substep_tz * inv_n,
        ),
        dtype=np.float64,
    )
    if self._was_cutting_step and not self._substep_any_cutting:
      if not self._substep_last_exit_event:
        self._stroke_end_version += 1
    self._was_cutting_step = self._substep_any_cutting

    if self._substep_removed_vol_m3 > 0.0:
      self._recompute_print_metrics()

    self._publish_step_outputs(data, frc_avg=frc_avg, trq_avg=trq_avg)
    self._clear_substep_accumulators()

  def _recompute_print_metrics(self) -> None:
    """Grades the current heightfield against the compiled target mask."""
    spec = self._target_spec
    tgt = self.compiled_target
    sub = self._cfg.substrate
    tr0, tr1, tc0, tc1 = self._target_box
    th = tr1 - tr0
    tw = tc1 - tc0
    if th > 0 and tw > 0:
      br0, br1, bc0, bc1 = self._brayer_box
      pt, _, pl, _ = self._brayer_pad
      rad_x = self._brayer_rad_x
      rad_y = self._brayer_rad_y
      init_h = self.block.initial_height_m[br0:br1, bc0:bc1].astype(np.float64)
      cur_h = self.block.height_m[br0:br1, bc0:bc1].astype(np.float64)
      depth_patch = init_h - cur_h
      unc_patch = depth_patch <= spec.proud_tol_m
      # Separable box dilation matching `evaluate_virtual_brayer_print` with
      # zero-padded boundaries outside `[0, nrow) x [0, ncol)`.
      buf_y = np.zeros((th + 2 * rad_y + 1, bc1 - bc0), dtype=np.int32)
      buf_y[1 + pt : 1 + pt + (br1 - br0), :] = unc_patch
      np.cumsum(buf_y, axis=0, out=buf_y)
      win_y = buf_y[1 + 2 * rad_y :] - buf_y[:th]
      buf_x = np.zeros((th, tw + 2 * rad_x + 1), dtype=np.int32)
      buf_x[:, 1 + pl : 1 + pl + (bc1 - bc0)] = win_y > 0
      np.cumsum(buf_x, axis=1, out=buf_x)
      bridged = (buf_x[:, 1 + 2 * rad_x :] - buf_x[:, :tw]) > 0
      or0 = tr0 - br0
      oc0 = tc0 - bc0
      depth_tgt = depth_patch[or0 : or0 + th, oc0 : oc0 + tw]
      carved_tgt = ~unc_patch[or0 : or0 + th, oc0 : oc0 + tw]
      chatter_tgt = (
          carved_tgt & (~bridged) & (depth_tgt < spec.soft_sag_depth_m)
      )
      cleared_tgt = carved_tgt & (~chatter_tgt)
      t_crop = self._target_mask_crop
      tp = int((t_crop & cleared_tgt).sum())
      n_tgt_carved = int((t_crop & carved_tgt).sum())
      chatter_frac = (
          float((t_crop & chatter_tgt).sum()) / n_tgt_carved
          if n_tgt_carved > 0
          else 0.0
      )
      mean_target_depth_m = float(np.maximum(0.0, depth_tgt[t_crop]).mean())
    else:
      tp = 0
      chatter_frac = 0.0
      mean_target_depth_m = 0.0

    if self._full_fp_scan:
      cr0, cr1, cc0, cc1 = 0, self.block.nrow, 0, self.block.ncol
    else:
      cr0, cr1, cc0, cc1 = self.block.carved_bounds
    if cr0 < cr1 and cc0 < cc1:
      carved_fp = (
          self.block.initial_height_m[cr0:cr1, cc0:cc1].astype(np.float64)
          - self.block.height_m[cr0:cr1, cc0:cc1].astype(np.float64)
      ) > spec.proud_tol_m
      fp = int((tgt.forbidden_mask[cr0:cr1, cc0:cc1] & carved_fp).sum())
    else:
      fp = 0

    recall = float(tp) / tgt.target_count
    outside_ratio = float(fp) / tgt.target_count
    denom_p = tp + fp
    precision = float(tp) / denom_p if denom_p > 0 else 1.0
    denom_f1 = precision + recall
    f1 = (2.0 * precision * recall / denom_f1) if denom_f1 > 0.0 else 0.0
    self._recall = recall
    self._precision = precision
    self._f1 = f1
    self._outside_ratio = outside_ratio
    self._chatter_frac = chatter_frac
    self._mean_target_depth_m = mean_target_depth_m
    min_h = float(self.block.min_height_m)
    if sub.has_backing:
      self._backing_pen_m = max(0.0, float(sub.backing_height_m) - min_h)
      self._pierced_area_m2 = 0.0
      self._cut_through = self._backing_pen_m > spec.max_backing_penetration_m
    else:
      self._backing_pen_m = max(0.0, _UNBACKED_CUT_THROUGH_HEIGHT_M - min_h)
      if min_h <= _UNBACKED_CUT_THROUGH_HEIGHT_M:
        pierced_cells = int(
            (self.block.height_m <= _UNBACKED_CUT_THROUGH_HEIGHT_M).sum()
        )
        self._pierced_area_m2 = (
            pierced_cells * self.block.dx_m * self.block.dy_m
        )
      else:
        self._pierced_area_m2 = 0.0
      self._cut_through = self._pierced_area_m2 > spec.max_pierced_area_m2
    self._removed_vol_mm3 = self.block.carved_volume_m3() * 1.0e9

  def _effective_tip_state(
      self, data: mujoco.MjData
  ) -> tuple[np.ndarray, float, bool]:
    """Returns `(tip_pos_world, tip_clearance_m, in_fixture_or_below_table)`."""
    tip_pos = data.site_xpos[self.tip_site_id]
    if self._has_tcp_offset:
      tip_rot = data.site_xmat[self.tip_site_id].reshape(3, 3)
      tip_pos = tip_pos + tip_rot @ self._tcp_offset_tool_m
    block_pos = data.xpos[self.block_body_id]
    block_rot = data.xmat[self.block_body_id].reshape(3, 3)
    tip_b = block_rot.T @ (tip_pos - block_pos)
    tx = float(tip_b[0])
    ty = float(tip_b[1])
    tz = float(tip_b[2])
    tip_clearance_m = tz - float(self._cfg.substrate.thickness_m)
    platen_hx = self.block.half_x_m + _PLATEN_MARGIN_M
    platen_hy = self.block.half_y_m + _PLATEN_MARGIN_M
    platen_h = self._cfg.platen_height_m
    tip_inside_platen = (
        abs(tx) <= platen_hx
        and abs(ty) <= platen_hy
        and -platen_h <= tz < -0.002
    )
    tip_inside_pedestal = (
        tx * tx + ty * ty <= _PEDESTAL_RADIUS_M * _PEDESTAL_RADIUS_M
        and -(platen_h + self._cfg.ft_sensor_height_m) <= tz < -platen_h
    )
    tip_below_table = float(tip_pos[2]) < (self._cfg.table_top_z_m - 0.01)
    return (
        tip_pos,
        tip_clearance_m,
        tip_inside_platen or tip_inside_pedestal or tip_below_table,
    )

  def _publish_step_outputs(
      self,
      data: mujoco.MjData,
      *,
      frc_avg: np.ndarray,
      trq_avg: np.ndarray,
  ) -> None:
    spec = self._target_spec
    cop = scene_mod.estimate_cop_block_xy(self._cfg, frc_avg, trq_avg)
    tip_pos, tip_clearance_m, tip_violation = self._effective_tip_state(data)

    if (
        self._substep_max_force_n > spec.max_safe_force_n
        or self._cut_through
        or self._outside_ratio > spec.max_failure_outside_ratio
        or self._substep_tip_violation
        or tip_violation
    ):
      self._latched_failure = True

    pattern_done = (
        self._recall >= spec.min_recall
        and self._outside_ratio <= spec.max_outside_ratio
        and self._chatter_frac <= spec.max_chatter_fraction
        and not self._latched_failure
    )
    if pattern_done:
      retract_frac = float(
          np.clip(
              tip_clearance_m / max(spec.retract_clearance_m, 1e-6), 0.0, 1.0
          )
      )
    else:
      retract_frac = 0.0
    success = pattern_done and (tip_clearance_m >= spec.retract_clearance_m)
    progress = float(np.clip(0.90 * self._f1 + 0.10 * retract_frac, 0.0, 1.0))

    delta_f1 = self._f1 - self._prev_f1
    delta_retract = retract_frac - self._prev_retract_frac
    delta_outside = self._outside_ratio - self._prev_outside_ratio
    just_succeeded = success and not self._prev_success
    just_failed = self._latched_failure and not self._prev_failure

    self._prev_f1 = self._f1
    self._prev_retract_frac = retract_frac
    self._prev_outside_ratio = self._outside_ratio
    self._prev_success = self._prev_success or success
    self._prev_failure = self._latched_failure

    p = self._name
    out = self._out
    out[f'{p}/ft_force_n'][0] = torch.as_tensor(frc_avg, dtype=torch.float32)
    out[f'{p}/ft_torque_nm'][0] = torch.as_tensor(trq_avg, dtype=torch.float32)
    out[f'{p}/ft_wrench'][0, :3] = out[f'{p}/ft_force_n'][0]
    out[f'{p}/ft_wrench'][0, 3:] = out[f'{p}/ft_torque_nm'][0]
    if cop is not None:
      out[f'{p}/cop_xy_m'][0, 0] = cop[0]
      out[f'{p}/cop_xy_m'][0, 1] = cop[1]
      out[f'{p}/cop_valid'][0] = True
    else:
      out[f'{p}/cop_xy_m'][0].zero_()
      out[f'{p}/cop_valid'][0] = False
    out[f'{p}/recall'][0] = self._recall
    out[f'{p}/precision'][0] = self._precision
    out[f'{p}/f1'][0] = self._f1
    out[f'{p}/outside_carved_ratio'][0] = self._outside_ratio
    out[f'{p}/chatter_fraction'][0] = self._chatter_frac
    out[f'{p}/mean_target_depth_m'][0] = self._mean_target_depth_m
    out[f'{p}/removed_volume_mm3'][0] = self._removed_vol_mm3
    out[f'{p}/backing_penetration_m'][0] = self._backing_pen_m
    pierced_mm2 = self._pierced_area_m2 * 1.0e6
    out[f'{p}/pierced_area_mm2'][0] = pierced_mm2
    out[f'{p}/hitting_backing'][0] = self._substep_hitting_backing
    out[f'{p}/max_force_n'][0] = self._substep_max_force_n
    out[f'{p}/tip_clearance_m'][0] = tip_clearance_m
    out[f'{p}/is_cutting'][0] = self._substep_any_cutting
    n_active = int(self._shaving_active.sum())
    out[f'{p}/active_shavings'][0] = float(n_active)
    out[f'{p}/pattern_done'][0] = pattern_done
    out[f'{p}/progress'][0] = progress
    out[f'{p}/delta_f1'][0] = delta_f1
    out[f'{p}/delta_retract'][0] = delta_retract
    out[f'{p}/delta_outside_ratio'][0] = delta_outside
    out[f'{p}/success'][0] = success
    out[f'{p}/failure'][0] = self._latched_failure
    out[f'{p}/just_succeeded'][0] = just_succeeded
    out[f'{p}/just_failed'][0] = just_failed

    self._last_overlay = OverlayState(
        ft_force_n=(float(frc_avg[0]), float(frc_avg[1]), float(frc_avg[2])),
        ft_torque_nm=(float(trq_avg[0]), float(trq_avg[1]), float(trq_avg[2])),
        cop_valid=cop is not None,
        cop_xy_m=(0.0, 0.0) if cop is None else (float(cop[0]), float(cop[1])),
        tip_pos_world=(float(tip_pos[0]), float(tip_pos[1]), float(tip_pos[2])),
        is_cutting=self._substep_any_cutting,
        depth_mm=self._substep_last_depth_m * 1000.0,
        clog=self._substep_last_clog,
        progress=progress,
        recall=self._recall,
        precision=self._precision,
        f1=self._f1,
        chatter_fraction=self._chatter_frac,
        outside_carved_ratio=self._outside_ratio,
        removed_volume_mm3=self._removed_vol_mm3,
        pierced_area_mm2=pierced_mm2,
        active_shavings=n_active,
        success=success,
        failure=self._latched_failure,
        exit_event=self._substep_last_exit_event,
        model_version=self._model_version,
        reset_version=self._reset_version,
        stroke_end_version=self._stroke_end_version,
        target_name=spec.name,
        target_contours_xy_m=spec.contours_xy_m,
        block_center_xy_m=self._cfg.block_center_xy_m,
        block_top_z_m=self._cfg.block_top_z_m,
        ft_site_z_m=self._cfg.ft_site_z_m,
    )

  def get_measurements(
      self, simulator: reaf_sim.Simulator
  ) -> Mapping[str, torch.Tensor]:
    del simulator
    return self._out

  def sync_cpu_visuals(self) -> int:
    """Flushes `<skin>` vertices and dirty tile data to `mj_model`."""
    if self._mj_model is None:
      return 0
    updated = scene_mod.sync_visuals_cpu(
        self._mj_model,
        self.block,
        self.ribbons,
        self._cfg,
        self.tiles,
        self.active_skin_id,
        self.debris_skin_id,
        guide_mask=self._guide_mask,
    )
    for idx in updated:
      self._tile_gen[idx] += 1
    return len(updated)

  def sync_renderer(
      self,
      renderer: mujoco.Renderer,
      uploaded_tile_gen: np.ndarray,
      uploaded_ribbon_gen: int,
  ) -> tuple[int, int]:
    """Uploads only tiles/textures newer than `uploaded_tile_gen` to `renderer`.

    Args:
      renderer: Classic `mujoco.Renderer` whose GL context receives uploads.
      uploaded_tile_gen: Mutable int64 array of shape `(num_tiles,)` tracking
        the last generation uploaded to `renderer`; updated in place.
      uploaded_ribbon_gen: Last ribbon texture generation uploaded to
        `renderer`.

    Returns:
      Tuple `(num_tiles_uploaded, new_uploaded_ribbon_gen)`.
    """
    if self._mj_model is None:
      return 0, uploaded_ribbon_gen
    self.sync_cpu_visuals()
    stale = np.flatnonzero(self._tile_gen != uploaded_tile_gen).tolist()
    need_ribbon = (
        self.ribbon_tex_id >= 0 and uploaded_ribbon_gen != self._ribbon_tex_gen
    )
    if stale or need_ribbon:
      uploaded = scene_mod.upload_tiles_to_renderer(
          self._mj_model,
          renderer,
          self.tiles,
          stale,
          ribbon_tex_id=self.ribbon_tex_id if need_ribbon else None,
      )
      if not uploaded:
        return 0, uploaded_ribbon_gen
      for idx in stale:
        uploaded_tile_gen[idx] = self._tile_gen[idx]
      if need_ribbon:
        uploaded_ribbon_gen = self._ribbon_tex_gen
    return len(stale), uploaded_ribbon_gen

  def copy_dynamic_fields_to(self, dst_model: mujoco.MjModel) -> None:
    """Flushes dirty visuals and copies dynamic arrays to `dst_model`."""
    if self._mj_model is None:
      return
    self.sync_cpu_visuals()
    scene_mod.copy_dynamic_model_fields(
        self._mj_model,
        dst_model,
        tiles=self.tiles,
        ribbon_tex_id=self.ribbon_tex_id,
        active_skin_id=self.active_skin_id,
        debris_skin_id=self.debris_skin_id,
        shaving_slots=self.shaving_slots,
    )


class CarvingCameraDevice(reaf_sim.Device):
  """CPU RGB camera `Device` uploading dirty carving tiles before rendering."""

  def __init__(
      self,
      *,
      visual_bridge: CarvingVisualBridge,
      camera_configs: Sequence[Mapping[str, str]],
      render_rate_hz: float | None,
      width: int = 128,
      height: int = 128,
      name: str = '',
      nworld: int = 1,
      xpu_device: str = 'cpu',
  ) -> None:
    """Initializes the camera device.

    Args:
      visual_bridge: Bridge linking compiled models to their `CarvingDevice`.
      camera_configs: Sequence of mappings with `'camera_name'` and
        `'output_name'` keys. Each entry emits `'{output_name}_rgb'`.
      render_rate_hz: Rendering rate in Hz, or `None` to render only the first
        frame after each reset (plus explicit `render_now` calls).
      width: Rendered image width in pixels.
      height: Rendered image height in pixels.
      name: Device instance name (defaults to `'cameras'` when empty).
      nworld: Number of worlds (must be 1).
      xpu_device: Target device (must be `'cpu'`).
    """
    super().__init__()
    if nworld != 1:
      raise ValueError(
          f'CarvingCameraDevice only supports nworld=1; got nworld={nworld}.'
      )
    if xpu_device != 'cpu':
      raise ValueError(
          "CarvingCameraDevice only supports xpu_device='cpu'; got"
          f' {xpu_device!r}.'
      )
    if width <= 0 or height <= 0:
      raise ValueError(
          f'width and height must be positive; got ({width}, {height}).'
      )
    if render_rate_hz is not None and (
        not math.isfinite(render_rate_hz) or render_rate_hz <= 0.0
    ):
      raise ValueError(
          'render_rate_hz must be finite and positive or None; got'
          f' {render_rate_hz!r}.'
      )
    cameras: list[tuple[str, str]] = []
    seen: set[str] = set()
    for cfg in camera_configs:
      out_name = cfg['output_name']
      if out_name in seen:
        raise ValueError(f'Duplicate camera output name {out_name!r}.')
      seen.add(out_name)
      cameras.append((cfg['camera_name'], out_name))

    self._name = name or 'cameras'
    self._visual_bridge = visual_bridge
    self._cameras: tuple[tuple[str, str], ...] = tuple(cameras)
    self._render_rate_hz = render_rate_hz
    self._width = width
    self._height = height
    self._update_interval_in_substeps = 1
    self._specs: dict[str, specs.Array] = {
        f'{out_name}_rgb': specs.Array(shape=(height, width, 3), dtype=np.uint8)
        for _, out_name in self._cameras
    }
    self._last_measurements: dict[str, torch.Tensor] = {}
    self._last_rendered_substep = -1
    self._mj_model: mujoco.MjModel | None = None
    self._renderer: mujoco.Renderer | None = None
    self._camera_ids: list[int] = []
    self._uploaded_tile_gen = np.zeros(0, dtype=np.int64)
    self._uploaded_ribbon_gen = -1

  @property
  def name(self) -> str:
    return self._name

  def substep_measurements_spec(self) -> Mapping[str, specs.Array]:
    return self._specs

  def initialize(self, simulator: reaf_sim.Simulator) -> None:
    """Validates CPU single-world mode and creates the `mujoco.Renderer`."""
    if simulator.impl != reaf_sim.Impl.CPP:
      raise ValueError(
          'CarvingCameraDevice only supports impl="cpp"; got'
          f' impl={simulator.impl!r}.'
      )
    if simulator.nworld != 1:
      raise ValueError(
          'CarvingCameraDevice only supports nworld=1; got'
          f' nworld={simulator.nworld}.'
      )
    model = simulator.mj_model
    camera_ids = [
        int(model.camera(cam_name).id) for cam_name, _ in self._cameras
    ]
    if self._render_rate_hz is not None:
      sim_dt = simulator.clock.sim_dt
      desired_period = 1.0 / self._render_rate_hz
      self._update_interval_in_substeps = max(1, round(desired_period / sim_dt))
      actual_period = self._update_interval_in_substeps * sim_dt
      if not math.isclose(
          actual_period, desired_period, rel_tol=1e-6, abs_tol=1e-9
      ):
        _logger.warning(
            'Desired render_rate_hz=%g (period %.6fs) is not an integer'
            ' multiple of sim_dt=%.6fs; discretizing to %d substeps (actual'
            ' render rate %.2f Hz).',
            self._render_rate_hz,
            desired_period,
            sim_dt,
            self._update_interval_in_substeps,
            1.0 / actual_period,
        )
    self.close()
    self._renderer = mujoco.Renderer(
        model, height=self._height, width=self._width
    )
    self._mj_model = model
    self._camera_ids = camera_ids
    self._last_measurements = {}
    self._last_rendered_substep = -1

  def close(self) -> None:
    """Releases the owned `mujoco.Renderer` if initialized."""
    renderer = self._renderer
    self._renderer = None
    self._mj_model = None
    self._camera_ids = []
    self._uploaded_tile_gen = np.zeros(0, dtype=np.int64)
    self._uploaded_ribbon_gen = -1
    if renderer is not None:
      renderer.close()

  def reset(
      self,
      simulator: reaf_sim.Simulator,
      env_mask: torch.Tensor | None = None,
  ) -> None:
    del simulator
    if env_mask is None or bool(env_mask[0]):
      self._last_measurements = {}
      self._last_rendered_substep = -1

  def on_begin_stepping(
      self,
      simulator: reaf_sim.Simulator,
      env_mask: torch.Tensor | None = None,
  ) -> None:
    """Renders the first frame after a reset for masked-in worlds."""
    if env_mask is not None and not bool(env_mask[0]):
      return
    self._render_with_interval(simulator)

  def on_substep(self, simulator: reaf_sim.Simulator) -> None:
    """Renders on scheduled `render_rate_hz` substep ticks."""
    self._render_with_interval(simulator)

  def get_measurements(
      self, simulator: reaf_sim.Simulator
  ) -> Mapping[str, torch.Tensor]:
    """Returns the latest cached RGB frames without rendering."""
    del simulator
    if self._specs and not self._last_measurements:
      raise RuntimeError(
          f'{self.name}: nothing was rendered since the last reset. Call'
          ' `DeviceLayer.begin_stepping()` after resetting.'
      )
    return self._last_measurements

  def render_now(
      self,
      simulator: reaf_sim.Simulator,
      output_names: Sequence[str] | None = None,
  ) -> dict[str, torch.Tensor]:
    """Renders RGB frames immediately without updating cached measurements.

    Args:
      simulator: Initialized CPU single-world simulator.
      output_names: Optional non-empty subset of configured `output_name`s to
        render. `None` renders all configured cameras.

    Returns:
      Mapping from `'{output_name}_rgb'` to a `(1, H, W, 3)` uint8 tensor.
    """
    self._require_renderer(simulator)
    target_names: set[str] | None = None
    if output_names is not None:
      if isinstance(output_names, str) or not output_names:
        raise ValueError(
            'output_names must be a non-empty sequence of camera output names.'
        )
      known = {out_name for _, out_name in self._cameras}
      unknown = set(output_names) - known
      if unknown:
        raise ValueError(
            f'Unknown camera output names {sorted(unknown)}; expected a subset'
            f' of {sorted(known)}.'
        )
      target_names = set(output_names)
    return self._render(simulator, output_names=target_names)

  def _require_renderer(self, simulator: reaf_sim.Simulator) -> mujoco.Renderer:
    if self._renderer is None or self._mj_model is not simulator.mj_model:
      raise RuntimeError(
          f'{self.name}: CarvingCameraDevice is not initialized for this'
          ' simulator.'
      )
    if simulator.nworld != 1:
      raise ValueError(
          'CarvingCameraDevice only supports nworld=1; got'
          f' nworld={simulator.nworld}.'
      )
    return self._renderer

  def _render_with_interval(self, simulator: reaf_sim.Simulator) -> None:
    self._require_renderer(simulator)
    if not self._cameras:
      return
    global_substep = simulator.clock.global_substep
    if not self._last_measurements or (
        self._render_rate_hz is not None
        and self._last_rendered_substep != global_substep
        and (global_substep % self._update_interval_in_substeps) == 0
    ):
      self._last_measurements = self._render(simulator)
      self._last_rendered_substep = global_substep

  def _render(
      self,
      simulator: reaf_sim.Simulator,
      output_names: set[str] | None = None,
  ) -> dict[str, torch.Tensor]:
    renderer = self._require_renderer(simulator)
    carving = self._visual_bridge.get(simulator.mj_model)
    if carving is not None:
      if len(self._uploaded_tile_gen) != carving.num_tiles:
        self._uploaded_tile_gen = np.full(carving.num_tiles, -1, dtype=np.int64)
      _, self._uploaded_ribbon_gen = carving.sync_renderer(
          renderer, self._uploaded_tile_gen, self._uploaded_ribbon_gen
      )
    mj_data = simulator.mj_data
    measurements: dict[str, torch.Tensor] = {}
    for (_, out_name), cam_id in zip(
        self._cameras, self._camera_ids, strict=True
    ):
      if output_names is not None and out_name not in output_names:
        continue
      renderer.update_scene(mj_data, camera=cam_id)
      measurements[f'{out_name}_rgb'] = torch.from_numpy(
          renderer.render().copy()
      ).unsqueeze(0)
    return measurements
