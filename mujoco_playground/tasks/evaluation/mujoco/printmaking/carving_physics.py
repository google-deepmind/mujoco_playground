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

"""Decoupled Tier-1 carving physics, heightfield grid, and curl ribbons.

Separates force-dominant tip/flute/root cutting mechanics (Atkins orthogonal
shear + fracture toughness + ploughing + plastic curl + per-sample bevel normals
+ signed self-feed thrust + Stribeck friction + one-sided flank pry + sparse
outer-cheek support + backing snag) from the attached active curl ribbon. On
detachment or Poisson mid-cut breakage, `RibbonCurlState` emits `SpawnedShaving`
descriptors carrying exact removed-volume mass so `scene.py` activates pooled
6-DOF MuJoCo `freejoint` bodies that collide live with the carved heightfield.
"""

from __future__ import annotations

import dataclasses
import math

from mujoco_playground.tasks.evaluation.mujoco.printmaking import config
import numpy as np

_SHEAR_ANGLES_RAD = np.linspace(math.radians(4.0), math.radians(82.0), 79)
_SIN_SHEAR_ANGLES = np.sin(_SHEAR_ANGLES_RAD)
_COS_SHEAR_ANGLES = np.cos(_SHEAR_ANGLES_RAD)
_MIN_RAKE_RAD = math.radians(-10.0)
_MAX_RAKE_RAD = math.radians(70.0)
_INV_15_DEG = 1.0 / math.radians(15.0)
_UNDERCUT_ROLL_RAD = math.radians(35.0)
_MAX_SWEEP_SUBSTEPS = 16
_RIBBON_RING_VERTS = 6  # 3 top + 3 bottom vertices forming a two-sided U strip.
_ZERO3 = np.zeros(3, dtype=np.float64)
_ZERO3.setflags(write=False)
_EMPTY_PTS = np.zeros((0, 3), dtype=np.float64)
_EMPTY_PTS.setflags(write=False)


def _aabb_min_z(
    rot: np.ndarray, aabb: tuple[float, float, float, float, float, float]
) -> float:
  """Returns the exact minimum of `(rot @ p)[2]` over an axis-aligned box."""
  x0, x1, y0, y1, z0, z1 = aabb
  r0 = float(rot[2, 0])
  r1 = float(rot[2, 1])
  r2 = float(rot[2, 2])
  return (
      (r0 * x0 if r0 >= 0.0 else r0 * x1)
      + (r1 * y0 if r1 >= 0.0 else r1 * y1)
      + (r2 * z0 if r2 >= 0.0 else r2 * z1)
  )


@dataclasses.dataclass(frozen=True)
class ForceBreakdown:
  """Additive world-frame cutting forces BY tool ON block summing to total.

  Attributes:
    f_cut: Atkins shear + fracture + plough + plastic curl force (N).
    f_thrust: Merchant thrust force along per-sample outward normals (N).
    f_bevel_n: Outer-bevel elastic/damped normal support force (N).
    f_bevel_fric: Outer-bevel Stribeck-Coulomb sliding friction (N).
    f_flank: One-sided buried lateral flank pry force (N).
    f_cheek: Sparse outer-blade cheek/heel contact and friction force (N).
    f_backing: Woven backing normal stop and snag drag force (N).
    f_hinge: Soft-cut hinged-tail tensile pull on exit (N).
    atkins_parts_n: Scalar `(shear, fracture, plough, curl)` split of `f_cut`.
  """

  f_cut: np.ndarray
  f_thrust: np.ndarray
  f_bevel_n: np.ndarray
  f_bevel_fric: np.ndarray
  f_flank: np.ndarray
  f_cheek: np.ndarray
  f_backing: np.ndarray
  f_hinge: np.ndarray
  atkins_parts_n: tuple[float, float, float, float]


@dataclasses.dataclass(frozen=True)
class SpawnedShaving:
  """Detached or mid-cut-broken curl segment handed off to a freejoint slot.

  Attributes:
    slot: Target ring-buffer slot index in `[0, max_debris_curls)`.
    centers_b: `(M, 3)` float64 centerline points in the block-local frame (m).
    widths_m: `(M,)` float64 ribbon widths at each centerline node (m).
    normals_b: `(M, 3)` float64 unit surface normals in the block-local frame.
    left_b: `(3,)` float64 unit lateral ribbon-width axis in block frame.
    volume_m3: Exact removed substrate volume carried by this fragment (m^3).
    mass_kg: Fragment mass after applying the solver-conditioning floor (kg).
    is_midcut_break: True when snapped mid-cut rather than on stroke exit.
  """

  slot: int
  centers_b: np.ndarray
  widths_m: np.ndarray
  normals_b: np.ndarray
  left_b: np.ndarray
  volume_m3: float
  mass_kg: float
  is_midcut_break: bool


@dataclasses.dataclass(frozen=True)
class StepWrench:
  """Aggregate cutting wrench and diagnostics for one physics substep.

  Attributes:
    force_on_block_world: Force exerted BY the tool ON the block (world, N).
    torque_on_block_world: Pure couple BY the tool ON the block about
      contact_point_world (world, N*m).
    contact_point_world: Effective point of application (world, m).
    cut_area_m2: Projected engaged cross-sectional area `int (H - z) dy` (m^2).
    cut_width_m: Projected engaged horizontal width across the cut (m).
    mean_depth_m: Mean vertical depth of the projected engaged cross-section.
    advance_m: Forward arc advance along the cut axis in m.
    clog_state: Current dimensionless flute-clogging accumulator in [0, 1.5].
    hitting_backing: Whether any edge sample reached the backing layer.
    is_cutting: Whether the blade actively removed material this step.
    exit_event: Detachment event emitted on this step ('', 'scoop', 'snap',
      'hinged', or 'tear').
    breakdown: Optional exact per-term `ForceBreakdown` when requested.
  """

  force_on_block_world: np.ndarray
  torque_on_block_world: np.ndarray
  contact_point_world: np.ndarray
  cut_area_m2: float
  cut_width_m: float
  mean_depth_m: float
  advance_m: float
  clog_state: float
  hitting_backing: bool
  is_cutting: bool
  exit_event: str
  breakdown: ForceBreakdown | None = None


@dataclasses.dataclass(frozen=True)
class VirtualPrintResult:
  """Result of a simplified rolling-brayer virtual print evaluation.

  Attributes:
    inked_mask: Boolean (nrow, ncol) array where True means ink transfers.
    uncarved_mask: Boolean (nrow, ncol) array of nominal proud surface cells.
    chatter_mask: Boolean (nrow, ncol) array of carved cells that still ink.
    chatter_fraction: Fraction of carved cells that still pick up ink.
  """

  inked_mask: np.ndarray
  uncarved_mask: np.ndarray
  chatter_mask: np.ndarray
  chatter_fraction: float


def _smooth_random_field(
    nrow: int,
    ncol: int,
    std: float,
    rng: np.random.Generator,
    coarse_shape: tuple[int, int] = (10, 15),
) -> np.ndarray:
  """Generates a zero-mean bilinearly upsampled smooth 2D Gaussian field."""
  if std <= 0.0:
    return np.zeros((nrow, ncol), dtype=np.float32)
  cr, cc = coarse_shape
  coarse = rng.normal(0.0, 1.0, size=(cr, cc))
  ry = np.linspace(0.0, cr - 1.000001, nrow)
  rx = np.linspace(0.0, cc - 1.000001, ncol)
  r0 = ry.astype(np.int32)[:, None]
  c0 = rx.astype(np.int32)[None, :]
  ty = (ry - ry.astype(np.int32))[:, None]
  tx = (rx - rx.astype(np.int32))[None, :]
  field = (
      (1.0 - tx) * (1.0 - ty) * coarse[r0, c0]
      + tx * (1.0 - ty) * coarse[r0, c0 + 1]
      + (1.0 - tx) * ty * coarse[r0 + 1, c0]
      + tx * ty * coarse[r0 + 1, c0 + 1]
  )
  field -= float(field.mean())
  cur_std = float(field.std())
  if cur_std > 1e-9:
    field *= std / cur_std
  return field.astype(np.float32)


class BlockState:
  """Mutable 2.5D heightfield plus undercut/kerf sidecars and tile dirty mask.

  Block-local coordinates span x in [-size_x/2, +size_x/2], y in
  [-size_y/2, +size_y/2], with row 0 at y = -size_y/2 and col 0 at x = -size_x/2
  matching MuJoCo's `hfield_data` layout.

  Attributes:
    substrate: Immutable substrate specification.
    nrow: Vertex count along Y.
    ncol: Vertex count along X.
    dx_m: Exact vertex spacing along X in meters.
    dy_m: Exact vertex spacing along Y in meters.
    half_x_m: Half-extent of the block along X in meters.
    half_y_m: Half-extent of the block along Y in meters.
    tile_cells: Quad count per side of each visual tile.
    ntile_y: Number of visual tiles along Y.
    ntile_x: Number of visual tiles along X.
    initial_height_m: Float32 (nrow, ncol) uncarved starting height above z=0.
    height_m: Float32 (nrow, ncol) surface height above z=0.
    tau_scale_map: Float32 (nrow, ncol) spatial multiplier for tau_y(x, y).
    fracture_scale_map: Float32 (nrow, ncol) spatial multiplier for R(x, y).
    is_homogeneous: True when all spatial variation standard deviations are 0.
    undercut_m: Float32 (nrow, ncol) max recorded undercut intrusion proxy.
    kerf_m: Float32 (nrow, ncol) optional stop-cut slit depth.
    dirty_tiles: Boolean (ntile_y, ntile_x) mask of visually modified tiles.
    hfield_dirty_tiles: Boolean mask of tiles needing CPU `hfield_data` sync.
    last_removed_volume_m3: Exact volume removed by the most recent cut (m^3).
  """

  def __init__(
      self, substrate: config.SubstrateSpec, tile_cells: int = 64
  ) -> None:
    """Initializes a flat, uncarved carving block grid."""
    if tile_cells < 2:
      raise ValueError(f'tile_cells must be >= 2, got {tile_cells}.')
    self.substrate = substrate
    self.ncol = max(
        2, int(round(substrate.size_x_m / substrate.grid_spacing_m)) + 1
    )
    self.nrow = max(
        2, int(round(substrate.size_y_m / substrate.grid_spacing_m)) + 1
    )
    self.dx_m = substrate.size_x_m / (self.ncol - 1)
    self.dy_m = substrate.size_y_m / (self.nrow - 1)
    self._inv_dx = 1.0 / self.dx_m
    self._inv_dy = 1.0 / self.dy_m
    self._max_fx = self.ncol - 1.000001
    self._max_fy = self.nrow - 1.000001
    self.half_x_m = 0.5 * substrate.size_x_m
    self.half_y_m = 0.5 * substrate.size_y_m
    self._grid_x = (
        -self.half_x_m + np.arange(self.ncol, dtype=np.float64) * self.dx_m
    )
    self._grid_y = (
        -self.half_y_m + np.arange(self.nrow, dtype=np.float64) * self.dy_m
    )
    self.tile_cells = tile_cells
    self.ntile_x = max(1, math.ceil((self.ncol - 1) / tile_cells))
    self.ntile_y = max(1, math.ceil((self.nrow - 1) / tile_cells))
    self.initial_height_m = np.full(
        (self.nrow, self.ncol), substrate.thickness_m, dtype=np.float32
    )
    self.height_m = self.initial_height_m.copy()
    self.tau_scale_map = np.ones((self.nrow, self.ncol), dtype=np.float32)
    self.fracture_scale_map = np.ones((self.nrow, self.ncol), dtype=np.float32)
    self.is_homogeneous = True
    self.undercut_m = np.zeros((self.nrow, self.ncol), dtype=np.float32)
    self.kerf_m = np.zeros((self.nrow, self.ncol), dtype=np.float32)
    self.dirty_tiles = np.ones((self.ntile_y, self.ntile_x), dtype=bool)
    self.hfield_dirty_tiles = np.ones((self.ntile_y, self.ntile_x), dtype=bool)
    self.last_removed_volume_m3 = 0.0
    self._carved_bounds: tuple[int, int, int, int] | None = (0, 0, 0, 0)
    self._cached_min_height_m: float | None = float(substrate.thickness_m)
    self._cached_removed_volume_m3: float | None = 0.0
    self.reset()

  def reset(self) -> None:
    """Restores the uncarved block (with optional spatial maps) and dirty bits."""
    sub = self.substrate
    has_hetero = (
        sub.tau_heterogeneity_std > 0.0
        or sub.fracture_heterogeneity_std > 0.0
        or sub.thickness_variation_m > 0.0
    )
    self.is_homogeneous = not has_hetero
    if has_hetero:
      rng = np.random.default_rng(sub.heterogeneity_seed)
      dh = _smooth_random_field(
          self.nrow, self.ncol, sub.thickness_variation_m, rng
      )
      lo_h = max(sub.backing_height_m + 0.0002, 0.5 * sub.thickness_m)
      self.initial_height_m = np.clip(
          np.float32(sub.thickness_m) + dh,
          np.float32(lo_h),
          np.float32(sub.thickness_m),
      ).astype(np.float32)
      dtau = _smooth_random_field(
          self.nrow, self.ncol, sub.tau_heterogeneity_std, rng
      )
      dfrac = _smooth_random_field(
          self.nrow, self.ncol, sub.fracture_heterogeneity_std, rng
      )
      self.tau_scale_map = np.clip(1.0 + dtau, 0.35, 2.2).astype(np.float32)
      self.fracture_scale_map = np.clip(1.0 + dfrac, 0.35, 2.2).astype(
          np.float32
      )
    else:
      self.initial_height_m.fill(np.float32(sub.thickness_m))
      self.tau_scale_map.fill(np.float32(1.0))
      self.fracture_scale_map.fill(np.float32(1.0))
    self.height_m[:, :] = self.initial_height_m
    self.undercut_m.fill(np.float32(0.0))
    self.kerf_m.fill(np.float32(0.0))
    self.dirty_tiles.fill(True)
    self.hfield_dirty_tiles.fill(True)
    self.last_removed_volume_m3 = 0.0
    self._carved_bounds = (0, 0, 0, 0)
    self._cached_min_height_m = float(self.initial_height_m.min())
    self._cached_removed_volume_m3 = 0.0

  def tile_bounds(self, tile_r: int, tile_c: int) -> tuple[int, int, int, int]:
    """Returns inclusive-exclusive (r0, r1, c0, c1) vertex slices for a tile."""
    r0 = tile_r * self.tile_cells
    c0 = tile_c * self.tile_cells
    r1 = min(self.nrow, r0 + self.tile_cells + 1)
    c1 = min(self.ncol, c0 + self.tile_cells + 1)
    return r0, r1, c0, c1

  def bilinear_sample_field(
      self, field: np.ndarray, x_m: np.ndarray, y_m: np.ndarray
  ) -> tuple[np.ndarray, np.ndarray]:
    """Bilinearly samples a `(nrow, ncol)` grid and returns `(vals, in_bounds)`."""
    x_arr = (
        x_m
        if isinstance(x_m, np.ndarray) and x_m.dtype == np.float64
        else np.asarray(x_m, dtype=np.float64)
    )
    y_arr = (
        y_m
        if isinstance(y_m, np.ndarray) and y_m.dtype == np.float64
        else np.asarray(y_m, dtype=np.float64)
    )
    hx = self.half_x_m
    hy = self.half_y_m
    in_bounds = (x_arr >= -hx) & (x_arr <= hx) & (y_arr >= -hy) & (y_arr <= hy)
    fx = (x_arr + hx) * self._inv_dx
    fy = (y_arr + hy) * self._inv_dy
    np.fmax(fx, 0.0, out=fx)
    np.fmin(fx, self._max_fx, out=fx)
    np.fmax(fy, 0.0, out=fy)
    np.fmin(fy, self._max_fy, out=fy)
    c0 = fx.astype(np.int32)
    r0 = fy.astype(np.int32)
    tx = fx - c0
    ty = fy - r0
    omy = 1.0 - ty
    if field.ndim == 2 and field.flags.c_contiguous:
      flat = field.ravel()
      ncol = self.ncol
      idx = r0 * ncol + c0
      h_c0 = flat[idx] * omy + flat[idx + ncol] * ty
      h_c1 = flat[idx + 1] * omy + flat[idx + (ncol + 1)] * ty
    else:
      h_c0 = field[r0, c0] * omy + field[r0 + 1, c0] * ty
      h_c1 = field[r0, c0 + 1] * omy + field[r0 + 1, c0 + 1] * ty
    h = h_c0 + tx * (h_c1 - h_c0)
    return h, in_bounds

  def bilinear_sample(
      self, x_m: np.ndarray, y_m: np.ndarray
  ) -> tuple[np.ndarray, np.ndarray]:
    """Bilinearly samples height_m and returns (height, in_bounds_mask)."""
    return self.bilinear_sample_field(self.height_m, x_m, y_m)

  def lower_bilinear_footprint(
      self,
      points_xyz_m: np.ndarray,
      radius_cells: float = 0.75,
      record_undercut: bool = False,
  ) -> float:
    """Lowers height_m monotonically and returns exact removed volume (m^3)."""
    self.last_removed_volume_m3 = 0.0
    if points_xyz_m.size == 0:
      return 0.0
    px = points_xyz_m[:, 0]
    py = points_xyz_m[:, 1]
    pz_raw = points_xyz_m[:, 2]
    pz = np.maximum(0.0, pz_raw)
    in_bounds = (
        (px >= -self.half_x_m - self.dx_m)
        & (px <= self.half_x_m + self.dx_m)
        & (py >= -self.half_y_m - self.dy_m)
        & (py <= self.half_y_m + self.dy_m)
        & np.isfinite(pz_raw)
    )
    if not in_bounds.all():
      if not in_bounds.any():
        return 0.0
      px = px[in_bounds]
      py = py[in_bounds]
      pz = pz[in_bounds]
    c_min = max(
        0,
        int(
            math.floor(
                (float(px.min()) + self.half_x_m) * self._inv_dx - radius_cells
            )
        ),
    )
    c_max = min(
        self.ncol - 1,
        int(
            math.ceil(
                (float(px.max()) + self.half_x_m) * self._inv_dx + radius_cells
            )
        ),
    )
    r_min = max(
        0,
        int(
            math.floor(
                (float(py.min()) + self.half_y_m) * self._inv_dy - radius_cells
            )
        ),
    )
    r_max = min(
        self.nrow - 1,
        int(
            math.ceil(
                (float(py.max()) + self.half_y_m) * self._inv_dy + radius_cells
            )
        ),
    )
    if c_min > c_max or r_min > r_max:
      return 0.0

    gx = self._grid_x[c_min : c_max + 1]
    gy = self._grid_y[r_min : r_max + 1]
    inv_rx = 1.0 / max(radius_cells * self.dx_m, 1e-9)
    inv_ry = 1.0 / max(radius_cells * self.dy_m, 1e-9)
    # Chunked vectorized (M, H, W) lowering is order-independent and avoids a
    # per-sample Python loop over the local grid patch.
    dx2 = (gx[None, :] - px[:, None]) * inv_rx  # (M, W)
    dx2 *= dx2
    dy2 = (gy[None, :] - py[:, None]) * inv_ry  # (M, H)
    dy2 *= dy2
    sub_h = self.height_m[r_min : r_max + 1, c_min : c_max + 1]
    prev_h = sub_h.copy()
    orig_h = prev_h.astype(np.float64)
    chunk = 64
    if len(px) <= chunk:
      d2 = dy2[:, :, None] + dx2[:, None, :]
      # Soft radial feather (r^4 = min(d2, 1)^2) suppresses staircase jumps.
      np.minimum(d2, 1.0, out=d2)
      d2 *= d2
      pz_c = pz[:, None, None]
      target = pz_c + (orig_h[None, :, :] - pz_c) * d2
      new_h = np.minimum(orig_h, target.min(axis=0))
    else:
      new_h = orig_h.copy()
      for start in range(0, len(px), chunk):
        end = start + chunk
        d2 = dy2[start:end, :, None] + dx2[start:end, None, :]
        np.minimum(d2, 1.0, out=d2)
        d2 *= d2
        pz_c = pz[start:end, None, None]
        target = pz_c + (orig_h[None, :, :] - pz_c) * d2
        np.minimum(new_h, target.min(axis=0), out=new_h)
    sub_h[:, :] = new_h.astype(np.float32)
    diff = prev_h - sub_h
    if float(diff.max()) <= 0.0:
      return 0.0
    removed_vol = float(diff.astype(np.float64).sum() * self.dx_m * self.dy_m)
    if self._cached_removed_volume_m3 is not None:
      self._cached_removed_volume_m3 += removed_vol
    if self._cached_min_height_m is not None:
      patch_min = float(sub_h.min())
      if patch_min < self._cached_min_height_m:
        self._cached_min_height_m = patch_min
    dr0 = r_min
    dr1 = r_max + 1
    dc0 = c_min
    dc1 = c_max + 1
    if self._carved_bounds is not None:
      dropped = diff > np.float32(0.0)
      dr_any = np.flatnonzero(dropped.any(axis=1))
      dc_any = np.flatnonzero(dropped.any(axis=0))
      dr0 = int(dr_any[0]) + r_min
      dr1 = int(dr_any[-1]) + r_min + 1
      dc0 = int(dc_any[0]) + c_min
      dc1 = int(dc_any[-1]) + c_min + 1
      br0, br1, bc0, bc1 = self._carved_bounds
      if br0 == br1:
        self._carved_bounds = (dr0, dr1, dc0, dc1)
      else:
        self._carved_bounds = (
            min(br0, dr0),
            max(br1, dr1),
            min(bc0, dc0),
            max(bc1, dc1),
        )
    changed = diff > np.float32(1e-7)
    if not changed.any():
      return 0.0
    self.last_removed_volume_m3 = removed_vol
    if record_undercut:
      sub_u = self.undercut_m[r_min : r_max + 1, c_min : c_max + 1]
      np.maximum(sub_u, np.where(changed, diff, 0.0), out=sub_u)
    if self._carved_bounds is None:
      r_any = np.flatnonzero(changed.any(axis=1))
      c_any = np.flatnonzero(changed.any(axis=0))
      dr0 = int(r_any[0]) + r_min
      dr1 = int(r_any[-1]) + r_min + 1
      dc0 = int(c_any[0]) + c_min
      dc1 = int(c_any[-1]) + c_min + 1
    # Border vertices shared between neighboring tiles mark both tiles dirty.
    tr0 = max(0, (dr0 - 1) // self.tile_cells)
    tr1 = min(self.ntile_y - 1, (dr1 - 1) // self.tile_cells)
    tc0 = max(0, (dc0 - 1) // self.tile_cells)
    tc1 = min(self.ntile_x - 1, (dc1 - 1) // self.tile_cells)
    self.dirty_tiles[tr0 : tr1 + 1, tc0 : tc1 + 1] = True
    self.hfield_dirty_tiles[tr0 : tr1 + 1, tc0 : tc1 + 1] = True
    return removed_vol

  @property
  def carved_bounds(self) -> tuple[int, int, int, int]:
    """Inclusive-exclusive `(r0, r1, c0, c1)` bounding box of carved cells."""
    if self._carved_bounds is None:
      return (0, self.nrow, 0, self.ncol)
    return self._carved_bounds

  @property
  def min_height_m(self) -> float:
    """Returns minimum heightfield elevation in meters."""
    if self._cached_min_height_m is None:
      self._cached_min_height_m = float(self.height_m.min())
    return self._cached_min_height_m

  def carved_volume_m3(self) -> float:
    """Returns total removed material volume in cubic meters."""
    if self._cached_removed_volume_m3 is None:
      removed = np.maximum(
          0.0,
          self.initial_height_m.astype(np.float64)
          - self.height_m.astype(np.float64),
      )
      self._cached_removed_volume_m3 = float(
          removed.sum() * self.dx_m * self.dy_m
      )
    return self._cached_removed_volume_m3

  def mark_all_dirty(self) -> None:
    """Marks every visual and collision heightfield tile dirty."""
    self.dirty_tiles.fill(True)
    self.hfield_dirty_tiles.fill(True)
    # Callers that edit `height_m` directly invoke `mark_all_dirty()`, so
    # invalidate incrementally maintained summaries here.
    self._carved_bounds = None
    self._cached_min_height_m = None
    self._cached_removed_volume_m3 = None

  def mark_tile_clean(self, tile_r: int, tile_c: int) -> None:
    """Clears the visual dirty flag for one tile."""
    self.dirty_tiles[tile_r, tile_c] = False

  def mark_hfield_tile_clean(self, tile_r: int, tile_c: int) -> None:
    """Clears the CPU heightfield-sync dirty flag for one tile."""
    self.hfield_dirty_tiles[tile_r, tile_c] = False


def _compute_atkins_components(
    depth_m: np.ndarray,
    substrate: config.SubstrateSpec,
    rake_angle_rad: float,
    *,
    rake_friction_override: float | None = None,
    tau_scale: np.ndarray | float = 1.0,
    fracture_scale: np.ndarray | float = 1.0,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
  """Returns `(f_shear, f_fracture, f_plough, f_curl, f_thrust, engaged)`."""
  h = np.maximum(
      0.0,
      depth_m
      if isinstance(depth_m, np.ndarray) and depth_m.dtype == np.float64
      else np.asarray(depth_m, dtype=np.float64),
  )
  if h.size == 0:
    z = np.zeros_like(h)
    return z, z, z, z, z, np.zeros_like(h, dtype=bool)
  alpha = float(np.clip(rake_angle_rad, _MIN_RAKE_RAD, _MAX_RAKE_RAD))
  mu = (
      substrate.rake_friction
      if rake_friction_override is None
      else rake_friction_override
  )
  beta = math.atan(max(0.0, mu))
  sin_a = math.sin(alpha)
  cos_a = math.cos(alpha)
  cos_pa = _COS_SHEAR_ANGLES * cos_a + _SIN_SHEAR_ANGLES * sin_a
  denom_gamma = _SIN_SHEAR_ANGLES * cos_pa
  denom_q = math.cos(beta - alpha) * cos_pa
  q_val = 1.0 - (math.sin(beta) * _SIN_SHEAR_ANGLES) / np.maximum(denom_q, 1e-6)
  valid = (denom_gamma > 1e-4) & (denom_q > 1e-4) & (q_val > 0.08)
  sin_v = _SIN_SHEAR_ANGLES[valid]
  gamma_v = cos_a / denom_gamma[valid]
  inv_q_v = 1.0 / q_val[valid]
  gam_over_q = gamma_v * inv_q_v
  if isinstance(tau_scale, (int, float)):
    tau_eff: np.ndarray | float = substrate.tau_y_pa * float(tau_scale)
    tau_col: np.ndarray | float = tau_eff
  else:
    tau_arr = np.asarray(tau_scale, dtype=np.float64)
    tau_eff = substrate.tau_y_pa * tau_arr
    tau_col = tau_eff[:, None] if tau_eff.ndim == 1 else tau_eff
  if isinstance(fracture_scale, (int, float)):
    r_eff: np.ndarray | float = substrate.fracture_energy_j_m2 * float(
        fracture_scale
    )
    r_col: np.ndarray | float = r_eff
  else:
    r_arr = np.asarray(fracture_scale, dtype=np.float64)
    r_eff = substrate.fracture_energy_j_m2 * r_arr
    r_col = r_eff[:, None] if r_eff.ndim == 1 else r_eff
  fc_raw = (tau_col * h[:, None]) * gam_over_q[None, :] + r_col * inv_q_v[
      None, :
  ]
  best_idx = np.argmin(fc_raw, axis=1)
  inv_q_best = inv_q_v[best_idx]
  f_shear = (tau_eff * h) * gam_over_q[best_idx]
  f_frac = r_eff * inv_q_best
  fc = f_shear + f_frac
  # Plastic-limited bending work per unit width in the 0-2 mm curl zone.
  r_curl = max(substrate.curl_radius_m, 1e-4)
  h2 = h * h
  m_el = substrate.youngs_modulus_pa * (h2 * h) / (12.0 * r_curl)
  m_p = substrate.yield_stress_pa * h2 * 0.25
  f_curl = np.minimum(m_el, m_p) / r_curl
  engaged = h > 1e-9
  # Merchant thrust component F_t = F_c * tan(beta - alpha) (clamped).
  f_thrust = fc * np.clip(
      math.tan(beta - alpha) + 0.1 * sin_v[best_idx], -0.6, 1.2
  )
  if engaged.all():
    f_plough = np.full(h.shape, substrate.plough_force_per_m, dtype=np.float64)
    return f_shear, f_frac, f_plough, f_curl, f_thrust, engaged
  f_plough = np.where(engaged, substrate.plough_force_per_m, 0.0)
  f_shear = np.where(engaged, f_shear, 0.0)
  f_frac = np.where(engaged, f_frac, 0.0)
  f_curl = np.where(engaged, f_curl, 0.0)
  f_thrust = np.where(engaged, f_thrust, 0.0)
  return f_shear, f_frac, f_plough, f_curl, f_thrust, engaged


def compute_atkins_force_per_width(
    depth_m: np.ndarray,
    substrate: config.SubstrateSpec,
    rake_angle_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
  """Computes Atkins (2003) cutting force + plastic curl force per unit width.

  Uses F_c / b = (tau_y * gamma * h + R) / Q + f_plough + F_curl_per_b,
  minimized over the shear-plane angle phi in (0, pi/2).

  Args:
    depth_m: Non-negative uncut chip thicknesses h in meters.
    substrate: Substrate material specification.
    rake_angle_rad: Effective rake angle alpha in radians.

  Returns:
    Tuple `(f_cut_per_m, f_thrust_per_m)` in N/m for each depth sample.
  """
  f_sh, f_fr, f_pl, f_cu, f_th, _ = _compute_atkins_components(
      depth_m, substrate, rake_angle_rad
  )
  return f_sh + f_fr + f_pl + f_cu, f_th


def evaluate_virtual_brayer_print(
    block: BlockState,
    brayer_bridge_radius_m: float = 0.004,
    soft_sag_depth_m: float = 0.0010,
    proud_tol_m: float = 0.00015,
) -> VirtualPrintResult:
  """Approximates a relief print to detect chatter islands in carved voids.

  A pixel receives ink if it is near the nominal proud top surface, OR if it
  lies closer than `soft_sag_depth_m` below the proud top surface without a
  nearby proud ridge within `brayer_bridge_radius_m` bridging the roller.

  Args:
    block: Current block heightfield.
    brayer_bridge_radius_m: Half-width a medium roller can bridge cleanly.
    soft_sag_depth_m: Maximum depth an unbridged roller dips into wide voids.
    proud_tol_m: Depth tolerance defining the uncarved printing surface.

  Returns:
    VirtualPrintResult describing inked cells and carved-area chatter.
  """
  depth = block.initial_height_m.astype(np.float64) - block.height_m.astype(
      np.float64
  )
  uncarved = depth <= proud_tol_m
  rad_x = max(1, int(round(brayer_bridge_radius_m / block.dx_m)))
  rad_y = max(1, int(round(brayer_bridge_radius_m / block.dy_m)))
  # Fast separable box dilation of uncarved mask to approximate roller bridging.
  padded_y = np.pad(uncarved.astype(np.int32), ((rad_y, rad_y), (0, 0)))
  cs_y = np.cumsum(padded_y, axis=0)
  win_y = cs_y[2 * rad_y :] - np.vstack(
      [np.zeros((1, block.ncol), dtype=np.int32), cs_y[: -2 * rad_y - 1]]
  )
  padded_x = np.pad((win_y > 0).astype(np.int32), ((0, 0), (rad_x, rad_x)))
  cs_x = np.cumsum(padded_x, axis=1)
  win_x = cs_x[:, 2 * rad_x :] - np.hstack(
      [np.zeros((block.nrow, 1), dtype=np.int32), cs_x[:, : -2 * rad_x - 1]]
  )
  bridged = win_x > 0
  # Wide unbridged regions shallower than soft_sag_depth_m pick up ink chatter.
  sag_inked = (~uncarved) & (~bridged) & (depth < soft_sag_depth_m)
  inked = uncarved | sag_inked
  carved = ~uncarved
  chatter = carved & inked
  n_carved = int(carved.sum())
  chatter_frac = float(chatter.sum()) / n_carved if n_carved > 0 else 0.0
  return VirtualPrintResult(
      inked_mask=inked,
      uncarved_mask=uncarved,
      chatter_mask=chatter,
      chatter_fraction=chatter_frac,
  )


class CarvingMechanics:
  """Stateful analytical tip-block carving force and swept-removal engine."""

  def __init__(self, cfg: config.CarvingConfig) -> None:
    """Initializes arc-length edge quadrature and sparse outer-cheek grid."""
    self._cfg = cfg
    gouge = cfg.gouge
    ys, zs, ds, normals, tangents = config.sample_gouge_edge(gouge)
    self._edge_local = np.column_stack([np.zeros_like(ys), ys, zs])
    self._edge_ds = ds
    self._edge_normal_local = normals
    self._edge_tangent_local = tangents

    # Sparse outer-blade cheek/heel support points behind the bevel facet
    # (read-only: never lower H, providing fulcrum/guide-rail contact when
    # leaning or pivoting against an existing groove lip).
    cy, cz, cds, cnrm, _ = config.sample_gouge_edge(gouge, num_samples=7)
    x_rows = (
        -gouge.bevel_length_m,
        -0.30 * gouge.blade_length_m,
        -0.60 * gouge.blade_length_m,
    )
    cheek_pts: list[np.ndarray] = []
    cheek_nrms: list[np.ndarray] = []
    cheek_w: list[np.ndarray] = []
    row_scale = 0.25 / len(x_rows)
    for x_val in x_rows:
      cheek_pts.append(
          np.column_stack([
              np.full_like(cy, x_val),
              cy,
              cz - gouge.blade_thickness_m,
          ])
      )
      cheek_nrms.append(cnrm)
      cheek_w.append(cds * row_scale)
    self._cheek_local = np.vstack(cheek_pts)
    self._cheek_normal_local = np.vstack(cheek_nrms)
    self._cheek_ds_weight = np.concatenate(cheek_w)
    self._edge_aabb = (
        float(self._edge_local[:, 0].min()),
        float(self._edge_local[:, 0].max()),
        float(self._edge_local[:, 1].min()),
        float(self._edge_local[:, 1].max()),
        float(self._edge_local[:, 2].min()),
        float(self._edge_local[:, 2].max()),
    )
    self._cheek_aabb = (
        float(self._cheek_local[:, 0].min()),
        float(self._cheek_local[:, 0].max()),
        float(self._cheek_local[:, 1].min()),
        float(self._cheek_local[:, 1].max()),
        float(self._cheek_local[:, 2].min()),
        float(self._cheek_local[:, 2].max()),
    )
    self._all_aabb = (
        min(self._edge_aabb[0], self._cheek_aabb[0]),
        max(self._edge_aabb[1], self._cheek_aabb[1]),
        min(self._edge_aabb[2], self._cheek_aabb[2]),
        max(self._edge_aabb[3], self._cheek_aabb[3]),
        min(self._edge_aabb[4], self._cheek_aabb[4]),
        max(self._edge_aabb[5], self._cheek_aabb[5]),
    )

    self._prev_tip_pos_block: np.ndarray | None = None
    self._prev_tip_rot_block: np.ndarray | None = None
    self._staged_points: np.ndarray = _EMPTY_PTS
    self._staged_undercut = False
    self.clog_state = 0.0
    self.was_cutting = False
    self.attached_area_m2 = 0.0
    self.hinged_anchor_block: np.ndarray | None = None
    self.hinged_area_m2 = 0.0

  def reset(self) -> None:
    """Clears sweep history, clogging, and attachment state."""
    self._prev_tip_pos_block = None
    self._prev_tip_rot_block = None
    self._staged_points = _EMPTY_PTS
    self._staged_undercut = False
    self.clog_state = 0.0
    self.was_cutting = False
    self.attached_area_m2 = 0.0
    self.hinged_anchor_block = None
    self.hinged_area_m2 = 0.0

  def compute_wrench_and_stage_cut(
      self,
      block: BlockState,
      tip_pos_world: np.ndarray,
      tip_rot_world: np.ndarray,
      tip_vel_world: np.ndarray,
      tip_omega_world: np.ndarray,
      block_pos_world: np.ndarray,
      block_rot_world: np.ndarray,
      dt_s: float,
      *,
      return_breakdown: bool = False,
  ) -> StepWrench:
    """Evaluates cutting wrenches and stages swept heightfield removal.

    Args:
      block: Current block state (read-only during this call).
      tip_pos_world: Blade apex position in world frame (m).
      tip_rot_world: 3x3 rotation matrix from tool frame to world frame.
      tip_vel_world: Linear velocity of the blade apex in world frame (m/s).
      tip_omega_world: Angular velocity of the tool in world frame (rad/s).
      block_pos_world: Block frame origin (z=0 plane center) in world frame (m).
      block_rot_world: 3x3 rotation matrix from block frame to world frame.
      dt_s: Timestep duration in seconds.
      return_breakdown: When True, populate `StepWrench.breakdown` with exact
        per-term additive forces.

    Returns:
      StepWrench to inject into `data.xfrc_applied` before `mj_step2`.
    """
    r_bw = block_rot_world.T
    tip_pos_b = r_bw @ (tip_pos_world - block_pos_world)
    tip_rot_b = r_bw @ tip_rot_world
    sub = self._cfg.substrate
    tip_z_b = float(tip_pos_b[2])
    z_thresh = sub.thickness_m
    if (
        not return_breakdown
        and not self.was_cutting
        and self.hinged_anchor_block is None
        and tip_z_b + _aabb_min_z(tip_rot_b, self._all_aabb) > z_thresh
    ):
      if self.clog_state > 0.0:
        self.clog_state = max(0.0, self.clog_state - 0.02 * dt_s)
      self._staged_points = _EMPTY_PTS
      self._staged_undercut = False
      self._prev_tip_pos_block = tip_pos_b.copy()
      self._prev_tip_rot_block = tip_rot_b.copy()
      return StepWrench(
          force_on_block_world=_ZERO3,
          torque_on_block_world=_ZERO3,
          contact_point_world=tip_pos_world.copy(),
          cut_area_m2=0.0,
          cut_width_m=0.0,
          mean_depth_m=0.0,
          advance_m=0.0,
          clog_state=self.clog_state,
          hitting_backing=False,
          is_cutting=False,
          exit_event='',
          breakdown=None,
      )

    tip_vel_b = r_bw @ tip_vel_world
    tip_omega_b = r_bw @ tip_omega_world

    if self._prev_tip_pos_block is None or self._prev_tip_rot_block is None:
      prev_pos_b = tip_pos_b.copy()
      prev_rot_b = tip_rot_b.copy()
    else:
      prev_pos_b = self._prev_tip_pos_block
      prev_rot_b = self._prev_tip_rot_block

    fwd_axis_b = tip_rot_b[:, 0]
    left_axis_b = tip_rot_b[:, 1]
    up_axis_b = tip_rot_b[:, 2]
    # Pitch theta > 0 means +X_tool tilts downward (-Z_block).
    pitch_rad = math.asin(float(np.clip(-float(fwd_axis_b[2]), -1.0, 1.0)))
    # Roll beyond 35 deg on a steep flank risks undercutting the kept wall.
    roll_rad = math.atan2(float(left_axis_b[2]), float(up_axis_b[2]))
    gouge = self._cfg.gouge

    # Compute forward horizontal cutting direction before sampling so we
    # measure true uncut chip thickness ahead of the blade's feathered
    # removal footprint (making force independent of dt and sweep speed).
    fx_h = float(fwd_axis_b[0])
    fy_h = float(fwd_axis_b[1])
    fwd_norm = math.hypot(fx_h, fy_h)
    if fwd_norm > 1e-6:
      inv_fn = 1.0 / fwd_norm
      fd_x = fx_h * inv_fn
      fd_y = fy_h * inv_fn
    else:
      fd_x = 1.0
      fd_y = 0.0
    fwd_dir = np.array((fd_x, fd_y, 0.0), dtype=np.float64)
    left_dir = np.array((-fd_y, fd_x, 0.0), dtype=np.float64)
    v_fwd = float(tip_vel_b[0]) * fd_x + float(tip_vel_b[1]) * fd_y
    v_lat = -float(tip_vel_b[0]) * fd_y + float(tip_vel_b[1]) * fd_x
    v_z = float(tip_vel_b[2])
    v_reg = max(self._cfg.velocity_reg_m_s, 1e-5)

    # Batch edge, forward-lookahead, lateral-flank, and low-cheek queries into
    # one `bilinear_sample` call to minimize per-call NumPy dispatch overhead.
    edge_can_hit = tip_z_b + _aabb_min_z(tip_rot_b, self._edge_aabb) <= z_thresh
    cheek_can_hit = (
        tip_z_b + _aabb_min_z(tip_rot_b, self._cheek_aabb) <= z_thresh
    )
    lat_sign = 1.0 if v_lat >= 0.0 else -1.0
    delta_lat = max(0.75 * max(block.dx_m, block.dy_m), 0.00025)
    cheek_low_idx: np.ndarray | None = None
    cheek_low_pts = _EMPTY_PTS
    n_c = 0
    if cheek_can_hit:
      cheek_z = tip_z_b + self._cheek_local @ tip_rot_b[2]
      cheek_low_mask = cheek_z <= z_thresh
      if cheek_low_mask.any():
        cheek_low_idx = np.flatnonzero(cheek_low_mask)
        cheek_low_pts = tip_pos_b[None, :] + (
            self._cheek_local[cheek_low_idx] @ tip_rot_b.T
        )
        n_c = len(cheek_low_idx)

    has_engaged = False
    edge_b = _EMPTY_PTS
    depths = _EMPTY_PTS[:, 0]
    engaged = np.zeros(0, dtype=bool)
    h_side_all = _EMPTY_PTS[:, 0]
    ib_side_all = engaged
    ch_h = _EMPTY_PTS[:, 0]
    ch_ib = engaged
    if edge_can_hit or n_c > 0:
      n_e = len(self._edge_local) if edge_can_hit else 0
      lookahead_m = (
          1.15 * max(block.dx_m, block.dy_m)
          if (edge_can_hit and v_fwd >= -1e-4)
          else 0.0
      )
      n_ahead = n_e if lookahead_m > 0.0 else 0
      n_side = n_e
      total_q = n_e + n_ahead + n_side + n_c
      qx = np.empty(total_q, dtype=np.float64)
      qy = np.empty(total_q, dtype=np.float64)
      off = 0
      if edge_can_hit:
        edge_b = tip_pos_b[None, :] + (self._edge_local @ tip_rot_b.T)
        ex = edge_b[:, 0]
        ey = edge_b[:, 1]
        qx[0:n_e] = ex
        qy[0:n_e] = ey
        off = n_e
        if n_ahead > 0:
          qx[off : off + n_ahead] = ex + lookahead_m * fd_x
          qy[off : off + n_ahead] = ey + lookahead_m * fd_y
          off += n_ahead
        sx_off = lat_sign * delta_lat * (-fd_y)
        sy_off = lat_sign * delta_lat * fd_x
        qx[off : off + n_side] = ex + sx_off
        qy[off : off + n_side] = ey + sy_off
        off += n_side
      if n_c > 0:
        qx[off:] = cheek_low_pts[:, 0]
        qy[off:] = cheek_low_pts[:, 1]
      q_h, q_ib = block.bilinear_sample(qx, qy)
      off = 0
      if edge_can_hit:
        heights_at = q_h[0:n_e]
        in_b_at = q_ib[0:n_e]
        off = n_e
        if n_ahead > 0:
          heights_ahead = q_h[off : off + n_ahead]
          in_b_ahead = q_ib[off : off + n_ahead]
          off += n_ahead
          in_bounds = in_b_at | in_b_ahead
          heights = np.maximum(
              np.where(in_b_at, heights_at, 0.0),
              np.where(in_b_ahead, heights_ahead, 0.0),
          )
        else:
          in_bounds = in_b_at
          heights = np.where(in_bounds, heights_at, 0.0)
        h_side_all = q_h[off : off + n_side]
        ib_side_all = q_ib[off : off + n_side]
        off += n_side
        depths = np.where(
            in_bounds,
            np.clip(heights - edge_b[:, 2], 0.0, sub.thickness_m),
            0.0,
        )
        engaged = depths > 1e-6
        has_engaged = bool(engaged.any())
      if n_c > 0:
        ch_h = q_h[off:]
        ch_ib = q_ib[off:]

    torque_b = np.zeros(3, dtype=np.float64)
    f_cut_b = _ZERO3
    f_thrust_b = _ZERO3
    f_bevel_n_b = _ZERO3
    f_bevel_f_b = _ZERO3
    f_flank_b = _ZERO3
    f_cheek_b = _ZERO3
    f_back_b = _ZERO3
    f_hinge_b = _ZERO3
    atkins_parts = (0.0, 0.0, 0.0, 0.0)
    contact_pt_b = tip_pos_b
    cut_area = 0.0
    cut_width = 0.0
    mean_depth = 0.0
    advance_m = 0.0
    hitting_backing = False
    is_cutting = False
    exit_event = ''
    staged_list: list[np.ndarray] = []

    # Stribeck stick-slip multiplier boosts friction near zero slip speed.
    speed_slip = math.hypot(v_fwd, v_lat)
    v_str = max(sub.stribeck_vel_m_s, 1e-4)
    stribeck = 1.0 + sub.stribeck_ratio * math.exp(-((speed_slip / v_str) ** 2))
    mu_rake_eff = min(1.2, max(0.0, sub.rake_friction * stribeck))
    mu_bevel_eff = min(1.2, max(0.0, sub.bevel_friction * stribeck))

    if has_engaged:
      # Exact trapezoidal projected width per sample along `left_dir` so sharp
      # V-apex kinks match int (H - z) dy without inflating the apex sample.
      edge_lat = edge_b[:, :2] @ left_dir[:2]
      half_seg = 0.5 * np.maximum(0.0, edge_lat[1:] - edge_lat[:-1])
      dw_all = np.zeros(len(edge_b), dtype=np.float64)
      dw_all[:-1] += half_seg
      dw_all[1:] += half_seg
      if engaged.all():
        d_eng = depths
        ds_eng = self._edge_ds
        dw_eng = dw_all
        pts_eng = edge_b
        n_b_eng = self._edge_normal_local @ tip_rot_b.T
        h_side = h_side_all
        ib_side = ib_side_all
      else:
        d_eng = depths[engaged]
        ds_eng = self._edge_ds[engaged]
        dw_eng = dw_all[engaged]
        pts_eng = edge_b[engaged]
        n_b_eng = self._edge_normal_local[engaged] @ tip_rot_b.T
        h_side = h_side_all[engaged]
        ib_side = ib_side_all[engaged]
      d_area = d_eng * dw_eng
      w_proj = float(dw_eng.sum())
      cut_width = w_proj
      cut_area = float(d_area.sum())
      mean_depth = cut_area / max(w_proj, 1e-9)
      if cut_area > 1e-12:
        contact_pt_b = (d_area @ pts_eng) / cut_area
      else:
        w_fb = d_eng * ds_eng
        contact_pt_b = (w_fb @ pts_eng) / max(float(w_fb.sum()), 1e-12)

      # Effective rake angle: inner face at (pi/2 - pitch) from vertical.
      rake_rad = math.pi / 2.0 - pitch_rad
      # Bevel-riding gate: below 0.30*bevel the outer bevel skates instead of
      # biting; full bite once pitch approaches the bevel angle.
      bite_gain = float(
          np.clip(
              (pitch_rad - 0.30 * gouge.bevel_angle_rad)
              / max(0.55 * gouge.bevel_angle_rad, 0.05),
              0.0,
              1.0,
          )
      )
      fwd_gain = math.tanh(max(0.0, v_fwd) / v_reg)
      h_n = np.where(ds_eng > 1e-9, d_area / ds_eng, 0.0)
      if block.is_homogeneous:
        tau_sc: np.ndarray | float = 1.0
        frac_sc: np.ndarray | float = 1.0
      else:
        tau_sc, _ = block.bilinear_sample_field(
            block.tau_scale_map, pts_eng[:, 0], pts_eng[:, 1]
        )
        frac_sc, _ = block.bilinear_sample_field(
            block.fracture_scale_map, pts_eng[:, 0], pts_eng[:, 1]
        )
      f_sh_pm, f_fr_pm, f_pl_pm, f_cu_pm, f_th_pm, _ = (
          _compute_atkins_components(
              h_n,
              sub,
              rake_rad,
              rake_friction_override=mu_rake_eff,
              tau_scale=tau_sc,
              fracture_scale=frac_sc,
          )
      )
      # Smooth edge-radius onset on intercept terms avoids hard step cliffs.
      edge_engage = np.clip(d_eng * (1.0 / 8.0e-5), 0.0, 1.0)
      ds_gain = ds_eng * (bite_gain * fwd_gain * (1.0 + self.clog_state))
      ds_gain_eng = ds_gain * edge_engage
      if return_breakdown:
        sh_i = f_sh_pm * ds_gain
        fr_i = f_fr_pm * ds_gain_eng
        pl_i = f_pl_pm * ds_gain_eng
        cu_i = f_cu_pm * ds_gain
        f_cut_i = sh_i + fr_i + pl_i + cu_i
        atkins_parts = (
            float(sh_i.sum()),
            float(fr_i.sum()),
            float(pl_i.sum()),
            float(cu_i.sum()),
        )
      else:
        f_cut_i = (f_sh_pm + f_cu_pm) * ds_gain + (
            f_fr_pm + f_pl_pm
        ) * ds_gain_eng
      f_cut_b = float(f_cut_i.sum()) * fwd_dir

      # Unclamped Merchant thrust along per-sample outward normals; negative
      # self-feed scales smoothly with bevel clearance.
      clearance = float(
          np.clip(
              (pitch_rad - gouge.bevel_angle_rad) * _INV_15_DEG,
              0.0,
              1.0,
          )
      )
      sf_gain = self._cfg.self_feed_thrust_scale * (0.20 + 0.80 * clearance)
      ft_raw_i = f_th_pm * ds_gain_eng
      ft_i = np.where(ft_raw_i < 0.0, ft_raw_i * sf_gain, ft_raw_i)
      f_thrust_b = ft_i @ n_b_eng

      # Outer-bevel support acts along per-sample outward normals (generating
      # real lateral wedging away from thick walls when riding a groove edge).
      skate_boost = 1.0 + 1.5 * max(
          0.0,
          (gouge.bevel_angle_rad - pitch_rad) / max(gouge.bevel_angle_rad, 0.1),
      )
      vn_i = n_b_eng @ tip_vel_b
      fn_i = np.maximum(
          0.0,
          sub.bevel_stiffness_n_m2 * skate_boost * d_area
          + sub.bevel_damping_ns_m2 * ds_eng * vn_i,
      )
      f_bevel_n_b = fn_i @ n_b_eng
      if abs(v_fwd) > 1e-6:
        f_bevel_f_i = (mu_bevel_eff * math.tanh(v_fwd / v_reg)) * fn_i
        f_bevel_f_b = float(f_bevel_f_i.sum()) * fwd_dir
        f_fwd_i = f_cut_i + f_bevel_f_i
      else:
        f_fwd_i = f_cut_i

      # Distributed pure couple about contact_pt_b from per-sample edge loads.
      f_sample_b = (
          f_fwd_i[:, None] * fwd_dir[None, :] + (ft_i + fn_i)[:, None] * n_b_eng
      )
      torque_b += np.cross(pts_eng - contact_pt_b[None, :], f_sample_b).sum(
          axis=0
      )

      # One-sided lateral flank pry: probe local H(x, y +- delta) in the
      # motion direction so moving into an empty groove meets no wall force.
      d_side = np.where(ib_side, np.maximum(0.0, h_side - pts_eng[:, 2]), 0.0)
      facing = np.maximum(0.0, lat_sign * (n_b_eng @ left_dir)) * ds_eng
      buried_wall_h = float(
          np.dot(facing, np.clip(d_side * (1.0 / 0.00025), 0.0, 1.0))
      )
      lat_reg = math.tanh(v_lat / v_reg)
      f_lat = (
          sub.flank_stiffness_n_m2
          * buried_wall_h
          * lat_reg
          * (1.0 + gouge.width_m / 0.003)
      )
      f_flank_b = f_lat * left_dir

      # Yaw pry resistance weighted by buried material on both flanks.
      yaw_lever = max(0.5 * gouge.width_m, 0.0005)
      torque_b[2] += (
          sub.flank_stiffness_n_m2
          * mean_depth
          * yaw_lever
          * math.tanh(float(tip_omega_b[2]) * 2.0)
          * 4.0
      )

      # Hessian/jute backing snag (battleship linoleum).
      if sub.has_backing:
        min_eng_z = float(pts_eng[:, 2].min())
        if min_eng_z <= sub.backing_height_m:
          hitting_backing = True
          pen = sub.backing_height_m - min_eng_z
          f_back_b = sub.backing_snag_force_n * fwd_gain * fwd_dir
          f_back_b[2] -= 1.5e4 * pen + 40.0 * max(0.0, -v_z)

      # Sweep and stage monotonic removal when advancing or plunging cleanly.
      disp_vec = tip_pos_b - prev_pos_b
      disp_fwd = float(disp_vec[0]) * fd_x + float(disp_vec[1]) * fd_y
      disp_down = max(0.0, -float(disp_vec[2]))
      if (disp_fwd > 1e-7 and bite_gain > 0.15) or disp_down > 1e-7:
        is_cutting = True
        advance_m = max(0.0, disp_fwd)
        max_disp = float(np.linalg.norm(disp_vec))
        n_sub = min(
            _MAX_SWEEP_SUBSTEPS,
            max(1, int(math.ceil(max_disp / max(0.5 * block.dx_m, 1e-5)))),
        )
        if n_sub == 1:
          staged_list.append(edge_b)
        else:
          for s_idx in range(1, n_sub + 1):
            frac = s_idx / n_sub
            if s_idx == n_sub:
              staged_list.append(edge_b)
            else:
              p_s = (1.0 - frac) * prev_pos_b + frac * tip_pos_b
              r_s = _blend_rotations(prev_rot_b, tip_rot_b, frac)
              pts_s = p_s[None, :] + (self._edge_local @ r_s.T)
              staged_list.append(pts_s)
        # Accumulate flute clog (stronger on narrow micro-gouges and backing).
        width_factor = (0.002 / max(gouge.width_m, 0.0005)) ** 1.5
        backing_factor = 4.0 if hitting_backing else 1.0
        self.clog_state = min(
            1.5,
            self.clog_state
            + sub.clog_sensitivity
            * width_factor
            * backing_factor
            * advance_m
            * 15.0,
        )
        self.attached_area_m2 = cut_area
    else:
      # Exiting the cut triggers the root-detachment state machine.
      if self.was_cutting:
        if pitch_rad < 0.7 * gouge.bevel_angle_rad and v_fwd > 0.002:
          exit_event = 'scoop'
          self.attached_area_m2 = 0.0
        elif sub.exit_mode == 'hinged':
          exit_event = 'hinged'
          self.hinged_anchor_block = prev_pos_b.copy()
          self.hinged_area_m2 = max(self.attached_area_m2, 1e-8)
        elif sub.exit_mode == 'snap':
          exit_event = 'snap'
          self.attached_area_m2 = 0.0
        else:
          raise ValueError(f'Unsupported exit_mode: {sub.exit_mode!r}.')
      # Gentle decay of transient clog if tool lifts free; full clear via reset.
      self.clog_state = max(0.0, self.clog_state - 0.02 * dt_s)

    # Sparse outer-blade cheek/heel support behind x = 0 (read-only).
    has_cheek = False
    if n_c > 0 and cheek_low_idx is not None:
      ch_pen = np.where(ch_ib, np.maximum(0.0, ch_h - cheek_low_pts[:, 2]), 0.0)
      ch_hit = ch_pen > 1e-6
      has_cheek = bool(ch_hit.any())
      if has_cheek:
        hit_idx = cheek_low_idx[ch_hit]
        cp_pts = cheek_low_pts[ch_hit]
        cp_pen = ch_pen[ch_hit]
        cp_nrm = self._cheek_normal_local[hit_idx] @ tip_rot_b.T
        cp_w = self._cheek_ds_weight[hit_idx]
        rel_tip = cp_pts - tip_pos_b[None, :]
        v_pts = tip_vel_b[None, :] + np.cross(tip_omega_b[None, :], rel_tip)
        vn_c = (v_pts * cp_nrm).sum(axis=1)
        fn_c = np.maximum(
            0.0,
            sub.bevel_stiffness_n_m2 * cp_pen * cp_w
            + sub.bevel_damping_ns_m2 * cp_w * vn_c,
        )
        f_c_vec = fn_c[:, None] * cp_nrm
        # Tangential sliding friction along cheek surface.
        v_tan = v_pts - vn_c[:, None] * cp_nrm
        v_tan_n = np.sqrt((v_tan * v_tan).sum(axis=1))
        has_vt = v_tan_n > 1e-7
        if has_vt.any():
          u_tan = v_tan[has_vt] / v_tan_n[has_vt, None]
          f_t_mag = (
              mu_bevel_eff * fn_c[has_vt] * np.tanh(v_tan_n[has_vt] / v_reg)
          )
          f_c_vec[has_vt] += f_t_mag[:, None] * u_tan
        f_cheek_b = f_c_vec.sum(axis=0)
        if not has_engaged:
          w_c = cp_pen * cp_w
          contact_pt_b = (w_c @ cp_pts) / max(float(w_c.sum()), 1e-12)
        torque_b += np.cross(cp_pts - contact_pt_b[None, :], f_c_vec).sum(
            axis=0
        )

    # Active soft-cut hinged tail exerts tensile pull until torn or reverse-cut.
    if self.hinged_anchor_block is not None:
      stretch_vec = tip_pos_b - self.hinged_anchor_block
      stretch_m = float(np.linalg.norm(stretch_vec))
      max_tear_n = sub.yield_stress_pa * self.hinged_area_m2
      if stretch_m > 0.006 or (has_engaged and v_fwd < -0.005):
        exit_event = 'tear'
        self.hinged_anchor_block = None
        self.hinged_area_m2 = 0.0
      elif stretch_m > 1e-5:
        pull_n = min(max_tear_n, 400.0 * stretch_m)
        # Tool pulls the anchor along +stretch_vec -> force ON block = +pull.
        f_hinge_b = pull_n * (stretch_vec / stretch_m)
        if not has_engaged and not has_cheek:
          contact_pt_b = self.hinged_anchor_block.copy()
        else:
          torque_b += np.cross(
              self.hinged_anchor_block - contact_pt_b, f_hinge_b
          )

    force_b = (
        f_cut_b
        + f_thrust_b
        + f_bevel_n_b
        + f_bevel_f_b
        + f_flank_b
        + f_cheek_b
        + f_back_b
        + f_hinge_b
    )

    self.was_cutting = is_cutting or (self.was_cutting and has_engaged)
    if not staged_list:
      self._staged_points = _EMPTY_PTS
    elif len(staged_list) == 1:
      self._staged_points = staged_list[0]
    else:
      self._staged_points = np.vstack(staged_list)
    self._staged_undercut = abs(roll_rad) > _UNDERCUT_ROLL_RAD
    self._prev_tip_pos_block = tip_pos_b.copy()
    self._prev_tip_rot_block = tip_rot_b.copy()

    breakdown: ForceBreakdown | None = None
    if return_breakdown:
      breakdown = ForceBreakdown(
          f_cut=block_rot_world @ f_cut_b,
          f_thrust=block_rot_world @ f_thrust_b,
          f_bevel_n=block_rot_world @ f_bevel_n_b,
          f_bevel_fric=block_rot_world @ f_bevel_f_b,
          f_flank=block_rot_world @ f_flank_b,
          f_cheek=block_rot_world @ f_cheek_b,
          f_backing=block_rot_world @ f_back_b,
          f_hinge=block_rot_world @ f_hinge_b,
          atkins_parts_n=atkins_parts,
      )

    return StepWrench(
        force_on_block_world=block_rot_world @ force_b,
        torque_on_block_world=block_rot_world @ torque_b,
        contact_point_world=block_pos_world + block_rot_world @ contact_pt_b,
        cut_area_m2=cut_area,
        cut_width_m=cut_width,
        mean_depth_m=mean_depth,
        advance_m=advance_m,
        clog_state=self.clog_state,
        hitting_backing=hitting_backing,
        is_cutting=is_cutting,
        exit_event=exit_event,
        breakdown=breakdown,
    )

  def commit_cut(self, block: BlockState) -> float:
    """Applies staged heightfield removal after mj_step2; returns volume (m^3)."""
    if self._staged_points.size > 0:
      vol = block.lower_bilinear_footprint(
          self._staged_points,
          radius_cells=0.85,
          record_undercut=self._staged_undercut,
      )
      self._staged_points = _EMPTY_PTS
      return vol
    return 0.0

  def clear_clog(self) -> None:
    """Clears accumulated flute debris (e.g., at a brush/pin wipe dock)."""
    self.clog_state = 0.0


def _blend_rotations(
    rot_a: np.ndarray, rot_b: np.ndarray, frac: float
) -> np.ndarray:
  """Returns an orthonormalized linear interpolation between two 3x3 frames."""
  if frac <= 0.0:
    return rot_a
  if frac >= 1.0:
    return rot_b
  mat = (1.0 - frac) * rot_a + frac * rot_b
  u_mat, _, vt_mat = np.linalg.svd(mat)
  rot = u_mat @ vt_mat
  if np.linalg.det(rot) < 0.0:
    u_mat[:, -1] *= -1.0
    rot = u_mat @ vt_mat
  return rot


class RibbonCurlState:
  """Active curling-ribbon generator and detached-fragment emitter for `<skin>`.

  Maintains one attached active curl (bound to `block`, anchored at the engaged
  contact centroid) and the local-frame vertex buffer for a fixed-capacity ring
  buffer of detached curls (each bound 100% to its own `freejoint` MuJoCo body
  `shaving_k` in `scene.py`). On stroke exit, capacity overflow, or Poisson
  mid-cut breakage, `update()` returns `SpawnedShaving` records carrying exact
  extracted volume and mass.
  """

  def __init__(self, cfg: config.CarvingConfig) -> None:
    """Initializes empty active ribbon and detached debris buffers."""
    if not math.isfinite(cfg.ribbon_step_m) or cfg.ribbon_step_m <= 0.0:
      raise ValueError(
          f'ribbon_step_m must be finite and > 0, got {cfg.ribbon_step_m!r}.'
      )
    if cfg.max_active_ribbon_nodes < 1:
      raise ValueError(
          'max_active_ribbon_nodes must be >= 1, got'
          f' {cfg.max_active_ribbon_nodes!r}.'
      )
    self._cfg = cfg
    self.max_active = cfg.max_active_ribbon_nodes
    self.max_debris = cfg.max_debris_curls
    self.debris_nodes = cfg.debris_nodes_per_curl
    self._active_arc = np.zeros(0, dtype=np.float64)
    self._active_widths = np.zeros(0, dtype=np.float64)
    self._active_depths = np.zeros(0, dtype=np.float64)
    self._active_vols = np.zeros(0, dtype=np.float64)
    self._pending_vol = 0.0
    self._accum_advance = 0.0
    self._prev_area = 0.0
    self._last_root_b = np.array([0.0, 0.0, -0.005], dtype=np.float64)
    self._last_fwd_b = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    self._last_left_b = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    self._last_up_b = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    self._active_verts = np.zeros(
        (self.max_active * _RIBBON_RING_VERTS, 3), dtype=np.float32
    )
    self._debris_verts = np.zeros(
        (self.max_debris * self.debris_nodes * _RIBBON_RING_VERTS, 3),
        dtype=np.float32,
    )
    self._debris_active = np.zeros(self.max_debris, dtype=bool)
    self._debris_cursor = 0
    self._active_mesh_dirty = False
    self._dirty_block: BlockState | None = None
    self.reset()

  @property
  def active_node_count(self) -> int:
    """Number of extruded centerline nodes in the currently attached curl."""
    return int(self._active_arc.size)

  @property
  def active_root_block(self) -> np.ndarray:
    """Block-local root position where the active curl exits the block."""
    return self._last_root_b.copy()

  @property
  def debris_count(self) -> int:
    """Number of occupied slots in the detached shaving ring buffer."""
    return int(self._debris_active.sum())

  @property
  def active_verts(self) -> np.ndarray:
    """Float32 (N_active, 3) vertex array for the active curl `<skin>`."""
    if self._active_mesh_dirty and self._dirty_block is not None:
      self._rebuild_active_mesh(self._dirty_block)
      self._active_mesh_dirty = False
      self._dirty_block = None
    return self._active_verts

  @property
  def debris_verts(self) -> np.ndarray:
    """Float32 (N_debris, 3) body-local vertex array for `debris_curls_skin`."""
    return self._debris_verts

  def reset(self) -> None:
    """Clears active curl and collapses all detached slot vertices to zero."""
    self._active_arc = np.zeros(0, dtype=np.float64)
    self._active_widths = np.zeros(0, dtype=np.float64)
    self._active_depths = np.zeros(0, dtype=np.float64)
    self._active_vols = np.zeros(0, dtype=np.float64)
    self._pending_vol = 0.0
    self._accum_advance = 0.0
    self._prev_area = 0.0
    self._active_verts[:, :] = np.array([0.0, 0.0, -0.006], dtype=np.float32)
    self._debris_verts[:, :] = 0.0
    self._debris_active.fill(False)
    self._debris_cursor = 0
    self._active_mesh_dirty = False
    self._dirty_block = None

  def set_slot_local_ribbon(
      self,
      slot: int,
      centers_local: np.ndarray,
      normals_local: np.ndarray,
      left_local: np.ndarray,
      widths_m: np.ndarray,
  ) -> None:
    """Writes a detached curl's body-local two-sided strip into `slot`."""
    if not 0 <= slot < self.max_debris:
      raise ValueError(
          f'Shaving slot {slot} out of range [0, {self.max_debris}).'
      )
    stride = self.debris_nodes * _RIBBON_RING_VERTS
    dst = self._debris_verts[slot * stride : (slot + 1) * stride]
    _write_strip_vertices(
        dst, centers_local, normals_local, left_local, widths_m
    )
    self._debris_active[slot] = True

  def update(
      self,
      block: BlockState,
      tip_pos_block: np.ndarray,
      tip_rot_block: np.ndarray,
      wrench: StepWrench,
      *,
      removed_volume_m3: float = 0.0,
      root_pos_block: np.ndarray | None = None,
      rng: np.random.Generator | None = None,
  ) -> list[SpawnedShaving]:
    """Advances active curl and returns any newly detached/broken shavings."""
    advancing = (
        wrench.is_cutting
        and math.isfinite(wrench.advance_m)
        and wrench.advance_m > 0.0
    )
    if not advancing and wrench.exit_event not in (
        'scoop',
        'snap',
        'tear',
        'hinged',
    ):
      self._prev_area = 0.0
      return []

    spawned: list[SpawnedShaving] = []
    if advancing:
      fx = float(tip_rot_block[0, 0])
      fy = float(tip_rot_block[1, 0])
      fn = math.hypot(fx, fy)
      fwd = (
          np.array((fx / fn, fy / fn, 0.0), dtype=np.float64)
          if fn > 1e-6
          else self._last_fwd_b
      )
      up_raw = tip_rot_block[:, 2].astype(np.float64)
      up_raw = up_raw - float(np.dot(up_raw, fwd)) * fwd
      un = float(np.linalg.norm(up_raw))
      up = up_raw / un if un > 1e-6 else np.array((0.0, 0.0, 1.0))
      if up[2] < 0.0:
        up = -up
      left = np.cross(up, fwd)
      ln = float(np.linalg.norm(left))
      left = left / ln if ln > 1e-6 else self._last_left_b

      self._last_root_b = (
          tip_pos_block.copy()
          if root_pos_block is None
          else np.asarray(root_pos_block, dtype=np.float64).copy()
      )
      self._last_fwd_b = fwd
      self._last_left_b = left
      self._last_up_b = up
      self._pending_vol += max(0.0, removed_volume_m3)
      self._accum_advance += wrench.advance_m
      if self._active_arc.size > 0:
        self._active_arc += wrench.advance_m
      step = self._cfg.ribbon_step_m
      n_push = int(min(self._accum_advance // step, float(self.max_active)))
      if n_push > 0:
        self._accum_advance = (
            self._accum_advance % step
            if math.isfinite(self._accum_advance)
            else 0.0
        )
        vol_each = self._pending_vol / n_push
        self._pending_vol = 0.0
        for _ in range(n_push):
          if (
              self._active_arc.size >= self.max_active
              and self._cfg.enable_chip_breakage
              and self._active_arc.size >= 8
              and self.max_debris > 0
          ):
            spawned.append(
                self._emit_tail(block, self._active_arc.size // 2, True)
            )
          self._push_node(wrench.cut_width_m, wrench.mean_depth_m, vol_each)
      elif self._active_arc.size == 0:
        self._push_node(
            wrench.cut_width_m, wrench.mean_depth_m, self._pending_vol
        )
        self._pending_vol = 0.0

      # Poisson mid-cut breakage (shorter on brittle lino, boosted on depth &
      # groove crossings).
      n_cur = self._active_arc.size
      if (
          rng is not None
          and self._cfg.enable_chip_breakage
          and n_cur >= 6
          and self.max_debris > 0
      ):
        mean_len = max(self._cfg.substrate.mean_chip_length_m, 0.002)
        depth_boost = 1.0 + 0.5 * (wrench.mean_depth_m / 0.0015)
        cross_boost = 0.0
        if self._prev_area > 1e-7 and wrench.cut_area_m2 < (
            0.45 * self._prev_area
        ):
          cross_boost = 1.5
        p_break = 1.0 - math.exp(
            -wrench.advance_m * (depth_boost + cross_boost) / mean_len
        )
        if float(rng.random()) < p_break:
          lo = max(3, n_cur // 3)
          hi = max(lo + 1, min(n_cur - 2, (2 * n_cur) // 3 + 1))
          split = int(rng.integers(lo, hi))
          spawned.append(self._emit_tail(block, split, True))

      self._prev_area = wrench.cut_area_m2
      self._active_mesh_dirty = True
      self._dirty_block = block
    elif wrench.exit_event in ('scoop', 'snap', 'tear'):
      if self._active_arc.size >= 2 and self.max_debris > 0:
        if self._pending_vol > 0.0:
          self._active_vols[0] += self._pending_vol
          self._pending_vol = 0.0
        spawned.append(self._emit_tail(block, 0, False))
      self._clear_active()
      self._prev_area = 0.0
    elif self._active_arc.size > 0 and wrench.exit_event == 'hinged':
      self._active_mesh_dirty = True
      self._dirty_block = block
    else:
      self._prev_area = 0.0
    return spawned

  def _push_node(self, width_m: float, depth_m: float, vol_m3: float) -> None:
    """Prepends a new root node while conserving any overflowed tail volume."""
    dropped_vol = (
        float(self._active_vols[-1])
        if self._active_vols.size >= self.max_active
        else 0.0
    )
    self._active_arc = np.concatenate([[0.0], self._active_arc])[
        : self.max_active
    ]
    self._active_widths = np.concatenate(
        [[max(width_m, 0.0004)], self._active_widths]
    )[: self.max_active]
    self._active_depths = np.concatenate(
        [[max(depth_m, 0.0002)], self._active_depths]
    )[: self.max_active]
    self._active_vols = np.concatenate([[max(vol_m3, 0.0)], self._active_vols])[
        : self.max_active
    ]
    if dropped_vol > 0.0:
      self._active_vols[-1] += dropped_vol

  def _clear_active(self) -> None:
    self._active_arc = np.zeros(0, dtype=np.float64)
    self._active_widths = np.zeros(0, dtype=np.float64)
    self._active_depths = np.zeros(0, dtype=np.float64)
    self._active_vols = np.zeros(0, dtype=np.float64)
    self._pending_vol = 0.0
    self._accum_advance = 0.0
    self._active_verts[:, :] = np.array([0.0, 0.0, -0.006], dtype=np.float32)
    self._active_mesh_dirty = False
    self._dirty_block = None

  def _compute_active_curve(
      self, block: BlockState
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes block-local `(centers, normals, widths)` for active nodes."""
    n = self._active_arc.size
    if n == 0:
      return (
          np.zeros((0, 3), dtype=np.float64),
          np.zeros((0, 3), dtype=np.float64),
          np.zeros(0, dtype=np.float64),
      )
    r_curl = max(self._cfg.substrate.curl_radius_m, 0.001)
    fwd = self._last_fwd_b
    up = self._last_up_b
    s = self._active_arc
    ang = s / r_curl
    sin_a = np.sin(ang)
    cos_a = np.cos(ang)
    radial = r_curl / (1.0 + 0.08 * ang)
    back_offset = -radial * sin_a - 0.15 * s
    up_offset = radial * (1.0 - cos_a) + 0.00045
    lat_offset = 0.08 * s * np.sin(0.5 * ang)
    centers = (
        self._last_root_b[None, :]
        + back_offset[:, None] * fwd[None, :]
        + lat_offset[:, None] * self._last_left_b[None, :]
        + up_offset[:, None] * up[None, :]
    )
    floor_z, in_b = block.bilinear_sample(centers[:, 0], centers[:, 1])
    if np.any(in_b):
      centers[in_b, 2] = np.maximum(centers[in_b, 2], floor_z[in_b] + 0.00035)
    normals = sin_a[:, None] * fwd[None, :] + cos_a[:, None] * up[None, :]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    return centers, normals, self._active_widths.copy()

  def _rebuild_active_mesh(self, block: BlockState) -> None:
    """Rebuilds the spiraling active ribbon mesh above `block.height_m`."""
    c_act, n_act, w_act = self._compute_active_curve(block)
    n = len(c_act)
    centers = np.zeros((self.max_active, 3), dtype=np.float64)
    normals = np.zeros((self.max_active, 3), dtype=np.float64)
    widths = np.zeros(self.max_active, dtype=np.float64)
    if n > 0:
      centers[:n] = c_act
      normals[:n] = n_act
      widths[:n] = w_act
      if n < self.max_active:
        centers[n:] = c_act[-1]
        normals[n:] = n_act[-1]
    _write_strip_vertices(
        self._active_verts, centers, normals, self._last_left_b, widths
    )

  def _emit_tail(
      self, block: BlockState, split_idx: int, is_midcut_break: bool
  ) -> SpawnedShaving:
    """Splits off active nodes `[split_idx:]` into a resampled `SpawnedShaving`."""
    c_all, n_all, w_all = self._compute_active_curve(block)
    c_seg = c_all[split_idx:]
    n_seg = n_all[split_idx:]
    w_seg = w_all[split_idx:]
    vol = float(self._active_vols[split_idx:].sum())
    if split_idx > 0:
      self._active_arc = self._active_arc[:split_idx]
      self._active_widths = self._active_widths[:split_idx]
      self._active_depths = self._active_depths[:split_idx]
      self._active_vols = self._active_vols[:split_idx]
    m = self.debris_nodes
    src_t = np.linspace(0.0, 1.0, len(c_seg))
    dst_t = np.linspace(0.0, 1.0, m)
    c_res = np.column_stack(
        [np.interp(dst_t, src_t, c_seg[:, a]) for a in range(3)]
    )
    n_res = np.column_stack(
        [np.interp(dst_t, src_t, n_seg[:, a]) for a in range(3)]
    )
    n_res /= np.maximum(np.linalg.norm(n_res, axis=1, keepdims=True), 1e-9)
    w_res = np.interp(dst_t, src_t, w_seg)
    slot = self._debris_cursor % self.max_debris
    self._debris_cursor += 1
    self._debris_active[slot] = True
    mass_kg = max(
        self._cfg.shaving_min_mass_kg,
        self._cfg.substrate.density_kg_m3 * vol,
    )
    # Seed placeholder vertices centered at c_res[0] until scene.py re-bases in
    # the shaving freejoint's principal-axis frame.
    self.set_slot_local_ribbon(
        slot, c_res - c_res[0:1], n_res, self._last_left_b, w_res
    )
    return SpawnedShaving(
        slot=slot,
        centers_b=c_res,
        widths_m=w_res,
        normals_b=n_res,
        left_b=self._last_left_b.copy(),
        volume_m3=vol,
        mass_kg=mass_kg,
        is_midcut_break=is_midcut_break,
    )


def _write_strip_vertices(
    out_verts: np.ndarray,
    centers: np.ndarray,
    normals: np.ndarray,
    left_dir: np.ndarray,
    widths: np.ndarray,
) -> None:
  """Writes a two-sided 3-point U-section ribbon into out_verts."""
  n_nodes = len(centers)
  if n_nodes == 0:
    return
  hw = 0.5 * widths[:, None]
  lat = hw * left_dir[None, :]
  cup = (0.18 * hw) * normals
  offset = 0.00038 * normals
  p_l = centers + lat + cup
  p_r = centers - lat + cup
  rings = out_verts.reshape(n_nodes, _RIBBON_RING_VERTS, 3)
  # Top 3 vertices (stained skin face) and offset bottom 3 (raw cut core).
  # Keep 0.38 mm separation so closeup depth buffers avoid z-fighting.
  rings[:, 0, :] = p_l
  rings[:, 1, :] = centers
  rings[:, 2, :] = p_r
  rings[:, 3, :] = p_l - offset
  rings[:, 4, :] = centers - offset
  rings[:, 5, :] = p_r - offset


def build_ribbon_skin_topology(
    num_curls: int, nodes_per_curl: int
) -> tuple[np.ndarray, np.ndarray]:
  """Returns (texcoords (V, 2), faces (F, 3)) for a batched ribbon `<skin>`."""
  verts_per_curl = nodes_per_curl * _RIBBON_RING_VERTS
  total_verts = num_curls * verts_per_curl
  texcoords = np.zeros((total_verts, 2), dtype=np.float32)
  faces: list[tuple[int, int, int]] = []
  for curl in range(num_curls):
    curl_base = curl * verts_per_curl
    for i in range(nodes_per_curl):
      v_coord = i / max(nodes_per_curl - 1, 1)
      b = curl_base + i * _RIBBON_RING_VERTS
      texcoords[b + 0 : b + 3] = (0.25, v_coord)  # Stained top skin.
      texcoords[b + 3 : b + 6] = (0.75, v_coord)  # Raw cut underside.
      if i + 1 < nodes_per_curl:
        bn = b + _RIBBON_RING_VERTS
        for j in range(2):
          # Top face (+normal winding).
          faces.append((b + j, bn + j, bn + j + 1))
          faces.append((b + j, bn + j + 1, b + j + 1))
          # Bottom face (-normal winding).
          faces.append((b + 3 + j, bn + 3 + j + 1, bn + 3 + j))
          faces.append((b + 3 + j, b + 3 + j + 1, bn + 3 + j + 1))
  return texcoords, np.asarray(faces, dtype=np.int32)
