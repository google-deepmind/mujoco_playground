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

"""Target carving patterns, reference print renders, and grading specs.

Each `CompiledCarvingTarget` defines:
  - `target_mask`: `(nrow, ncol)` boolean grid of vertices that should print
    cleanly white (un-inked under a rolling virtual brayer).
  - `forbidden_mask`: `(nrow, ncol)` boolean grid outside the tolerance collar
    around `target_mask` that must remain proud (uncarved).
  - `guide_mask`: `(nrow - 1, ncol - 1)` float32 cell mask in `[0, 1]` painted
    onto uncarved block skin like a transferred pencil/chalk design so human
    viewers and vision policies can see where to carve.
  - `target_print_rgb`: `(H, W, 3)` uint8 anti-aliased monochrome relief print
    showing the desired drawing (paper white where `sdf <= 0`, dark ink where
    `sdf > 0`, `+Y` mapped to row 0 to match the overhead camera view).
  - `contours_xy_m`: polyline segments in the block-local XY frame (m) for
    lightweight 3D overlay lines in viewers.
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import math
import types

from mujoco_playground.tasks.evaluation.mujoco.printmaking import carving_physics
import numpy as np

# Default (width, height) for `target_print_rgb`, matching the 3:2 aspect ratio
# of the 150 x 100 mm carving block (3.2 px/mm).
DEFAULT_TARGET_PRINT_SIZE: tuple[int, int] = (480, 320)

_PAPER_RGB = np.array((245.0, 243.0, 236.0), dtype=np.float32)
_INK_RGB = np.array((22.0, 24.0, 30.0), dtype=np.float32)


@dataclasses.dataclass(frozen=True)
class CarvingTargetSpec:
  """Resolution-independent specification of a printmaking carving task."""

  name: str
  description: str
  default_gouge: str
  target_depth_m: float
  margin_m: float
  min_recall: float
  max_outside_ratio: float
  max_chatter_fraction: float
  retract_clearance_m: float = 0.008
  max_safe_force_n: float = 80.0
  force_soft_limit_n: float = 35.0
  max_backing_penetration_m: float = 0.00025
  # Tiny pinholes inside carved-away grooves stay un-inked and do not ruin a
  # relief print; only piercing beyond this area fails an unbacked block
  # (10 mm^2 ~= a 3.2 x 3.2 mm hole, ~160 cells at 0.25 mm spacing).
  max_pierced_area_m2: float = 10.0e-6
  max_failure_outside_ratio: float = 2.5
  episode_length_s: float = 8.0
  brayer_bridge_radius_m: float = 0.004
  soft_sag_depth_m: float = 0.0010
  proud_tol_m: float = 0.00015
  signed_distance_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] = (
      dataclasses.field(repr=False, default=lambda x, y: np.ones_like(x))
  )
  contours_xy_m: tuple[tuple[tuple[float, float], ...], ...] = ()


@dataclasses.dataclass(frozen=True)
class CompiledCarvingTarget:
  """Pre-rasterized masks and reference print bound to one `BlockState` grid."""

  spec: CarvingTargetSpec
  target_mask: np.ndarray  # (nrow, ncol) bool
  forbidden_mask: np.ndarray  # (nrow, ncol) bool
  guide_mask: np.ndarray  # (nrow - 1, ncol - 1) float32 in [0, 1]
  target_print_rgb: np.ndarray  # (H, W, 3) uint8
  target_count: int


def _dist_to_segment(
    x: np.ndarray,
    y: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> np.ndarray:
  """Euclidean distance from `(x, y)` grids to segment `(x0, y0) -> (x1, y1)`."""
  dx = x1 - x0
  dy = y1 - y0
  seg_sq = dx * dx + dy * dy
  if seg_sq < 1e-18:
    return np.hypot(x - x0, y - y0)
  t = np.clip(((x - x0) * dx + (y - y0) * dy) / seg_sq, 0.0, 1.0)
  return np.hypot(x - (x0 + t * dx), y - (y0 + t * dy))


def _dist_to_box(
    x: np.ndarray,
    y: np.ndarray,
    half_x: float,
    half_y: float,
    cx: float = 0.0,
    cy: float = 0.0,
) -> np.ndarray:
  """Signed distance to axis-aligned rectangle (negative inside)."""
  qx = np.abs(x - cx) - half_x
  qy = np.abs(y - cy) - half_y
  outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
  inside = np.minimum(np.maximum(qx, qy), 0.0)
  return outside + inside


def _dist_to_arc(
    x: np.ndarray,
    y: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    ang_lo: float,
    ang_hi: float,
) -> np.ndarray:
  """Euclidean distance from `(x, y)` grids to circular arc `[ang_lo, ang_hi]`."""
  dx = x - cx
  dy = y - cy
  ang = np.arctan2(dy, dx)
  mid = 0.5 * (ang_lo + ang_hi)
  half_span = 0.5 * (ang_hi - ang_lo)
  rel = (ang - mid + math.pi) % (2.0 * math.pi) - math.pi
  in_span = np.abs(rel) <= half_span
  radial = np.abs(np.hypot(dx, dy) - radius)
  d0 = np.hypot(
      x - (cx + radius * math.cos(ang_lo)), y - (cy + radius * math.sin(ang_lo))
  )
  d1 = np.hypot(
      x - (cx + radius * math.cos(ang_hi)), y - (cy + radius * math.sin(ang_hi))
  )
  return np.where(in_span, radial, np.minimum(d0, d1))


def render_target_print(
    spec: CarvingTargetSpec,
    block_size_xy_m: tuple[float, float],
    image_size: tuple[int, int] = DEFAULT_TARGET_PRINT_SIZE,
    *,
    mirror_x: bool = False,
    samples_per_axis: int = 4,
) -> np.ndarray:
  """Renders an anti-aliased `(H, W, 3)` uint8 monochrome reference print.

  Paper-white pixels mark the target region to carve away (`sdf <= 0`); dark-ink
  pixels mark the proud surface to keep (`sdf > 0`). Row 0 corresponds to `+Y`
  in the block frame (matching the overhead camera), and setting `mirror_x=True`
  flips horizontally to match a pulled paper impression.

  Args:
    spec: Target pattern specification.
    block_size_xy_m: Physical `(size_x_m, size_y_m)` block dimensions.
    image_size: Output `(width, height)` in pixels.
    mirror_x: When True, flip the X axis as in a pulled relief print.
    samples_per_axis: Supersampling factor per pixel axis for anti-aliasing.

  Returns:
    Contiguous `(height, width, 3)` uint8 RGB array.
  """
  width, height = image_size
  if width <= 0 or height <= 0:
    raise ValueError(f'image_size must be positive, got {image_size!r}.')
  ss = max(1, int(samples_per_axis))
  size_x, size_y = block_size_xy_m
  hx = 0.5 * size_x
  hy = 0.5 * size_y
  px_w = size_x / width
  px_h = size_y / height
  sub_offsets = (np.arange(ss, dtype=np.float64) + 0.5) / ss - 0.5
  x_centers = -hx + (np.arange(width, dtype=np.float64) + 0.5) * px_w
  if mirror_x:
    x_centers = -x_centers
  y_centers = hy - (np.arange(height, dtype=np.float64) + 0.5) * px_h
  gx0, gy0 = np.meshgrid(x_centers, y_centers)
  coverage = np.zeros((height, width), dtype=np.float32)
  for oy in sub_offsets:
    gy = gy0 - oy * px_h
    for ox in sub_offsets:
      dx = -ox * px_w if mirror_x else ox * px_w
      coverage += (spec.signed_distance_fn(gx0 + dx, gy) <= 0.0).astype(
          np.float32
      )
  coverage /= float(ss * ss)
  rgb = _INK_RGB * (1.0 - coverage[:, :, None]) + _PAPER_RGB * (
      coverage[:, :, None]
  )
  return np.ascontiguousarray(
      np.clip(np.rint(rgb), 0.0, 255.0).astype(np.uint8)
  )


def compile_target(
    spec: CarvingTargetSpec,
    block: carving_physics.BlockState,
    *,
    target_print_size: tuple[int, int] = DEFAULT_TARGET_PRINT_SIZE,
    mirror_target_print: bool = False,
) -> CompiledCarvingTarget:
  """Rasterizes `spec` onto the exact vertex and cell grid of `block`."""
  xs = np.linspace(
      -block.half_x_m, block.half_x_m, block.ncol, dtype=np.float64
  )
  ys = np.linspace(
      -block.half_y_m, block.half_y_m, block.nrow, dtype=np.float64
  )
  gx, gy = np.meshgrid(xs, ys)
  sdf_v = spec.signed_distance_fn(gx, gy)
  target_mask = sdf_v <= 0.0
  # Exclude the 1-cell boundary seam adjacent to the bezel strips.
  interior = np.ones((block.nrow, block.ncol), dtype=bool)
  interior[0, :] = False
  interior[-1, :] = False
  interior[:, 0] = False
  interior[:, -1] = False
  target_mask &= interior
  forbidden_mask = (sdf_v > spec.margin_m) & interior
  target_count = max(1, int(target_mask.sum()))

  # Cell-centered visual transfer guide: subtle fill + crisp boundary rim.
  cx = 0.5 * (xs[:-1] + xs[1:])
  cy = 0.5 * (ys[:-1] + ys[1:])
  gcx, gcy = np.meshgrid(cx, cy)
  sdf_c = spec.signed_distance_fn(gcx, gcy)
  rim_half_w = max(0.00045, 1.5 * max(block.dx_m, block.dy_m))
  in_fill = (sdf_c <= 0.0).astype(np.float32) * 0.50
  on_rim = (np.abs(sdf_c) <= rim_half_w).astype(np.float32) * 1.0
  guide_mask = np.maximum(in_fill, on_rim)
  target_print_rgb = render_target_print(
      spec,
      (block.substrate.size_x_m, block.substrate.size_y_m),
      image_size=target_print_size,
      mirror_x=mirror_target_print,
  )
  return CompiledCarvingTarget(
      spec=spec,
      target_mask=target_mask,
      forbidden_mask=forbidden_mask,
      guide_mask=guide_mask,
      target_print_rgb=target_print_rgb,
      target_count=target_count,
  )


def _rect_contours(
    half_x: float, half_y: float, cx: float = 0.0, cy: float = 0.0
) -> tuple[tuple[tuple[float, float], ...], ...]:
  return (
      (
          (cx - half_x, cy - half_y),
          (cx + half_x, cy - half_y),
          (cx + half_x, cy + half_y),
          (cx - half_x, cy + half_y),
          (cx - half_x, cy - half_y),
      ),
  )


def _arc_contours(
    cx: float,
    cy: float,
    radius: float,
    ang_lo: float,
    ang_hi: float,
    n_pts: int = 33,
) -> tuple[tuple[tuple[float, float], ...], ...]:
  """Returns a sampled circular-arc polyline in block-local XY coordinates."""
  angs = np.linspace(ang_lo, ang_hi, n_pts)
  pts = tuple(
      (cx + radius * math.cos(float(a)), cy + radius * math.sin(float(a)))
      for a in angs
  )
  return (pts,)


ARC_CENTER_X_M = 0.0
ARC_CENTER_Y_M = -0.046
ARC_RADIUS_M = 0.054
ARC_ANGLE_LO_RAD = math.radians(66.0)
ARC_ANGLE_HI_RAD = math.radians(114.0)

TARGETS: types.MappingProxyType[str, CarvingTargetSpec] = (
    types.MappingProxyType({
        'straight_line': CarvingTargetSpec(
            name='straight_line',
            description=(
                'Carve a clean 48 mm straight groove along the block centerline'
                ' and retract clear of the surface.'
            ),
            default_gouge='v_60_3mm',
            target_depth_m=0.0012,
            margin_m=0.0026,
            min_recall=0.75,
            max_outside_ratio=0.35,
            max_chatter_fraction=0.15,
            episode_length_s=6.0,
            signed_distance_fn=lambda x, y: (
                _dist_to_segment(x, y, -0.024, 0.0, 0.024, 0.0) - 0.00055
            ),
            contours_xy_m=_rect_contours(0.024, 0.0008),
        ),
        'clear_rect': CarvingTargetSpec(
            name='clear_rect',
            description=(
                'Clear a 32 x 12 mm rectangular background pocket below'
                ' brayer-sag depth without chatter islands, then retract.'
            ),
            default_gouge='u_4mm',
            target_depth_m=0.0013,
            margin_m=0.0038,
            min_recall=0.72,
            max_outside_ratio=0.40,
            max_chatter_fraction=0.25,
            episode_length_s=20.0,
            signed_distance_fn=lambda x, y: _dist_to_box(x, y, 0.016, 0.006),
            contours_xy_m=_rect_contours(0.016, 0.006),
        ),
        'curved_arc': CarvingTargetSpec(
            name='curved_arc',
            description=(
                'Carve a curved circular arc with continuous yaw tracking'
                ' around the gouge apex and retract clear of the block.'
            ),
            default_gouge='v_60_3mm',
            target_depth_m=0.0009,
            margin_m=0.0035,
            min_recall=0.70,
            max_outside_ratio=0.45,
            max_chatter_fraction=0.15,
            episode_length_s=8.0,
            signed_distance_fn=lambda x, y: (
                _dist_to_arc(
                    x,
                    y,
                    ARC_CENTER_X_M,
                    ARC_CENTER_Y_M,
                    ARC_RADIUS_M,
                    ARC_ANGLE_LO_RAD,
                    ARC_ANGLE_HI_RAD,
                )
                - 0.00055
            ),
            contours_xy_m=_arc_contours(
                ARC_CENTER_X_M,
                ARC_CENTER_Y_M,
                ARC_RADIUS_M,
                ARC_ANGLE_LO_RAD,
                ARC_ANGLE_HI_RAD,
            ),
        ),
    })
)


def get_target(name: str) -> CarvingTargetSpec:
  """Returns the named `CarvingTargetSpec`, raising `KeyError` if unknown."""
  if name not in TARGETS:
    raise KeyError(
        f'Unknown carving target {name!r}; expected one of {sorted(TARGETS)}.'
    )
  return TARGETS[name]
