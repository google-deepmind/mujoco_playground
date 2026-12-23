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
"""Visual-only holiday workshop theme for the box taping scene.

All textures and decorative meshes are synthesized procedurally using only
NumPy and the Python standard library. Every decorative geom is attached to
`worldbody` in visual `group="2"` with `contype="0" conaffinity="0" mass="0"
density="0"` so physics, body counts, inertias, and contacts remain identical
to the default theme.
"""

import functools
import math

import mujoco
from mujoco_playground.tasks.evaluation.mujoco.box_taping import config as cfg_mod
from mujoco_playground.tasks.evaluation.mujoco.box_taping.assets import box_mesh as box_mod
from mujoco_playground.tasks.evaluation.mujoco.box_taping.assets import tape_mesh as tape_mod
import numpy as np

BOX_MATERIAL = 'bt_hol_box_wrap'

_VIS = 'contype="0" conaffinity="0" mass="0" density="0" group="2"'
_VIS_NS = f'{_VIS} castshadow="false"'
_Rgb = tuple[float, float, float]
_Vec3 = tuple[float, float, float]

# (z_base, height, r_outer, r_top, n_lobes, droop) for the 6-tier spruce tree.
_TREE_TIERS: tuple[tuple[float, float, float, float, int, float], ...] = (
    (0.31, 0.34, 0.40, 0.135, 14, 0.028),
    (0.51, 0.32, 0.35, 0.115, 13, 0.025),
    (0.70, 0.30, 0.295, 0.095, 12, 0.022),
    (0.88, 0.27, 0.24, 0.072, 11, 0.019),
    (1.05, 0.25, 0.185, 0.045, 10, 0.016),
    (1.20, 0.25, 0.13, 0.014, 9, 0.012),
)

# (name, rgba, specular, shininess, roughness, extra_attrs).
_SOLID_MATERIALS: tuple[tuple[str, str, float, float, float, str], ...] = (
    ('bt_table_steel', '0.18 0.25 0.20 1', 0.28, 0.30, 0.48, 'metallic="0.25"'),
    ('bt_kraft', '0.64 0.49 0.31 1', 0.08, 0.10, 0.85, 'metallic="0"'),
    ('bt_pillow', '0.74 0.72 0.66 1', 0.05, 0.08, 0.92, 'metallic="0"'),
    ('bt_tape_bulk', '0.78 0.60 0.20 1', 0.38, 0.48, 0.34, 'metallic="0.25"'),
    (
        'bt_tape_bulk_blue',
        '0.14 0.50 0.29 1',
        0.35,
        0.45,
        0.35,
        'metallic="0.05"',
    ),
    ('bt_rubber', '0.12 0.12 0.13 1', 0.10, 0.12, 0.82, 'metallic="0"'),
    ('bt_gun_red', '0.72 0.12 0.14 1', 0.38, 0.45, 0.38, 'metallic="0"'),
    ('bt_gun_blue', '0.13 0.48 0.28 1', 0.38, 0.45, 0.38, 'metallic="0"'),
    ('bt_gun_dark', '0.20 0.18 0.17 1', 0.22, 0.25, 0.55, 'metallic="0"'),
    ('bt_gun_metal', '0.74 0.64 0.44 1', 0.58, 0.62, 0.32, 'metallic="0.55"'),
    ('bt_fixture_dark', '0.14 0.26 0.18 1', 0.16, 0.20, 0.65, 'metallic="0"'),
    ('bt_holster', '0.26 0.18 0.13 1', 0.18, 0.22, 0.60, 'metallic="0"'),
    (
        'bt_holster_accent',
        '0.86 0.66 0.22 1',
        0.34,
        0.40,
        0.40,
        'metallic="0.30"',
    ),
    ('bt_hol_pine_dark', '0.09 0.30 0.16 1', 0.08, 0.12, 0.84, ''),
    ('bt_hol_pine_mid', '0.14 0.38 0.21 1', 0.09, 0.14, 0.82, ''),
    ('bt_hol_bark', '0.32 0.20 0.12 1', 0.05, 0.08, 0.90, ''),
    ('bt_hol_pot', '0.50 0.14 0.14 1', 0.22, 0.28, 0.52, ''),
    ('bt_hol_skirt', '0.54 0.11 0.14 1', 0.05, 0.08, 0.92, ''),
    ('bt_hol_cream', '0.76 0.72 0.64 1', 0.08, 0.10, 0.86, ''),
    ('bt_hol_snow', '0.76 0.80 0.86 1', 0.10, 0.12, 0.88, ''),
    (
        'bt_hol_bauble_red',
        '0.80 0.12 0.14 1',
        0.78,
        0.84,
        0.18,
        'metallic="0.35"',
    ),
    (
        'bt_hol_bauble_gold',
        '0.88 0.68 0.22 1',
        0.82,
        0.86,
        0.18,
        'metallic="0.60"',
    ),
    (
        'bt_hol_bauble_ivory',
        '0.84 0.79 0.70 1',
        0.65,
        0.72,
        0.24,
        'metallic="0.25"',
    ),
    (
        'bt_hol_bauble_ice',
        '0.44 0.66 0.82 1',
        0.72,
        0.78,
        0.20,
        'metallic="0.35"',
    ),
    ('bt_hol_light', '1.00 0.78 0.32 1', 0.10, 0.20, 0.40, 'emission="0.82"'),
    (
        'bt_hol_star',
        '0.98 0.76 0.22 1',
        0.75,
        0.80,
        0.22,
        'emission="0.54" metallic="0.55"',
    ),
    ('bt_hol_wire', '0.12 0.18 0.13 1', 0.08, 0.10, 0.80, ''),
    ('bt_hol_gift_green', '0.13 0.42 0.25 1', 0.16, 0.22, 0.62, ''),
    ('bt_hol_gift_navy', '0.13 0.22 0.38 1', 0.18, 0.24, 0.60, ''),
    ('bt_hol_gift_kraft', '0.66 0.50 0.32 1', 0.08, 0.10, 0.82, ''),
    ('bt_hol_rib_gold', '0.84 0.65 0.22 1', 0.48, 0.55, 0.28, 'metallic="0.3"'),
    ('bt_hol_rib_red', '0.74 0.12 0.14 1', 0.42, 0.50, 0.32, ''),
    ('bt_hol_rib_cream', '0.82 0.77 0.66 1', 0.35, 0.42, 0.36, ''),
    ('bt_hol_rib_green', '0.13 0.48 0.27 1', 0.42, 0.50, 0.32, ''),
    ('bt_hol_timber', '0.38 0.25 0.16 1', 0.12, 0.16, 0.72, ''),
    ('bt_hol_brass', '0.76 0.58 0.22 1', 0.60, 0.65, 0.30, 'metallic="0.60"'),
    ('bt_hol_bronze', '0.20 0.17 0.14 1', 0.35, 0.40, 0.45, 'metallic="0.40"'),
    ('bt_hol_candle', '0.98 0.82 0.46 1', 0.05, 0.10, 0.80, 'emission="0.62"'),
)

# (name, texture, extra_attrs).
_TEX_MATERIALS: tuple[tuple[str, str, str], ...] = (
    (
        'bt_floor',
        'bt_floor_tex',
        (
            'texrepeat="1.1 1.1" texuniform="true" reflectance="0.02"'
            ' specular="0.14" shininess="0.18" metallic="0" roughness="0.62"'
        ),
    ),
    (
        'bt_table',
        'bt_hol_oak_tex',
        (
            'texrepeat="1.2 1.5" specular="0.12" shininess="0.18"'
            ' metallic="0" roughness="0.60"'
        ),
    ),
    (
        BOX_MATERIAL,
        'bt_hol_wrap_red_tex',
        'specular="0.10" shininess="0.14" metallic="0" roughness="0.72"',
    ),
    (
        'bt_tape_mat',
        'bt_hol_rib_gold_tex',
        (
            'specular="0.38" shininess="0.50" reflectance="0.04"'
            ' metallic="0.30" roughness="0.28"'
        ),
    ),
    (
        'bt_tape_blue',
        'bt_hol_rib_em_tex',
        (
            'specular="0.38" shininess="0.50" reflectance="0.04"'
            ' metallic="0.10" roughness="0.30"'
        ),
    ),
    (
        'bt_fixture',
        'bt_hol_stripe_tex',
        (
            'texrepeat="0.8 0.8" specular="0.14" shininess="0.18"'
            ' metallic="0" roughness="0.68"'
        ),
    ),
    (
        'bt_hol_gift_red',
        'bt_hol_wrap_red_tex',
        'texrepeat="2.5 2.5" specular="0.14" shininess="0.20" roughness="0.65"',
    ),
    (
        'bt_hol_gift_plaid',
        'bt_hol_plaid_tex',
        'texrepeat="2.0 2.0" specular="0.12" shininess="0.18" roughness="0.68"',
    ),
    (
        'bt_hol_gift_stripe',
        'bt_hol_stripe_tex',
        'texrepeat="1.5 1.5" specular="0.14" shininess="0.20" roughness="0.65"',
    ),
    (
        'bt_hol_rug',
        'bt_hol_rug_tex',
        'specular="0.04" shininess="0.06" roughness="0.94"',
    ),
    (
        'bt_hol_wainscot',
        'bt_hol_wainscot_tex',
        'texrepeat="5.5 1.0" specular="0.06" shininess="0.08" roughness="0.86"',
    ),
    (
        'bt_hol_crate',
        'bt_hol_oak_tex',
        (
            'texrepeat="1.0 1.0" specular="0.08" shininess="0.12"'
            ' roughness="0.76" rgba="0.86 0.80 0.74 1"'
        ),
    ),
)

# (name, pos, size, yaw, box_mat, rib_mat, with_bow).
_GIFTS: tuple[tuple[str, _Vec3, _Vec3, float, str, str, bool], ...] = (
    (
        'bt_hol_gift_l1',
        (-0.12, -1.24, 0.0),
        (0.26, 0.22, 0.19),
        0.26,
        'bt_hol_gift_red',
        'bt_hol_rib_gold',
        False,
    ),
    (
        'bt_hol_gift_l1_top',
        (-0.12, -1.24, 0.1936),
        (0.16, 0.15, 0.12),
        -0.22,
        'bt_hol_gift_stripe',
        'bt_hol_rib_green',
        True,
    ),
    (
        'bt_hol_gift_l2',
        (0.14, -0.98, 0.0),
        (0.22, 0.20, 0.16),
        -0.35,
        'bt_hol_gift_plaid',
        'bt_hol_rib_gold',
        True,
    ),
    (
        'bt_hol_gift_l3',
        (-0.64, -1.42, 0.0),
        (0.28, 0.24, 0.24),
        0.50,
        'bt_hol_gift_navy',
        'bt_hol_rib_cream',
        True,
    ),
    (
        'bt_hol_gift_l4',
        (-0.28, -1.52, 0.0),
        (0.18, 0.18, 0.14),
        -0.15,
        'bt_hol_gift_green',
        'bt_hol_rib_red',
        True,
    ),
    (
        'bt_hol_gift_r_top',
        (1.04, 1.52, 0.28),
        (0.16, 0.15, 0.13),
        0.18,
        'bt_hol_gift_red',
        'bt_hol_rib_gold',
        True,
    ),
    (
        'bt_hol_gift_r1',
        (1.08, 1.14, 0.0),
        (0.26, 0.22, 0.21),
        0.35,
        'bt_hol_gift_green',
        'bt_hol_rib_gold',
        True,
    ),
    (
        'bt_hol_gift_r2',
        (1.36, 1.46, 0.0),
        (0.22, 0.22, 0.16),
        -0.42,
        'bt_hol_gift_kraft',
        'bt_hol_rib_red',
        True,
    ),
    (
        'bt_hol_gift_r3',
        (0.98, 1.96, 0.0),
        (0.22, 0.20, 0.19),
        0.22,
        'bt_hol_gift_stripe',
        'bt_hol_rib_red',
        True,
    ),
)

_TEXTURE_FILES: tuple[tuple[str, str], ...] = (
    ('bt_floor_tex', 'bt_holiday_floor.png'),
    ('bt_hol_oak_tex', 'bt_holiday_oak.png'),
    ('bt_hol_wrap_red_tex', 'bt_holiday_wrap_red.png'),
    ('bt_hol_rib_gold_tex', 'bt_holiday_ribbon_gold.png'),
    ('bt_hol_rib_em_tex', 'bt_holiday_ribbon_emerald.png'),
    ('bt_hol_plaid_tex', 'bt_holiday_plaid.png'),
    ('bt_hol_stripe_tex', 'bt_holiday_stripe.png'),
    ('bt_hol_rug_tex', 'bt_holiday_rug.png'),
    ('bt_hol_wainscot_tex', 'bt_holiday_wainscot.png'),
)


def _to_u8(rgb: np.ndarray) -> np.ndarray:
  return np.ascontiguousarray(np.clip(np.rint(rgb * 255.0), 0, 255), np.uint8)


def _uv_grid(size: int) -> tuple[np.ndarray, np.ndarray]:
  coords = (np.arange(size, dtype=np.float64) + 0.5) / float(size)
  u, v = np.meshgrid(coords, coords, indexing='xy')
  return u, v


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
  t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
  return t * t * (3.0 - 2.0 * t)


def _blend(rgb: np.ndarray, color: _Rgb, mask: np.ndarray) -> np.ndarray:
  c = np.asarray(color, dtype=np.float64)[None, None, :]
  m = mask[:, :, None]
  return rgb * (1.0 - m) + c * m


def _wood_planks_tex(
    size: int,
    n_planks: int,
    base_rgb: _Rgb,
    dark_rgb: _Rgb,
    seam_rgb: _Rgb,
    *,
    tone_spread: float,
    seam_w: float,
    butt_joints: bool,
    seed: int,
) -> np.ndarray:
  """Builds a seamless tileable hardwood plank or butcher-block texture."""
  u, v = _uv_grid(size)
  rng = np.random.default_rng(seed)
  vp = v * float(n_planks)
  row = np.floor(vp).astype(np.int32) % n_planks
  vf = vp - np.floor(vp)
  us = (u + rng.uniform(0.0, 1.0, size=n_planks)[row]) % 1.0
  ta = rng.uniform(-tone_spread, tone_spread, size=n_planks)[row]
  tb = rng.uniform(-tone_spread, tone_spread, size=n_planks)[row]
  freq = rng.integers(5, 10, size=n_planks).astype(np.float64)[row]
  ph0 = rng.uniform(0.0, 2.0 * math.pi, size=n_planks)[row]
  half = (us >= 0.5).astype(np.float64) if butt_joints else 0.0
  tone = ta * (1.0 - half) + tb * half
  phase = ph0 + 1.9 * half

  tau = 2.0 * math.pi
  warp = 0.08 * np.sin(tau * us + phase) + 0.03 * np.sin(
      2.0 * tau * us + 1.7 * phase
  )
  rings = 0.5 + 0.5 * np.sin(tau * freq * (vf + warp) + phase)
  fine = 0.5 + 0.5 * np.sin(
      tau * (26.0 * vf + 2.0 * us) + 0.7 * np.sin(tau * 3.0 * us + phase)
  )
  grain = 0.55 * (rings**1.4) + 0.45 * fine
  dark = np.broadcast_to(np.asarray(dark_rgb, np.float64), (*u.shape, 3))
  rgb = _blend(dark, base_rgb, grain) * (1.0 + tone)[:, :, None]

  edge_v = np.minimum(vf, 1.0 - vf)
  rgb *= (0.94 + 0.06 * _smoothstep(seam_w, seam_w * 3.2, edge_v))[:, :, None]
  mask = 1.0 - _smoothstep(0.0, seam_w, edge_v)
  if butt_joints:
    uf = (us * 2.0) % 1.0
    mask = np.maximum(
        mask, 1.0 - _smoothstep(0.0, seam_w * 0.28, np.minimum(uf, 1.0 - uf))
    )
  return _blend(rgb, seam_rgb, mask)


def _seg_dist(
    dx: np.ndarray,
    dy: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
) -> np.ndarray:
  """Returns the Euclidean distance from `(dx, dy)` to segment `p0`-`p1`."""
  vx, vy = p1[0] - p0[0], p1[1] - p0[1]
  t = np.clip(
      ((dx - p0[0]) * vx + (dy - p0[1]) * vy) / max(1e-12, vx * vx + vy * vy),
      0.0,
      1.0,
  )
  return np.hypot(dx - (p0[0] + t * vx), dy - (p0[1] + t * vy))


def _snowflake_mask(
    u: np.ndarray,
    v: np.ndarray,
    cu: float,
    cv: float,
    radius: float,
    thickness: float,
) -> np.ndarray:
  """Returns an antialiased 6-point snowflake mask symmetric around `u = cu`."""
  dx = (u - cu + 0.5) % 1.0 - 0.5
  dy = v - cv
  dist = np.full_like(dx, 1.0)
  for k in range(6):
    # Start at pi/2 so the 6-fold motif is strictly even under dx -> -dx.
    ang = 0.5 * math.pi + k * (math.pi / 3.0)
    ca, sa = math.cos(ang), math.sin(ang)
    dist = np.minimum(
        dist, _seg_dist(dx, dy, (0.0, 0.0), (radius * ca, radius * sa))
    )
    bx, by, blen = 0.58 * radius * ca, 0.58 * radius * sa, 0.30 * radius
    for sgn in (-1.0, 1.0):
      ba = ang + sgn * (math.pi / 4.0)
      tip = (bx + blen * math.cos(ba), by + blen * math.sin(ba))
      dist = np.minimum(dist, _seg_dist(dx, dy, (bx, by), tip))
  return 1.0 - _smoothstep(thickness * 0.65, thickness * 1.35, dist)


def _crimson_wrap_tex(size: int = 256) -> np.ndarray:
  """Builds a u-symmetric crimson wrapping paper with solid crimson at v=0."""
  u, v = _uv_grid(size)
  # Keep v in [0, 0.12] and [0.88, 1.0] pure crimson so the box bottom (v=0)
  # stays clean and unstretched.
  flakes = np.maximum(
      _snowflake_mask(u, v, 0.5, 0.30, 0.145, 0.011),
      _snowflake_mask(u, v, 0.0, 0.73, 0.130, 0.010),
  )
  stars = np.zeros_like(u)
  for cu, cv in ((0.0, 0.30), (0.5, 0.73)):
    dx = np.abs((u - cu + 0.5) % 1.0 - 0.5) / 0.055
    dy = np.abs(v - cv) / 0.055
    stars = np.maximum(
        stars, 1.0 - _smoothstep(0.86, 1.06, np.sqrt(dx) + np.sqrt(dy))
    )
  for du, dv in ((0.25, 0.515), (0.75, 0.515), (0.25, 0.19), (0.75, 0.19)):
    d = np.hypot((u - du + 0.5) % 1.0 - 0.5, v - dv)
    stars = np.maximum(stars, 0.85 * (1.0 - _smoothstep(0.012, 0.022, d)))
  rgb = np.broadcast_to(np.array([0.64, 0.10, 0.13]), (*u.shape, 3)).copy()
  rgb = _blend(rgb, (0.84, 0.72, 0.44), np.clip(stars, 0.0, 1.0) * 0.82)
  return _blend(rgb, (0.86, 0.81, 0.70), np.clip(flakes, 0.0, 1.0) * 0.80)


def _ribbon_tex(
    base_rgb: _Rgb, trim_rgb: _Rgb, pipe_rgb: _Rgb, trim_hi: float = 0.14
) -> np.ndarray:
  """Builds a satin gift-ribbon texture with woven border stripes along v."""
  u, v = _uv_grid(128)
  tau = 2.0 * math.pi
  sheen = (0.95 + 0.05 * np.sin(tau * (2.0 * u + v))) * (
      0.98 + 0.02 * np.sin(tau * 32.0 * v)
  )
  rgb = np.asarray(base_rgb, np.float64)[None, None, :] * sheen[:, :, None]
  ev = np.minimum(v, 1.0 - v)
  m_trim = _smoothstep(0.055, 0.070, ev) * (
      1.0 - _smoothstep(trim_hi - 0.012, trim_hi, ev)
  )
  p0 = trim_hi + 0.012
  m_pipe = _smoothstep(p0, p0 + 0.012, ev) * (
      1.0 - _smoothstep(p0 + 0.036, p0 + 0.048, ev)
  )
  dash = _smoothstep(0.40, 0.65, 0.5 + 0.5 * np.sin(tau * 8.0 * u))
  m_mid = 0.35 * dash * (1.0 - _smoothstep(0.014, 0.026, np.abs(v - 0.5)))
  rgb = _blend(rgb, trim_rgb, m_trim)
  rgb = _blend(rgb, pipe_rgb, m_pipe)
  return _blend(rgb, trim_rgb, m_mid)


def _plaid_tex(size: int = 256) -> np.ndarray:
  """Builds a classic festive green, crimson, and gold tartan plaid."""
  u, v = _uv_grid(size)

  def _band(c: np.ndarray, center: float, hw: float) -> np.ndarray:
    d = np.abs((c - center + 0.5) % 1.0 - 0.5)
    return 1.0 - _smoothstep(hw - 0.008, hw + 0.008, d)

  rgb = np.broadcast_to(np.array([0.11, 0.34, 0.20]), (*u.shape, 3)).copy()
  for axis in (u, v):
    rgb = _blend(rgb, (0.62, 0.12, 0.14), 0.55 * _band(axis, 0.5, 0.18))
    rgb = _blend(rgb, (0.08, 0.14, 0.22), 0.50 * _band(axis, 0.0, 0.09))
    mg = 0.78 * np.maximum(_band(axis, 0.5, 0.018), _band(axis, 0.25, 0.012))
    rgb = _blend(rgb, (0.84, 0.68, 0.28), mg)
  return rgb


def _stripe_tex(size: int = 128) -> np.ndarray:
  """Builds a soft warm-ivory and holly-red diagonal stripe texture."""
  u, v = _uv_grid(size)
  s = (3.0 * (u + v)) % 1.0
  rgb = np.broadcast_to(np.array([0.78, 0.74, 0.67]), (*u.shape, 3)).copy()
  mr = _smoothstep(0.08, 0.11, s) * (1.0 - _smoothstep(0.42, 0.45, s))
  mg = _smoothstep(0.68, 0.70, s) * (1.0 - _smoothstep(0.75, 0.77, s))
  return _blend(_blend(rgb, (0.64, 0.12, 0.14), mr), (0.78, 0.62, 0.26), mg)


def _rug_tex(size: int = 256) -> np.ndarray:
  """Builds a cozy deep-evergreen and burgundy woven rug with cream border."""
  u, v = _uv_grid(size)
  e = np.minimum(np.minimum(u, 1.0 - u), np.minimum(v, 1.0 - v))
  tau = 2.0 * math.pi
  weave = 0.96 + 0.04 * np.sin(tau * 48.0 * u) * np.sin(tau * 48.0 * v)
  d1 = np.abs(((u * 6.0 + v * 6.0) % 1.0) - 0.5)
  d2 = np.abs(((u * 6.0 - v * 6.0) % 1.0) - 0.5)
  lat = (
      0.20
      * _smoothstep(0.14, 0.16, e)
      * np.maximum(
          1.0 - _smoothstep(0.015, 0.035, d1),
          1.0 - _smoothstep(0.015, 0.035, d2),
      )
  )
  mb = _smoothstep(0.02, 0.03, e) * (1.0 - _smoothstep(0.105, 0.115, e))
  mc = np.maximum(
      _smoothstep(0.115, 0.122, e) * (1.0 - _smoothstep(0.135, 0.142, e)),
      _smoothstep(0.012, 0.018, e) * (1.0 - _smoothstep(0.026, 0.032, e)),
  )
  rgb = np.broadcast_to(np.array([0.13, 0.26, 0.19]), (*u.shape, 3)).copy()
  rgb = _blend(rgb, (0.68, 0.53, 0.24), lat)
  rgb = _blend(rgb, (0.48, 0.12, 0.14), mb)
  return _blend(rgb, (0.74, 0.68, 0.56), mc) * weave[:, :, None]


def _wainscot_tex(size: int = 256) -> np.ndarray:
  """Builds warm painted-cream vertical beadboard wainscoting."""
  u, _ = _uv_grid(size)
  uf = (u * 10.0) % 1.0
  shade = 0.96 + 0.04 * np.sin(math.pi * uf)
  rgb = np.array([0.76, 0.70, 0.60])[None, None, :] * shade[:, :, None]
  mg = 1.0 - _smoothstep(0.0, 0.045, np.minimum(uf, 1.0 - uf))
  return _blend(rgb, (0.54, 0.47, 0.39), mg)


@functools.cache
def _cached_textures() -> tuple[tuple[str, int, int, bytes], ...]:
  """Returns `(tex_name, width, height, raw_rgb)`."""
  floor = _wood_planks_tex(
      512,
      8,
      (0.53, 0.37, 0.24),
      (0.41, 0.28, 0.18),
      (0.21, 0.14, 0.09),
      tone_spread=0.08,
      seam_w=0.032,
      butt_joints=True,
      seed=1225,
  )
  # Rotate oak staves 90 deg so they run lengthwise along the bench Y axis.
  oak = np.swapaxes(
      _wood_planks_tex(
          512,
          10,
          (0.68, 0.53, 0.37),
          (0.58, 0.44, 0.30),
          (0.40, 0.29, 0.19),
          tone_spread=0.05,
          seam_w=0.020,
          butt_joints=False,
          seed=2026,
      ),
      0,
      1,
  )
  images: dict[str, np.ndarray] = {
      'bt_floor_tex': floor,
      'bt_hol_oak_tex': oak,
      'bt_hol_wrap_red_tex': _crimson_wrap_tex(256),
      'bt_hol_rib_gold_tex': _ribbon_tex(
          (0.78, 0.59, 0.19), (0.85, 0.77, 0.50), (0.56, 0.15, 0.13), 0.145
      ),
      'bt_hol_rib_em_tex': _ribbon_tex(
          (0.14, 0.52, 0.30), (0.88, 0.78, 0.44), (0.07, 0.28, 0.16), 0.160
      ),
      'bt_hol_plaid_tex': _plaid_tex(256),
      'bt_hol_stripe_tex': _stripe_tex(128),
      'bt_hol_rug_tex': _rug_tex(256),
      'bt_hol_wainscot_tex': _wainscot_tex(256),
  }
  entries: list[tuple[str, int, int, bytes]] = []
  for tex_name, _ in _TEXTURE_FILES:
    arr = _to_u8(images[tex_name])
    h, w, _ = arr.shape
    entries.append((tex_name, w, h, arr.tobytes()))
  return tuple(entries)


def embed_spec_textures(spec: mujoco.MjSpec) -> None:
  """Inlines procedural RGB bytes into `spec` so `spec.assets` stays empty.

  Keeping `spec.assets` empty avoids mixed asset-dict warnings when attaching
  file-backed robot specs and keeps textures embedded under
  `mjPASSTHROUGH_TEXTURES` (used by the interactive viewer).

  Args:
    spec: Holiday scene `MjSpec` whose 2D textures are populated in place.
  """
  for tex_name, w, h, raw in _cached_textures():
    tex = spec.texture(tex_name)
    if tex is None:
      raise ValueError(f'Missing holiday texture {tex_name!r} in spec.')
    tex.file = ''
    tex.width = w
    tex.height = h
    tex.nchannel = 3
    tex.data = raw


def box_texcoord(
    cfg: cfg_mod.BoxTapingConfig, mesh: box_mod.BoxMesh
) -> np.ndarray:
  """Returns isometric per-vertex UVs for all box walls and flaps.

  Using `u = (x + y) / tile` maps all four vertical walls at unit scale, and
  choosing `tile = (hl + hw) / 3` places the two mirror corners at `u = +-3`
  so a u-symmetric texture wraps without a seam. Bottom vertices share `v = 0`,
  which falls on a solid-crimson band of `bt_holiday_wrap_red.png`.

  Args:
    cfg: Box taping configuration providing box and flap dimensions.
    mesh: Procedural box mesh whose vertices are parameterized.

  Returns:
    Array of shape `(mesh.nvert, 2)` containing per-vertex `(u, v)` coordinates.
  """
  tile = max(1e-4, 0.5 * (cfg.box_l + cfg.box_w) / 3.0)
  pts = mesh.points_local_rest
  uv = np.empty((mesh.nvert, 2), dtype=np.float64)
  uv[:, 0] = (pts[:, 0] + pts[:, 1]) / tile
  uv[:, 1] = np.maximum(0.0, pts[:, 2]) / tile
  for hids, all_ids, flen in (
      (mesh.maj_neg_hinge, mesh.maj_neg_all, cfg.maj_flap_len),
      (mesh.maj_pos_hinge, mesh.maj_pos_all, cfg.maj_flap_len),
      (mesh.min_neg_hinge, mesh.min_neg_all, cfg.min_flap_len),
      (mesh.min_pos_hinge, mesh.min_pos_all, cfg.min_flap_len),
  ):
    ncol = len(hids)
    nrows = len(all_ids) // ncol
    for ri in range(1, nrows):
      s = flen * float(ri) / float(nrows - 1)
      for ci, hid in enumerate(hids):
        hx, hy, hz = pts[hid]
        uv[all_ids[ri * ncol + ci]] = ((hx + hy) / tile, (hz + s) / tile)
  return uv


def tape_texcoord(sp: cfg_mod.StripSpec, mesh: tape_mod.TapeMesh) -> np.ndarray:
  """Returns isometric `(arclength, across-width)` UVs for one tape strip."""
  uv = np.empty((mesh.nvert, 2), dtype=np.float64)
  width = max(1e-4, sp.width)
  denom_y = float(max(1, mesh.ny - 1))
  for ix in range(mesh.nx):
    s = sp.length if ix == mesh.nx - 1 else min(sp.length, ix * sp.dx)
    for iy in range(mesh.ny):
      uv[mesh.idx(ix, iy)] = (s / width, float(iy) / denom_y)
  return uv


def _geom(
    name: str,
    gtype: str,
    pos: _Vec3,
    size: str,
    mat: str,
    *,
    euler: str = '',
    shadow: bool = False,
) -> str:
  """Formats a static, non-colliding, zero-mass visual `<geom>` element."""
  eu = f' euler="{euler}"' if euler else ''
  vis = _VIS if shadow else _VIS_NS
  return (
      f'<geom name="{name}" type="{gtype}"'
      f' pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}"{eu}'
      f' size="{size}" material="{mat}" {vis}/>'
  )


def _box(
    name: str, pos: _Vec3, half: _Vec3, mat: str, *, shadow: bool = False
) -> str:
  sz = f'{half[0]:.4f} {half[1]:.4f} {half[2]:.4f}'
  return _geom(name, 'box', pos, sz, mat, shadow=shadow)


def _cap(name: str, a: _Vec3, b: _Vec3, r: float, mat: str) -> str:
  ft = f'{a[0]:.4f} {a[1]:.4f} {a[2]:.4f} {b[0]:.4f} {b[1]:.4f} {b[2]:.4f}'
  return (
      f'<geom name="{name}" type="capsule" fromto="{ft}"'
      f' size="{r:.4f}" material="{mat}" {_VIS_NS}/>'
  )


def _mesh_xml(
    name: str, verts: list[_Vec3], faces: list[tuple[int, int, int]]
) -> str:
  vs = ' '.join(f'{x:.4f} {y:.4f} {z:.4f}' for x, y, z in verts)
  fs = ' '.join(f'{a} {b} {c}' for a, b, c in faces)
  return f'<mesh name="{name}" vertex="{vs}" face="{fs}"/>'


def _tier_mesh_xml(
    name: str,
    tier: tuple[float, float, float, float, int, float],
    scale: float,
) -> str:
  """Returns a closed, outward-wound scalloped evergreen tier `<mesh>`."""
  _, h, r_out, r_top, n_lobes, droop = tier
  n = 2 * n_lobes
  rm = 0.56 * r_out + 0.44 * r_top
  verts: list[_Vec3] = []
  for ring in range(3):
    for i in range(n):
      ang = 2.0 * math.pi * i / n
      tip = i % 2 == 0
      if ring == 0:
        r = r_out if tip else 0.82 * r_out
        z = -droop if tip else 0.45 * droop
      elif ring == 1:
        r = rm * (1.03 if tip else 0.91)
        z = 0.46 * h - (0.25 * droop if tip else 0.0)
      else:
        r, z = r_top, h
      verts.append(
          (r * scale * math.cos(ang), r * scale * math.sin(ang), z * scale)
      )
  bot_c, top_c = 3 * n, 3 * n + 1
  verts.extend([(0.0, 0.0, 0.04 * h * scale), (0.0, 0.0, (h + 0.008) * scale)])
  faces: list[tuple[int, int, int]] = []
  for i in range(n):
    j = (i + 1) % n
    faces.extend([
        (i, j, n + j),
        (i, n + j, n + i),
        (n + i, n + j, 2 * n + j),
        (n + i, 2 * n + j, 2 * n + i),
        (bot_c, j, i),
        (top_c, 2 * n + i, 2 * n + j),
    ])
  return _mesh_xml(name, verts, faces)


def _star_mesh_xml(name: str, scale: float) -> str:
  """Returns a closed 3D faceted 5-pointed star `<mesh>` in the YZ plane."""
  verts: list[_Vec3] = []
  for i in range(10):
    ang = 0.5 * math.pi + i * (math.pi / 5.0)
    r = (0.088 if i % 2 == 0 else 0.039) * scale
    verts.append((0.0, r * math.cos(ang), r * math.sin(ang)))
  verts.extend([(0.028 * scale, 0.0, 0.0), (-0.028 * scale, 0.0, 0.0)])
  faces: list[tuple[int, int, int]] = []
  for i in range(10):
    j = (i + 1) % 10
    faces.append((10, i, j))
    faces.append((11, j, i))
  return _mesh_xml(name, verts, faces)


def configure_visual(spec: mujoco.MjSpec) -> None:
  """Sets holiday visual defaults with balanced ambient lighting and shadows."""
  spec.visual.global_.offwidth = 1280
  spec.visual.global_.offheight = 960
  spec.visual.quality.shadowsize = 4096
  spec.visual.quality.offsamples = 4
  spec.visual.headlight.ambient = [0.22, 0.21, 0.23]
  spec.visual.headlight.diffuse = [0.16, 0.15, 0.14]
  spec.visual.headlight.specular = [0.03, 0.03, 0.03]
  spec.visual.map.force = 0.015
  spec.visual.map.znear = 0.02
  spec.visual.map.zfar = 20.0
  spec.visual.map.shadowclip = 2.8


def assets_xml() -> str:
  """Returns holiday textures, materials, and decorative mesh XML."""
  lines = [
      '<texture name="bt_skybox" type="skybox" builtin="gradient"'
      ' rgb1="0.12 0.20 0.36" rgb2="0.30 0.41 0.57" mark="random"'
      ' markrgb="0.92 0.94 0.98" random="0.0014" width="512" height="512"/>'
  ]
  for tex_name, fn in _TEXTURE_FILES:
    lines.append(f'<texture name="{tex_name}" type="2d" file="{fn}"/>')
  for name, tex, extra in _TEX_MATERIALS:
    rgba = '' if 'rgba=' in extra else ' rgba="1 1 1 1"'
    lines.append(f'<material name="{name}" texture="{tex}" {extra}{rgba}/>')
  for name, rgba, spec, shin, rough, extra in _SOLID_MATERIALS:
    ex = f' {extra}' if extra else ''
    lines.append(
        f'<material name="{name}" rgba="{rgba}" specular="{spec:.2f}"'
        f' shininess="{shin:.2f}" roughness="{rough:.2f}"{ex}/>'
    )
  for tag, scale in (('main', 1.0), ('mini', 0.74)):
    for ti, tier in enumerate(_TREE_TIERS):
      lines.append(_tier_mesh_xml(f'bt_hol_tier_{tag}_{ti}', tier, scale))
    lines.append(_star_mesh_xml(f'bt_hol_star_{tag}', scale))
  return '\n'.join(lines)


def add_lights(spec: mujoco.MjSpec) -> None:
  """Adds warm golden key, cool winter-blue fill, and cozy accent glows."""
  spec.worldbody.add_light(
      name='bt_key',
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
      pos=[1.35, -0.65, 3.20],
      dir=[-0.28, 0.28, -0.92],
      diffuse=[0.68, 0.59, 0.46],
      ambient=[0.06, 0.05, 0.05],
      specular=[0.20, 0.17, 0.12],
      castshadow=True,
  )
  spec.worldbody.add_light(
      name='bt_fill',
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
      pos=[-1.4, 1.2, 2.4],
      dir=[0.48, -0.32, -0.82],
      diffuse=[0.24, 0.31, 0.43],
      specular=[0.05, 0.06, 0.09],
      castshadow=False,
  )
  spec.worldbody.add_light(
      name='bt_bounce',
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
      pos=[2.0, 1.4, 1.1],
      dir=[-0.65, -0.55, -0.08],
      diffuse=[0.26, 0.23, 0.19],
      specular=[0.03, 0.03, 0.02],
      castshadow=False,
  )
  spec.worldbody.add_light(
      name='bt_hol_tree_glow',
      type=mujoco.mjtLightType.mjLIGHT_POINT,
      pos=[-0.25, -0.78, 0.85],
      diffuse=[0.38, 0.26, 0.12],
      specular=[0.06, 0.04, 0.02],
      attenuation=[0.6, 0.9, 0.7],
      castshadow=False,
  )
  spec.worldbody.add_light(
      name='bt_hol_lantern_glow',
      type=mujoco.mjtLightType.mjLIGHT_POINT,
      pos=[0.78, 1.56, 0.72],
      diffuse=[0.28, 0.19, 0.08],
      specular=[0.04, 0.03, 0.01],
      attenuation=[0.7, 1.0, 0.8],
      castshadow=False,
  )


def _bow_xml(
    name: str, pos: _Vec3, yaw: float, scale: float, *, tails: bool = False
) -> list[str]:
  """Builds a two-loop crimson ribbon bow facing local +X."""
  s = scale
  out = [
      (
          f'<frame pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}"'
          f' euler="0 0 {yaw:.4f}">'
      ),
      _geom(
          f'{name}_l',
          'ellipsoid',
          (0.0, -0.92 * s, 0.0),
          f'{0.36 * s:.4f} {s:.4f} {0.54 * s:.4f}',
          'bt_hol_rib_red',
          euler='0.24 0 0',
      ),
      _geom(
          f'{name}_r',
          'ellipsoid',
          (0.0, 0.92 * s, 0.0),
          f'{0.36 * s:.4f} {s:.4f} {0.54 * s:.4f}',
          'bt_hol_rib_red',
          euler='-0.24 0 0',
      ),
      _geom(
          f'{name}_k',
          'sphere',
          (0.10 * s, 0.0, 0.0),
          f'{0.44 * s:.4f}',
          'bt_hol_rib_red',
      ),
  ]
  if tails:
    for tag, sgn in (('tl', -1.0), ('tr', 1.0)):
      out.append(
          _geom(
              f'{name}_{tag}',
              'box',
              (0.0, sgn * 0.48 * s, -1.25 * s),
              f'{0.10 * s:.4f} {0.26 * s:.4f} {1.05 * s:.4f}',
              'bt_hol_rib_red',
              euler=f'{sgn * 0.28:.3f} 0 0',
          )
      )
  out.append('</frame>')
  return out


def _tree_xml(
    prefix: str, tag: str, cx: float, cy: float, s: float, star_yaw: float
) -> list[str]:
  """Builds a stylized multi-tier spruce tree with pot, baubles, and lights."""
  zp, ph = 0.006, 0.23 * s
  out = [
      _geom(
          f'{prefix}_skirt_trim',
          'cylinder',
          (cx, cy, 0.002),
          f'{0.46 * s:.4f} 0.0020',
          'bt_hol_cream',
      ),
      _geom(
          f'{prefix}_skirt',
          'cylinder',
          (cx, cy, 0.003),
          f'{0.415 * s:.4f} 0.0030',
          'bt_hol_skirt',
      ),
      _geom(
          f'{prefix}_pot',
          'cylinder',
          (cx, cy, zp + 0.5 * ph),
          f'{0.14 * s:.4f} {0.5 * ph:.4f}',
          'bt_hol_pot',
          shadow=True,
      ),
      _geom(
          f'{prefix}_pot_band',
          'cylinder',
          (cx, cy, zp + 0.42 * ph),
          f'{0.145 * s:.4f} {0.012 * s:.4f}',
          'bt_hol_brass',
          shadow=True,
      ),
      _geom(
          f'{prefix}_pot_rim',
          'cylinder',
          (cx, cy, zp + ph + 0.016 * s),
          f'{0.158 * s:.4f} {0.018 * s:.4f}',
          'bt_hol_pot',
          shadow=True,
      ),
      _geom(
          f'{prefix}_trunk',
          'cylinder',
          (cx, cy, zp + 0.78 * s),
          f'{0.042 * s:.4f} {0.55 * s:.4f}',
          'bt_hol_bark',
          shadow=True,
      ),
  ]
  baubles = (
      'bt_hol_bauble_red',
      'bt_hol_bauble_gold',
      'bt_hol_bauble_ivory',
      'bt_hol_bauble_gold',
      'bt_hol_bauble_red',
      'bt_hol_bauble_ice',
  )
  bi, li = 0, 0
  for ti, (z_base, h, r_out, r_top, n_lobes, droop) in enumerate(_TREE_TIERS):
    yaw = 0.27 * ti
    mat = 'bt_hol_pine_dark' if ti % 2 == 0 else 'bt_hol_pine_mid'
    out.append(
        f'<geom name="{prefix}_tier_{ti}" type="mesh"'
        f' mesh="bt_hol_tier_{tag}_{ti}"'
        f' pos="{cx:.4f} {cy:.4f} {z_base * s:.4f}"'
        f' euler="0 0 {yaw:.4f}" material="{mat}" {_VIS}/>'
    )
    # Seat glossy baubles directly on alternating bough tips (no floating).
    n_baub = max(4, (n_lobes + 1) // 2) if ti < 5 else 0
    for k in range(n_baub):
      ang = yaw + 2.0 * math.pi * ((2 * k + (ti % 2)) % n_lobes) / n_lobes
      frac = 0.14 if k % 2 == 0 else 0.28
      rs = ((1.0 - frac) * r_out + frac * r_top) * 0.96 * s
      bz = (z_base + frac * h - (1.0 - frac) * 0.8 * droop) * s
      bp = (cx + rs * math.cos(ang), cy + rs * math.sin(ang), bz)
      out.append(
          _geom(
              f'{prefix}_bauble_{bi}',
              'sphere',
              bp,
              f'{(0.028 - 0.002 * ti) * s:.4f}',
              baubles[bi % len(baubles)],
          )
      )
      bi += 1
    n_lights = max(5, 11 - ti)
    for k in range(n_lights):
      ang = yaw + 0.45 + 2.0 * math.pi * k / n_lights
      frac = 0.18 + 0.46 * (k / float(n_lights))
      rs = ((1.0 - frac) * r_out * 0.95 + frac * r_top) * s
      lp = (
          cx + rs * math.cos(ang),
          cy + rs * math.sin(ang),
          (z_base + frac * h) * s,
      )
      out.append(
          _geom(
              f'{prefix}_light_{li}',
              'sphere',
              lp,
              f'{0.014 * s:.4f}',
              'bt_hol_light',
          )
      )
      li += 1
  out.extend([
      _geom(
          f'{prefix}_star_stem',
          'cylinder',
          (cx, cy, 1.455 * s),
          f'{0.010 * s:.4f} {0.030 * s:.4f}',
          'bt_hol_brass',
      ),
      (
          f'<geom name="{prefix}_star" type="mesh" mesh="bt_hol_star_{tag}"'
          f' pos="{cx:.4f} {cy:.4f} {1.505 * s:.4f}"'
          f' euler="0 0 {star_yaw:.4f}" material="bt_hol_star" {_VIS_NS}/>'
      ),
  ])
  return out


def _gift_xml(
    name: str,
    pos: _Vec3,
    size: _Vec3,
    yaw: float,
    box_mat: str,
    rib_mat: str,
    with_bow: bool,
) -> list[str]:
  """Builds a wrapped gift box with lid, crossed ribbons, and optional bow."""
  sx, sy, sz = size
  hx, hy = 0.5 * sx, 0.5 * sy
  lh = max(0.022, min(0.040, 0.22 * sz))
  bh = sz - lh
  rw = max(0.010, min(0.020, 0.10 * min(sx, sy)))
  lz = bh + 0.5 * lh
  out = [
      (
          f'<frame pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}"'
          f' euler="0 0 {yaw:.4f}">'
      ),
      _box(
          f'{name}_body',
          (0, 0, 0.5 * bh),
          (hx, hy, 0.5 * bh),
          box_mat,
          shadow=True,
      ),
      _box(
          f'{name}_lid',
          (0, 0, lz),
          (hx + 0.0055, hy + 0.0055, 0.5 * lh),
          box_mat,
          shadow=True,
      ),
      # Stagger ribbon offsets to prevent floor and top-crossing z-fighting.
      _box(
          f'{name}_rbx',
          (0, 0, 0.5 * bh + 0.0005),
          (hx + 0.0018, rw, 0.5 * bh - 0.0005),
          rib_mat,
      ),
      _box(
          f'{name}_rby',
          (0, 0, 0.5 * bh + 0.0005),
          (rw, hy + 0.0018, 0.5 * bh - 0.0005),
          rib_mat,
      ),
      _box(
          f'{name}_rlx',
          (0, 0, lz + 0.0010),
          (hx + 0.0072, rw, 0.5 * lh + 0.0010),
          rib_mat,
      ),
      _box(
          f'{name}_rly',
          (0, 0, lz + 0.0018),
          (rw, hy + 0.0072, 0.5 * lh + 0.0018),
          rib_mat,
      ),
  ]
  if with_bow:
    zb = sz + 0.0036
    lr = max(0.022, min(0.038, 0.18 * min(sx, sy)))
    for k in range(4):
      ang = k * 0.5 * math.pi + 0.35
      bp = (
          0.72 * lr * math.cos(ang),
          0.72 * lr * math.sin(ang),
          zb + 0.38 * lr,
      )
      out.append(
          _geom(
              f'{name}_bow_{k}',
              'ellipsoid',
              bp,
              f'{lr:.4f} {0.42 * lr:.4f} {0.28 * lr:.4f}',
              rib_mat,
              euler=f'0 -0.35 {ang:.4f}',
          )
      )
    out.append(
        _geom(
            f'{name}_knot',
            'sphere',
            (0, 0, zb + 0.32 * lr),
            f'{0.36 * lr:.4f}',
            rib_mat,
        )
    )
  out.append('</frame>')
  return out


def _lantern_xml(name: str, pos: _Vec3, yaw: float) -> list[str]:
  """Builds a small bronze-and-brass holiday lantern with a glowing candle."""
  out = [
      (
          f'<frame pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}"'
          f' euler="0 0 {yaw:.4f}">'
      ),
      _box(
          f'{name}_base',
          (0, 0, 0.012),
          (0.068, 0.068, 0.012),
          'bt_hol_bronze',
          shadow=True,
      ),
      _box(
          f'{name}_trim',
          (0, 0, 0.028),
          (0.060, 0.060, 0.005),
          'bt_hol_brass',
          shadow=True,
      ),
      _geom(
          f'{name}_candle',
          'cylinder',
          (0, 0, 0.088),
          '0.026 0.055',
          'bt_hol_candle',
      ),
      _geom(
          f'{name}_flame',
          'ellipsoid',
          (0, 0, 0.158),
          '0.011 0.011 0.020',
          'bt_hol_light',
      ),
      _box(
          f'{name}_cap0',
          (0, 0, 0.215),
          (0.072, 0.072, 0.010),
          'bt_hol_bronze',
          shadow=True,
      ),
      _box(
          f'{name}_cap1',
          (0, 0, 0.236),
          (0.048, 0.048, 0.012),
          'bt_hol_bronze',
          shadow=True,
      ),
      _geom(f'{name}_finial', 'sphere', (0, 0, 0.262), '0.016', 'bt_hol_brass'),
  ]
  for pi, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
    out.append(
        _geom(
            f'{name}_post_{pi}',
            'cylinder',
            (sx * 0.054, sy * 0.054, 0.118),
            '0.0055 0.088',
            'bt_hol_bronze',
            shadow=True,
        )
    )
  out.append('</frame>')
  return out


def _crate_xml(cx: float, cy: float, h: float, yaw: float) -> list[str]:
  """Builds a framed wooden workshop crate with timber corner trim."""
  hx, hy = 0.24, 0.18
  out = [
      f'<frame pos="{cx:.4f} {cy:.4f} 0" euler="0 0 {yaw:.4f}">',
      _box(
          'bt_hol_crate',
          (0, 0, 0.5 * h),
          (hx, hy, 0.5 * h),
          'bt_hol_crate',
          shadow=True,
      ),
      _box(
          'bt_hol_crate_bot',
          (0, 0, 0.018),
          (hx + 0.008, hy + 0.008, 0.017),
          'bt_hol_timber',
      ),
      _box(
          'bt_hol_crate_top',
          (0, 0, h - 0.018),
          (hx + 0.008, hy + 0.008, 0.017),
          'bt_hol_timber',
      ),
  ]
  for ci, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
    out.append(
        _box(
            f'bt_hol_crate_c{ci}',
            (sx * (hx - 0.006), sy * (hy - 0.006), 0.5 * h),
            (0.015, 0.015, 0.5 * h - 0.001),
            'bt_hol_timber',
        )
    )
  out.append('</frame>')
  return out


def _swag_xml(
    prefix: str,
    p0: tuple[float, float],
    p1: tuple[float, float],
    out_dir: tuple[float, float],
    *,
    z_top: float,
    sag: float,
    n_swags: int,
    radius: float,
    light_r: float,
    pine: bool,
) -> list[str]:
  """Builds draped pine-garland or fairy-light string swags."""
  out: list[str] = []
  segs = 6
  ox, oy = out_dir
  bow_yaw = math.atan2(oy, ox)
  for si in range(n_swags):
    pts: list[_Vec3] = []
    for k in range(segs + 1):
      f = k / float(segs)
      t = (si + f) / float(n_swags)
      pts.append((
          p0[0] + (p1[0] - p0[0]) * t,
          p0[1] + (p1[1] - p0[1]) * t,
          z_top - sag * 4.0 * f * (1.0 - f),
      ))
    for k in range(segs):
      if pine:
        mat = 'bt_hol_pine_dark' if (si + k) % 2 == 0 else 'bt_hol_pine_mid'
        r_seg = radius * (1.12 if k % 2 == 0 else 0.90)
      else:
        mat, r_seg = 'bt_hol_wire', radius
      out.append(_cap(f'{prefix}_s{si}_{k}', pts[k], pts[k + 1], r_seg, mat))
      if k == 0:
        continue
      ax, ay, az = pts[k]
      if pine:
        tmat = 'bt_hol_pine_mid' if (si + k) % 2 == 0 else 'bt_hol_pine_dark'
        out.append(
            _geom(
                f'{prefix}_t{si}_{k}',
                'sphere',
                (ax, ay, az - 0.002),
                f'{radius * 1.28:.4f}',
                tmat,
            )
        )
        off = radius * 1.10
      else:
        off = radius + 0.35 * light_r
      dp = (ax + ox * off, ay + oy * off, az - (0.001 if pine else 0.008))
      if pine and k % 2 == 0:
        bmat = (
            'bt_hol_bauble_red' if (si + k) % 4 == 0 else 'bt_hol_bauble_gold'
        )
        out.append(
            _geom(
                f'{prefix}_b{si}_{k}',
                'sphere',
                dp,
                f'{light_r * 1.3:.4f}',
                bmat,
            )
        )
      else:
        out.append(
            _geom(
                f'{prefix}_l{si}_{k}',
                'sphere',
                dp,
                f'{light_r:.4f}',
                'bt_hol_light',
            )
        )
    if pine and si > 0:
      ax, ay, az = pts[0]
      bp = (ax + ox * (radius + 0.010), ay + oy * (radius + 0.010), az - 0.006)
      out.extend(_bow_xml(f'{prefix}_bow_{si}', bp, bow_yaw, 0.024, tails=True))
  return out


def _wreath_xml(x: float, y: float, z: float, radius: float) -> list[str]:
  """Builds a +X-facing evergreen wreath with berries, lights, and a bow."""
  out: list[str] = []
  n = 12
  decs = ('bt_hol_light', 'bt_hol_bauble_red', 'bt_hol_bauble_gold')
  for i in range(n):
    a0, a1 = 2.0 * math.pi * i / n, 2.0 * math.pi * (i + 1) / n
    p0 = (x, y + radius * math.cos(a0), z + radius * math.sin(a0))
    p1 = (x, y + radius * math.cos(a1), z + radius * math.sin(a1))
    mat = 'bt_hol_pine_dark' if i % 2 == 0 else 'bt_hol_pine_mid'
    tmat = 'bt_hol_pine_mid' if i % 2 == 0 else 'bt_hol_pine_dark'
    out.append(_cap(f'bt_hol_wreath_s{i}', p0, p1, 0.050, mat))
    out.append(_geom(f'bt_hol_wreath_t{i}', 'sphere', p0, '0.062', tmat))
    dmat = decs[i % 3]
    dr = '0.017' if dmat == 'bt_hol_light' else '0.022'
    out.append(
        _geom(
            f'bt_hol_wreath_d{i}', 'sphere', (x + 0.056, p0[1], p0[2]), dr, dmat
        )
    )
  out.extend(
      _bow_xml(
          'bt_hol_wreath_bow',
          (x + 0.062, y, z - radius),
          0.0,
          0.062,
          tails=True,
      )
  )
  return out


def _wall_run_xml(
    tag: str,
    center_xy: tuple[float, float],
    yaw: float,
    half_len: float,
    *,
    dz: float = 0.0,
    with_header: bool = False,
) -> list[str]:
  """Builds a wainscot wall run facing local +X with baseboard, sill, & snow."""
  wh, sz, pt = 0.78, 0.802 + dz, 1.95 + dz
  out = [
      (
          f'<frame pos="{center_xy[0]:.4f} {center_xy[1]:.4f} 0"'
          f' euler="0 0 {yaw:.4f}">'
      ),
      _box(
          f'bt_hol_wall_{tag}',
          (-0.05, 0, 0.5 * wh),
          (0.05, half_len, 0.5 * wh),
          'bt_hol_wainscot',
      ),
      _box(
          f'bt_hol_base_{tag}',
          (0.008, 0, 0.055),
          (0.010, half_len - 0.01, 0.055),
          'bt_hol_timber',
      ),
      _box(
          f'bt_hol_sill_{tag}',
          (-0.03, 0, sz),
          (0.085, half_len + 0.02, 0.022),
          'bt_hol_timber',
      ),
      _box(
          f'bt_hol_snow_{tag}',
          (-0.095, 0, sz + 0.034),
          (0.030, half_len, 0.014),
          'bt_hol_snow',
      ),
  ]
  if with_header:
    out.append(
        _box(
            f'bt_hol_hdr_{tag}',
            (-0.04, 0, pt),
            (0.06, half_len + 0.05, 0.055),
            'bt_hol_timber',
        )
    )
  out.append('</frame>')
  return out


def _workshop_backdrop_xml() -> list[str]:
  """Builds an enclosed low-wainscot, open-window workshop backdrop."""
  wx0, wx1, wy0, wy1 = -2.20, 3.90, -3.90, 2.80
  xc, xh = 0.5 * (wx0 + wx1), 0.5 * (wx1 - wx0)
  yc, yh = 0.5 * (wy0 + wy1), 0.5 * (wy1 - wy0)
  out: list[str] = []
  out.extend(_wall_run_xml('nx', (wx0, yc), 0.0, yh, with_header=True))
  out.extend(
      _wall_run_xml(
          'py', (xc, wy1), -0.5 * math.pi, xh, dz=0.001, with_header=True
      )
  )
  out.extend(_wall_run_xml('px', (wx1, yc), math.pi, yh))
  out.extend(_wall_run_xml('ny', (xc, wy0), 0.5 * math.pi, xh, dz=0.001))

  pz0, pt = 0.824, 1.95
  ph = 0.5 * (pt - pz0)
  pzc = pz0 + ph
  for i, py in enumerate((-2.60, -1.25, 0.10, 1.45, 2.80)):
    hw = 0.065 if py == 2.80 else 0.042
    out.append(
        _box(
            f'bt_hol_post_x_{i}',
            (wx0 - 0.035, py, pzc),
            (0.045, hw, ph),
            'bt_hol_timber',
        )
    )
  for i, px in enumerate((-0.85, 0.50, 1.85)):
    out.append(
        _box(
            f'bt_hol_post_y_{i}',
            (px, wy1 + 0.035, pzc),
            (0.042, 0.045, ph),
            'bt_hol_timber',
        )
    )

  out.extend(
      _swag_xml(
          'bt_hol_wstr_x',
          (wx0 + 0.02, -2.60),
          (wx0 + 0.02, 2.80),
          (1.0, 0.0),
          z_top=1.42,
          sag=0.22,
          n_swags=4,
          radius=0.006,
          light_r=0.022,
          pine=False,
      )
  )
  out.extend(
      _swag_xml(
          'bt_hol_wstr_y',
          (wx0, wy1 - 0.02),
          (1.85, wy1 - 0.02),
          (0.0, -1.0),
          z_top=1.42,
          sag=0.22,
          n_swags=3,
          radius=0.006,
          light_r=0.022,
          pine=False,
      )
  )
  out.extend(_wreath_xml(wx0 + 0.055, 0.10, 1.20, 0.24))
  return out


def props_xml(cfg: cfg_mod.BoxTapingConfig) -> str:
  """Returns static, non-colliding, zero-mass holiday workshop prop geoms."""
  x0, x1 = cfg.table_x_range
  y0, y1 = cfg.table_y_range
  cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
  hx, hy = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
  gar_z = cfg.table_top_z - 0.040 - 0.026
  star_yaw = math.radians(-28.0)

  out = [
      _box(
          'bt_hol_rug',
          (cx, cy, 0.002),
          (hx + 0.26, hy + 0.24, 0.002),
          'bt_hol_rug',
      )
  ]
  out.extend(
      _swag_xml(
          'bt_hol_gar_front',
          (x1 - 0.002, y0 + 0.06),
          (x1 - 0.002, y1 - 0.06),
          (1.0, 0.0),
          z_top=gar_z,
          sag=0.075,
          n_swags=3,
          radius=0.019,
          light_r=0.009,
          pine=True,
      )
  )
  out.extend(
      _swag_xml(
          'bt_hol_gar_left',
          (x0 + 0.06, y0 + 0.002),
          (x1 - 0.06, y0 + 0.002),
          (0.0, -1.0),
          z_top=gar_z,
          sag=0.065,
          n_swags=2,
          radius=0.019,
          light_r=0.009,
          pine=True,
      )
  )
  out.extend(_tree_xml('bt_hol_tree', 'main', -0.52, -0.74, 1.0, star_yaw))
  out.extend(_tree_xml('bt_hol_mini', 'mini', 0.32, 1.82, 0.74, star_yaw))
  out.extend(_crate_xml(0.94, 1.56, 0.28, -0.25))
  out.extend(_lantern_xml('bt_hol_lantern_l', (-0.98, -1.24, 0.0), -0.35))
  out.extend(_lantern_xml('bt_hol_lantern_r', (0.84, 1.59, 0.28), -0.25))
  for gift in _GIFTS:
    out.extend(_gift_xml(*gift))
  out.extend(_workshop_backdrop_xml())
  return '\n'.join(out)
