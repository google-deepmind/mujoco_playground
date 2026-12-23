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
"""Tape threading geometry and direct dim=2 tape flexcomp builder.

The tape `s=0` end is the free inner tail on the drum; `s=L` (`ix=nx-1`) is the
short leader past the bottom of the roller.
"""

import dataclasses
import math
from xml.sax import saxutils

from mujoco_playground.tasks.evaluation.mujoco.box_taping import config as cfg_mod
import numpy as np

# Gun-local tape path constants (x forward, z up; roller centered). Shared by
# tape_mesh and gun so the threaded sheet matches the dispenser path.
DRUM_CX = -0.078
DRUM_CZ = 0.070
DRUM_R_COL = 0.0480
DRUM_R_MID = 0.0498
ROLLER_R_COL = 0.0120
ROLLER_R_MID = 0.0144
ROLLER_END_DEG = 278.0
LEADER_LEN = 0.005
Y_HALF_CAPSULE = 0.026  # 52 mm flat > 48 mm tape; cheeks confine to +-27 mm.


@dataclasses.dataclass(frozen=True)
class ThreadGeom:
  """Nominal drum-tangent-roller-leader tape path coordinates."""

  ad: float  # Drum tangent-off angle in radians, CCW from +x.
  ar: float  # Roller tangent-on angle in [0, 2*pi).
  ar_end: float  # Roller tangent-off angle (> ar).
  ad_start_unwrapped: float  # > ad (wound CCW from ad is upstream).
  tan_len: float
  wrap_r_len: float
  wound_len: float
  leader_len: float
  total_len: float
  pd: tuple[float, float]
  pr: tuple[float, float]
  tan_dir: tuple[float, float]  # Forward unit vector along payout.
  drum_r_mid: float = DRUM_R_MID
  roller_r_mid: float = ROLLER_R_MID


def mid_radius_for_tape(
    r_col: float,
    rt: float,
    dx: float = 0.010,
    chord_clear: float = 0.00008,
) -> float:
  """Returns centerline radius keeping `dx` chord midpoints clear of `r_col`."""
  r = r_col + rt + chord_clear
  for _ in range(16):
    sag = r * (1.0 - math.cos(0.5 * dx / r))
    r = r_col + rt + sag + chord_clear
  return r


def compute_thread(
    total_len: float,
    *,
    rt: float | None = None,
    dx: float = 0.010,
) -> ThreadGeom:
  """Computes the nominal drum-tangent-roller-leader tape path geometry."""
  drum_r_mid = (
      DRUM_R_MID if rt is None else mid_radius_for_tape(DRUM_R_COL, rt, dx)
  )
  roller_r_mid = (
      ROLLER_R_MID if rt is None else mid_radius_for_tape(ROLLER_R_COL, rt, dx)
  )
  dx_c = 0.0 - DRUM_CX
  dz_c = 0.0 - DRUM_CZ
  d = math.hypot(dx_c, dz_c)
  base = math.atan2(dz_c, dx_c)
  da = math.acos((drum_r_mid + roller_r_mid) / d)
  ad = base + da
  ar = (ad + math.pi) % (2.0 * math.pi)
  pd = (
      DRUM_CX + drum_r_mid * math.cos(ad),
      DRUM_CZ + drum_r_mid * math.sin(ad),
  )
  pr = (roller_r_mid * math.cos(ar), roller_r_mid * math.sin(ar))
  tan_len = math.hypot(pr[0] - pd[0], pr[1] - pd[1])
  tan_dir = ((pr[0] - pd[0]) / tan_len, (pr[1] - pd[1]) / tan_len)
  ar_end = math.radians(ROLLER_END_DEG)
  if ar_end <= ar:
    ar_end += 2.0 * math.pi
  wrap_r = (ar_end - ar) * roller_r_mid
  wound = total_len - LEADER_LEN - wrap_r - tan_len
  if wound <= 0.01:
    raise ValueError(f'Tape too short for threading: wound={wound}')
  turns = wound / (2.0 * math.pi * drum_r_mid)
  if turns >= 0.92:
    raise ValueError(
        f'Tape wound {turns:.3f} turns; need <0.92 for no overlap.'
    )
  ad_start = ad + wound / drum_r_mid
  return ThreadGeom(
      ad=ad,
      ar=ar,
      ar_end=ar_end,
      ad_start_unwrapped=ad_start,
      tan_len=tan_len,
      wrap_r_len=wrap_r,
      wound_len=wound,
      leader_len=LEADER_LEN,
      total_len=total_len,
      pd=pd,
      pr=pr,
      tan_dir=tan_dir,
      drum_r_mid=drum_r_mid,
      roller_r_mid=roller_r_mid,
  )


def sample_xz_and_pos_normal(
    tg: ThreadGeom, s: float
) -> tuple[float, float, float, float]:
  """Returns (x, z, nx, nz) at arclength s from inner tail; n is backing/pos."""
  if s <= tg.wound_len:
    ang = tg.ad_start_unwrapped - s / tg.drum_r_mid
    ca, sa = math.cos(ang), math.sin(ang)
    return (DRUM_CX + tg.drum_r_mid * ca, DRUM_CZ + tg.drum_r_mid * sa, ca, sa)
  s2 = s - tg.wound_len
  if s2 <= tg.tan_len:
    # Positive normal for forward tangent: +90 deg from tan_dir (CCW).
    tx, tz = tg.tan_dir
    return (tg.pd[0] + tx * s2, tg.pd[1] + tz * s2, -tz, tx)
  s3 = s2 - tg.tan_len
  if s3 <= tg.wrap_r_len:
    ang = tg.ar + s3 / tg.roller_r_mid
    ca, sa = math.cos(ang), math.sin(ang)
    # Inward is positive/backing on the roller.
    return (tg.roller_r_mid * ca, tg.roller_r_mid * sa, -ca, -sa)
  s4 = s3 - tg.wrap_r_len
  ca, sa = math.cos(tg.ar_end), math.sin(tg.ar_end)
  tx, tz = -sa, ca  # CCW tangent.
  return (
      tg.roller_r_mid * ca + tx * s4,
      tg.roller_r_mid * sa + tz * s4,
      -ca,
      -sa,
  )


@dataclasses.dataclass(frozen=True)
class TapeMesh:
  """Direct-flex tape sheet vertices, triangles, and threading geometry."""

  points_gun: np.ndarray  # (nv, 3)
  points_world: np.ndarray
  triangles: np.ndarray  # (nt, 3)
  nx: int
  ny: int
  thread: ThreadGeom

  @property
  def nvert(self) -> int:
    return int(self.points_world.shape[0])

  def idx(self, ix: int, iy: int) -> int:
    return ix * self.ny + iy


def build_tape_mesh(
    sp: cfg_mod.StripSpec,
    *,
    tape_radius: float | None = None,
    scale_radii: bool = True,
) -> TapeMesh:
  """Builds unpinned direct tape at holstered gun qpos0 (with holster_yaw)."""
  rt = sp.radius if sp.radius is not None else tape_radius
  tg = compute_thread(sp.length, rt=(rt if scale_radii else None), dx=sp.dx)
  nx, ny = sp.nx, sp.ny
  y0 = -0.5 * sp.width
  ys = [y0 + iy * sp.dy for iy in range(ny)]
  pts: list[tuple[float, float, float]] = []
  row_pos_n: list[tuple[float, float]] = []
  for ix in range(nx):
    s = sp.length if ix == nx - 1 else min(sp.length, ix * sp.dx)
    xg, zg, pnx, pnz = sample_xz_and_pos_normal(tg, s)
    row_pos_n.append((pnx, pnz))
    for y in ys:
      pts.append((xg, y, zg))

  tris: list[tuple[int, int, int]] = []
  mid_band = (ny - 1) / 2.0
  for ix in range(nx - 1):
    for iy in range(ny - 1):
      a = ix * ny + iy
      b = (ix + 1) * ny + iy
      c = (ix + 1) * ny + iy + 1
      d = ix * ny + iy + 1
      flip = ((iy + 0.5) < mid_band) ^ (ix % 2 == 1)
      if flip:
        tris.extend([(a, b, d), (b, c, d)])
      else:
        tris.extend([(a, b, c), (a, c, d)])

  pts_gun = np.asarray(pts, dtype=np.float64)
  tri_arr = np.asarray(tris, dtype=np.int32)
  for ti in range(len(tri_arr)):
    a, b, c = tri_arr[ti]
    tn = np.cross(pts_gun[b] - pts_gun[a], pts_gun[c] - pts_gun[a])
    tn /= np.linalg.norm(tn)
    pnx, pnz = row_pos_n[int(min(a, b, c)) // ny]
    if tn[0] * pnx + tn[2] * pnz < 0.7:
      raise AssertionError(f'Tape winding mismatch ti={ti}')

  gx, gy, gz = sp.holster_pos
  cy, sy = math.cos(sp.holster_yaw), math.sin(sp.holster_yaw)
  pts_world = np.empty_like(pts_gun)
  pts_world[:, 0] = gx + cy * pts_gun[:, 0] - sy * pts_gun[:, 1]
  pts_world[:, 1] = gy + sy * pts_gun[:, 0] + cy * pts_gun[:, 1]
  pts_world[:, 2] = gz + pts_gun[:, 2]
  return TapeMesh(
      points_gun=pts_gun,
      points_world=pts_world,
      triangles=tri_arr,
      nx=nx,
      ny=ny,
      thread=tg,
  )


def build_tape_xml(
    cfg: cfg_mod.BoxTapingConfig,
    sp: cfg_mod.StripSpec,
    mesh: TapeMesh,
    *,
    ct: int,
    ca: int,
    texcoord: np.ndarray | None = None,
) -> str:
  """Serializes one direct dim=2 adhesive tape `<flexcomp>`."""
  pt_str = ' '.join(f'{float(v):.6f}' for v in mesh.points_world.reshape(-1))
  el_str = ' '.join(str(int(v)) for v in mesh.triangles.reshape(-1))
  tc_attr = ''
  if texcoord is not None:
    if texcoord.shape != (mesh.nvert, 2):
      raise ValueError(
          f'Expected texcoord shape {(mesh.nvert, 2)}, got {texcoord.shape}.'
      )
    tc_s = ' '.join(f'{float(v):.5f}' for v in texcoord.reshape(-1))
    tc_attr = f' texcoord="{tc_s}"'
  yb_attr = f' yield="0 {sp.yield_bend:.6g}"' if sp.yield_bend > 0.0 else ''
  rt = cfg.tape_radius if sp.radius is None else sp.radius
  mat = 'bt_tape_blue' if sp.color == 'blue' else 'bt_tape_mat'
  return (
      f'<flexcomp name={saxutils.quoteattr(f"{sp.name}_tape")} type="direct"'
      ' dim="2"'
      f' radius="{rt:.6g}" mass="{sp.mass:.6g}" flatskin="false"'
      f' material="{mat}" point="{pt_str}" element="{el_str}"{tc_attr}>'
      '<elasticity'
      f' young="{cfg.tape_young:.6g}" poisson="{cfg.tape_poisson:.6g}"'
      f' thickness="{sp.thickness:.6g}" elastic2d="both"'
      f' damping="{cfg.tape_damping:.6g}"{yb_attr}/><contact ipc="true"'
      f' condim="3" friction="{cfg.tape_friction:.4f} 0.005 0.0001"'
      f' selfcollide="none" priority="0" adhesion="{cfg.tape_adhesion:.6g}"'
      f' gap="{cfg.tape_gap:.6g}" adhesionside="neg" solref="0.0022 1"'
      f' solimp="0.999 0.999 0.001" contype="{ct}"'
      f' conaffinity="{ca}"/></flexcomp>'
  )
