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
"""Procedural open RSC cardboard box dim=2 flex mesh and foam pillow."""

import dataclasses
import math
from xml.sax import saxutils

from mujoco_playground.tasks.evaluation.mujoco.box_taping import config as cfg_mod
import numpy as np


@dataclasses.dataclass(frozen=True)
class BoxMesh:
  """Direct-flex topology and semantic vertex-index groups for scoring."""

  points_world: np.ndarray  # (nv, 3), after box_yaw and world translate.
  points_local_rest: np.ndarray  # (nv, 3), seam along local X, z=0 at bottom.
  triangles: np.ndarray  # (nt, 3) int32, outward normals (closed top +Z).

  bottom_ids: tuple[int, ...]
  mid1_ids: tuple[int, ...]
  top_corner_ids: tuple[int, ...]
  maj_pos_hinge: tuple[int, ...]
  maj_pos_tip: tuple[int, ...]
  maj_neg_hinge: tuple[int, ...]
  maj_neg_tip: tuple[int, ...]
  min_pos_hinge: tuple[int, ...]
  min_pos_tip: tuple[int, ...]
  min_neg_hinge: tuple[int, ...]
  min_neg_tip: tuple[int, ...]
  maj_pos_all: tuple[int, ...]
  maj_neg_all: tuple[int, ...]
  min_pos_all: tuple[int, ...]
  min_neg_all: tuple[int, ...]
  wall_ids: tuple[int, ...]

  filler_center: tuple[float, float, float]
  filler_half: tuple[float, float, float]  # Local unrotated (hx, hy, hz).

  @property
  def nvert(self) -> int:
    return int(self.points_world.shape[0])


def build_box_mesh(cfg: cfg_mod.BoxTapingConfig) -> BoxMesh:
  """Builds the open RSC cardboard box mesh and optional filler bounds."""
  hl = 0.5 * cfg.box_l
  hw = 0.5 * cfg.box_w
  ins = cfg.inset_y_min
  xs = [float(v) for v in np.linspace(-hl, hl, cfg.box_nx)]
  ym = round(0.5 * (hw - ins), 4)
  ys = [-hw, -(hw - ins), -ym, 0.0, ym, hw - ins, hw]
  assert all(xs[i] < xs[i + 1] for i in range(len(xs) - 1))
  assert all(ys[i] < ys[i + 1] for i in range(len(ys) - 1))
  nx, ny = len(xs), len(ys)
  h, dz = cfg.box_h, cfg.dz_min
  if cfg.box_nz_mid == 2:
    z_mids = [round(0.325 * h, 4), round(0.660 * h, 4)]
  elif cfg.box_nz_mid == 1:
    z_mids = [round(0.50 * h, 4)]
  else:
    raise ValueError(f'Unsupported box_nz_mid={cfg.box_nz_mid}')

  pts: list[tuple[float, float, float]] = []
  tris: list[tuple[int, int, int]] = []

  def add_pt(x: float, y: float, z: float) -> int:
    idx = len(pts)
    pts.append((float(x), float(y), float(z)))
    return idx

  def add_quad(a: int, b: int, c: int, d: int, flip: bool = False) -> None:
    if flip:
      tris.extend([(a, b, d), (b, c, d)])
    else:
      tris.extend([(a, b, c), (a, c, d)])

  bot = [[add_pt(xs[ix], ys[iy], 0.0) for iy in range(ny)] for ix in range(nx)]
  bottom_ids_list: list[int] = []
  for ix in range(nx):
    bottom_ids_list.extend(bot[ix])
  bottom_ids = tuple(bottom_ids_list)
  for ix in range(nx - 1):
    for iy in range(ny - 1):
      add_quad(
          bot[ix][iy],
          bot[ix][iy + 1],
          bot[ix + 1][iy + 1],
          bot[ix + 1][iy],
          (ix + iy) % 2 == 1,
      )

  perim_ij: list[tuple[int, int]] = []
  for ix in range(nx):
    perim_ij.append((ix, 0))
  for iy in range(1, ny):
    perim_ij.append((nx - 1, iy))
  for ix in range(nx - 2, -1, -1):
    perim_ij.append((ix, ny - 1))
  for iy in range(ny - 2, 0, -1):
    perim_ij.append((0, iy))
  np_ = len(perim_ij)

  def top_z_for(iy: int) -> float:
    return h if (iy == 0 or iy == ny - 1) else h - dz

  ring_bot = [bot[ix][iy] for ix, iy in perim_ij]
  mid_rings = [
      [add_pt(xs[ix], ys[iy], zm) for ix, iy in perim_ij] for zm in z_mids
  ]
  ring_top = [add_pt(xs[ix], ys[iy], top_z_for(iy)) for ix, iy in perim_ij]
  rings = [ring_bot, *mid_rings, ring_top]
  for ri in range(len(rings) - 1):
    lo, hi = rings[ri], rings[ri + 1]
    for k in range(np_):
      kn = (k + 1) % np_
      add_quad(lo[k], lo[kn], hi[kn], hi[k], (ri + k) % 2 == 1)

  ij_to_top = {ij: ring_top[k] for k, ij in enumerate(perim_ij)}
  top_corner_ids = tuple(
      ij_to_top[ij]
      for ij in ((0, 0), (nx - 1, 0), (nx - 1, ny - 1), (0, ny - 1))
  )
  wall_ids_list: list[int] = []
  for mr in mid_rings:
    wall_ids_list.extend(mr)
  wall_ids_list.extend(ring_top)
  wall_ids = tuple(wall_ids_list)

  nfs = int(cfg.box_flap_seg)

  def make_flap(
      hids: list[int],
      in_dir: tuple[float, float],
      flen: float,
      adeg: float,
      ccw_up: bool,
  ) -> tuple[list[int], list[int]]:
    ang = math.radians(adeg)
    ca, sa = math.cos(ang), math.sin(ang)
    dxi, dyi = in_dir
    rows = [list(hids)]
    new_ids: list[int] = []
    for si in range(1, nfs + 1):
      s = flen * si / nfs
      row: list[int] = []
      for hid in hids:
        hx, hy, hz = pts[hid]
        vid = add_pt(hx + dxi * ca * s, hy + dyi * ca * s, hz + sa * s)
        row.append(vid)
        new_ids.append(vid)
      rows.append(row)
    for si in range(nfs):
      ra, rb = rows[si], rows[si + 1]
      for hi in range(len(hids) - 1):
        if ccw_up:
          add_quad(ra[hi], ra[hi + 1], rb[hi + 1], rb[hi], (si + hi) % 2 == 1)
        else:
          add_quad(ra[hi + 1], ra[hi], rb[hi], rb[hi + 1], (si + hi) % 2 == 1)
    return rows[-1], new_ids

  mnh = [ij_to_top[(ix, 0)] for ix in range(nx)]
  mnt, mnn = make_flap(
      mnh, (0.0, 1.0), cfg.maj_flap_len, cfg.maj_rest_deg, True
  )
  mph = [ij_to_top[(ix, ny - 1)] for ix in range(nx)]
  mpt, mpn = make_flap(
      mph, (0.0, -1.0), cfg.maj_flap_len, cfg.maj_rest_deg, False
  )
  nnh = [ij_to_top[(0, iy)] for iy in range(1, ny - 1)]
  nnt, nnn = make_flap(
      nnh, (1.0, 0.0), cfg.min_flap_len, cfg.min_rest_deg, False
  )
  nph = [ij_to_top[(nx - 1, iy)] for iy in range(1, ny - 1)]
  npt, npn = make_flap(
      nph, (-1.0, 0.0), cfg.min_flap_len, cfg.min_rest_deg, True
  )

  ploc = np.asarray(pts, dtype=np.float64)
  ta = np.asarray(tris, dtype=np.int32)
  _validate_topology(ploc, ta)

  cy, sy = math.cos(cfg.box_yaw), math.sin(cfg.box_yaw)
  pw = np.empty_like(ploc)
  pw[:, 0] = cfg.box_cx + cy * ploc[:, 0] - sy * ploc[:, 1]
  pw[:, 1] = cfg.box_cy + sy * ploc[:, 0] + cy * ploc[:, 1]
  pw[:, 2] = cfg.box_base_z + ploc[:, 2]

  # Pillow protrudes above the minor hinge when hard flaps are open.
  z_lo = 0.0020
  z_hi = h - dz + cfg.filler_overstuff
  fhx = hl - cfg.filler_xy_margin
  fhy = hw - cfg.filler_xy_margin
  fhz = 0.5 * (z_hi - z_lo)
  if cfg.has_filler:
    over_z = max(0.0, cfg.filler_overstuff)
    if cfg.min_rest_deg < 90.0:
      min_in = over_z / max(
          1e-6, math.tan(math.radians(max(1.0, cfg.min_rest_deg)))
      )
      if min_in + 0.003 >= cfg.filler_xy_margin:
        raise ValueError(
            f'Filler overlaps minor flap: inset {min_in + 0.003:.6f} >='
            f' filler_xy_margin {cfg.filler_xy_margin:.6f}.'
        )
    if cfg.maj_rest_deg < 90.0:
      over_mj = max(0.0, z_hi - h)
      maj_in = over_mj / max(
          1e-6, math.tan(math.radians(max(1.0, cfg.maj_rest_deg)))
      )
      if maj_in + 0.003 >= cfg.filler_xy_margin:
        raise ValueError(
            f'Filler overlaps major flap: inset {maj_in + 0.003:.6f} >='
            f' filler_xy_margin {cfg.filler_xy_margin:.6f}.'
        )
  filler_center = (cfg.box_cx, cfg.box_cy, cfg.box_base_z + 0.5 * (z_lo + z_hi))

  return BoxMesh(
      points_world=pw,
      points_local_rest=ploc,
      triangles=ta,
      bottom_ids=bottom_ids,
      mid1_ids=tuple(mid_rings[0]),
      top_corner_ids=top_corner_ids,
      maj_pos_hinge=tuple(mph),
      maj_pos_tip=tuple(mpt),
      maj_neg_hinge=tuple(mnh),
      maj_neg_tip=tuple(mnt),
      min_pos_hinge=tuple(nph),
      min_pos_tip=tuple(npt),
      min_neg_hinge=tuple(nnh),
      min_neg_tip=tuple(nnt),
      maj_pos_all=tuple(mph + mpn),
      maj_neg_all=tuple(mnh + mnn),
      min_pos_all=tuple(nph + npn),
      min_neg_all=tuple(nnh + nnn),
      wall_ids=wall_ids,
      filler_center=filler_center,
      filler_half=(fhx, fhy, fhz),
  )


def _validate_topology(pts: np.ndarray, tris: np.ndarray) -> None:
  """Verifies manifold, consistently oriented, non-degenerate triangles."""
  edge_dirs: dict[tuple[int, int], int] = {}
  used = np.zeros(len(pts), dtype=bool)
  for ti in range(len(tris)):
    a, b, c = int(tris[ti, 0]), int(tris[ti, 1]), int(tris[ti, 2])
    if a == b or b == c or a == c:
      raise ValueError(f'Degenerate tri {ti}')
    if np.linalg.norm(np.cross(pts[b] - pts[a], pts[c] - pts[a])) < 1e-8:
      raise ValueError(f'Zero-area tri {ti}')
    used[[a, b, c]] = True
    for u, v in ((a, b), (b, c), (c, a)):
      key = (min(u, v), max(u, v))
      sgn = 1 if u < v else -1
      if key in edge_dirs:
        if edge_dirs[key] == 0 or edge_dirs[key] == sgn:
          raise ValueError(f'Non-manifold/flipped edge {key}')
        edge_dirs[key] = 0
      else:
        edge_dirs[key] = sgn
  if not np.all(used):
    raise ValueError('Unused vertices in box mesh.')


def build_box_xml(
    cfg: cfg_mod.BoxTapingConfig,
    mesh: BoxMesh,
    *,
    material: str = 'bt_kraft',
    texcoord: np.ndarray | None = None,
) -> str:
  """Serializes the box `<flexcomp>` and optional compressible pillow XML."""
  mat = cfg_mod.validate_xml_identifier(material, 'material')
  pt_s = ' '.join(f'{float(v):.6f}' for v in mesh.points_world.reshape(-1))
  el_s = ' '.join(str(int(v)) for v in mesh.triangles.reshape(-1))
  tc_attr = ''
  if texcoord is not None:
    if texcoord.shape != (mesh.nvert, 2):
      raise ValueError(
          f'Expected texcoord shape {(mesh.nvert, 2)}, got {texcoord.shape}.'
      )
    tc_s = ' '.join(f'{float(v):.5f}' for v in texcoord.reshape(-1))
    tc_attr = f' texcoord="{tc_s}"'
  ya = f' yield="0 {cfg.box_yield_bend:.6g}"' if cfg.box_yield_bend > 0 else ''
  bxml = (
      f'<flexcomp name={saxutils.quoteattr(cfg.box_name)} type="direct" dim="2"'
      f' radius="{cfg.box_radius:.6g}" mass="{cfg.box_mass:.6g}"'
      f' flatskin="true" material="{mat}" point="{pt_s}"'
      f' element="{el_s}"{tc_attr}><elasticity young="{cfg.box_young:.6g}"'
      f' poisson="{cfg.box_poisson:.6g}" thickness="{cfg.box_thickness:.6g}"'
      f' elastic2d="both" damping="{cfg.box_damping:.6g}"{ya}/><contact'
      f' ipc="true" condim="3" friction="{cfg.box_friction:.4f} 0.005 0.0001"'
      ' selfcollide="auto" solref="0.004 1" solimp="0.99 0.999 0.001"'
      f' priority="0" adhesion="0" contype="{cfg_mod.BIT_BOX}"'
      f' conaffinity="{cfg_mod.CA_BOX}"/></flexcomp>'
  )
  if not cfg.has_filler:
    return bxml
  fcx, fcy, fcz = mesh.filler_center
  fhx, fhy, fhz = mesh.filler_half
  cx_, cy_, cz_ = cfg.filler_count
  sx = 2.0 * fhx / (cx_ - 1)
  sy = 2.0 * fhy / (cy_ - 1)
  sz = 2.0 * fhz / (cz_ - 1)
  cc = cfg.filler_cellcount
  fya = f' yield="{cfg.filler_yield:.6g}"' if cfg.filler_yield > 0 else ''
  fxml = (
      f'<flexcomp name={saxutils.quoteattr(cfg.payload_name)} type="grid"'
      ' dim="3" dof="trilinear"'
      f' count="{cx_} {cy_} {cz_}" cellcount="{cc[0]} {cc[1]} {cc[2]}"'
      f' spacing="{sx:.6f} {sy:.6f} {sz:.6f}" pos="{fcx:.6f} {fcy:.6f}'
      f' {fcz:.6f}" euler="0 0 {cfg.box_yaw:.8f}" radius="0.001"'
      f' mass="{cfg.filler_mass:.6g}" material="bt_pillow"><elasticity'
      f' young="{cfg.filler_young:.6g}" poisson="{cfg.filler_poisson:.6g}"'
      f' damping="{cfg.filler_damping:.6g}"{fya}/><contact ipc="true"'
      ' condim="3" friction="0.5 0.005 0.0001" selfcollide="none" priority="1"'
      f' adhesion="0" contype="{cfg_mod.BIT_FILLER}"'
      f' conaffinity="{cfg_mod.CA_FILLER}"/></flexcomp>'
  )
  return bxml + '\n' + fxml
