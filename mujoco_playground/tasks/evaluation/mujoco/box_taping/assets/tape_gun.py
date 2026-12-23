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
"""Tape gun body (freejoint + spool + brake arm + wiper) and static holster.

Roller-centered `tape_gun` frame: +X nose, +Y left, +Z up. Fixed roller, outlet
pinch brake, continuous frictionless group-3 tangent-box shroud, spring-loaded
spool pressure roller (geared condim=3 wheel by default to cancel direct-flex
rotation slip), and braked spool hub provide spill-free unspooling without
native `geom_adhesion` (`flg_adhesion=0`).
"""

import dataclasses
import math
import xml.etree.ElementTree as ET
from xml.sax import saxutils

import mujoco
from mujoco_playground.tasks.evaluation.mujoco.box_taping import config as cfg_mod
from mujoco_playground.tasks.evaluation.mujoco.box_taping.assets import tape_mesh as tm_mod
import numpy as np

_DEFAULT_FIXTURE = cfg_mod.FixtureSpec()


def pinch_xmat_in_gun(
    fixture: cfg_mod.FixtureSpec | None = None,
) -> np.ndarray:
  """Returns the 3x3 orientation matrix of the pinch site in the gun frame."""
  fx = _DEFAULT_FIXTURE if fixture is None else fixture
  z_raw = np.asarray(fx.pinch_z_axis, dtype=np.float64)
  x_raw = np.asarray(fx.pinch_x_axis, dtype=np.float64)
  z = z_raw / np.linalg.norm(z_raw)
  x = x_raw - np.dot(x_raw, z) * z
  x /= np.linalg.norm(x)
  y = np.cross(z, x)
  return np.column_stack([x, y, z])


def pinch_pos_in_gun(
    fixture: cfg_mod.FixtureSpec | None = None,
) -> np.ndarray:
  """Returns the 3D position of the pinch site in the gun frame."""
  fx = _DEFAULT_FIXTURE if fixture is None else fixture
  return np.asarray(fx.pinch_pos_in_gun, dtype=np.float64).copy()


@dataclasses.dataclass(frozen=True)
class GunBuild:
  """Serialized XML fragments and body names for one tape dispenser."""

  body_xml: str
  contact_xml: str
  holster_xml: str
  # Body names for exclude pairs and detachment checks.
  gun_bodies: tuple[str, ...]
  equality_xml: str = ''


def _mat2quat_str(mat: np.ndarray) -> str:
  q = np.zeros(4, dtype=np.float64)
  mujoco.mju_mat2Quat(q, np.asarray(mat, dtype=np.float64).reshape(9))
  return f'{q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}'


def _ycap(
    name: str,
    x: float,
    z: float,
    r: float,
    *,
    y_half: float = tm_mod.Y_HALF_CAPSULE,
    ct: int,
    ca: int,
    mu: float = 0.02,
    condim: int = 3,
    priority: int = 1,
    adhesion: float = 0.0,
    group: int | None = None,
    material: str | None = None,
    rgba: str | None = None,
) -> str:
  """Returns a Y-aligned capsule `<geom>` XML element."""
  mat = f' material="{material}"' if material else ''
  rgb = f' rgba="{rgba}"' if rgba else ''
  grp = f' group="{group}"' if group is not None else ''
  return (
      f'<geom name="{name}" type="capsule" '
      f'fromto="{x:.6f} {-y_half:.6f} {z:.6f} {x:.6f} {y_half:.6f} {z:.6f}" '
      f'size="{r:.6f}" condim="{condim}" friction="{mu:.5f} 0.005 0.0001" '
      f'priority="{priority}" adhesion="{adhesion:.6g}" solref="0.0022 1" '
      f'solimp="0.999 0.999 0.001" contype="{ct}" conaffinity="{ca}"'
      f'{grp}{mat}{rgb}/>'
  )


def _ybox(
    name: str,
    x: float,
    z: float,
    hx: float,
    hy: float,
    hz: float,
    ang_rad: float,
    *,
    ct: int,
    ca: int,
    condim: int = 1,
    mu: float = 0.01,
    group: int = 3,
    rgba: str = '0.6 0.6 0.6 0.3',
) -> str:
  """Box whose local +X is (cos(ang), 0, sin(ang)) and local +Y is gun +Y."""
  return (
      f'<geom name="{name}" type="box" pos="{x:.6f} 0 {z:.6f}" '
      f'euler="0 {-ang_rad:.8f} 0" size="{hx:.6f} {hy:.6f} {hz:.6f}" '
      f'condim="{condim}" friction="{mu:.5f} 0.005 0.0001" '
      'priority="1" adhesion="0" solref="0.0022 1" '
      f'solimp="0.999 0.999 0.001" contype="{ct}" conaffinity="{ca}" '
      f'group="{group}" rgba="{rgba}"/>'
  )


def build_gun(
    cfg: cfg_mod.BoxTapingConfig,
    sp: cfg_mod.StripSpec,
    thread: tm_mod.ThreadGeom,
    *,
    tape_bit: int,
    path_bit: int,
    roller_bit: int,
    fixture: cfg_mod.FixtureSpec | None = None,
) -> GunBuild:
  """Builds prefixed `tape_gun` body XML, excludes, and yawed holster."""
  fx = cfg.fixture if fixture is None else fixture
  gx, gy, gz = sp.holster_pos
  rt = cfg.tape_radius if sp.radius is None else sp.radius
  ca_rol = (
      cfg_mod.ROBOT_BITS
      | tape_bit
      | cfg_mod.BIT_BOX
      | cfg_mod.BIT_FILLER
      | cfg_mod.BIT_STATIC
      | cfg_mod.BIT_HOLSTER
  )
  lines: list[str] = [
      (
          f'<body name="tape_gun" pos="{gx:.6f} {gy:.6f} {gz:.6f}" euler="0 0'
          f' {sp.holster_yaw:.8f}">'
      ),
      '<freejoint name="tape_gun_free"/>',
      # Root explicit inertial; child bodies define their own. Total = 0.517 kg.
      (
          '<inertial pos="-0.042 0 0.078"'
          f' mass="{0.326 if cfg.spool_press_force > 0.0 else 0.33:.6g}" '
          'diaginertia="0.0012 0.0018 0.0010"/>'
      ),
  ]
  bodies = ['tape_gun']

  # Fixed roller: g3 tape-only full flat + outer non-tape shorter + g2 cylinder.
  lines.append(
      _ycap(
          'gun_roller_tape',
          0.0,
          0.0,
          tm_mod.ROLLER_R_COL,
          ct=path_bit,
          ca=tape_bit,
          mu=cfg.roller_mu,
          group=3,
          rgba='0.2 0.2 0.2 0.3',
      )
  )
  lines.append(
      _ycap(
          'gun_roller_outer',
          0.0,
          0.0,
          tm_mod.ROLLER_R_COL - 0.0005,
          y_half=0.017,
          ct=cfg_mod.BIT_GUN,
          ca=cfg_mod.CA_GUN,
          mu=0.3,
          group=3,
          rgba='0.2 0.2 0.2 0.3',
      )
  )
  lines.append(
      '<geom name="gun_roller_vis" type="cylinder" euler="1.5707963 0 0" '
      f'size="{tm_mod.ROLLER_R_COL:.5f} 0.029" material="bt_rubber" '
      'contype="0" conaffinity="0" group="2"/>'
  )

  # Invisible Y cheeks bounding tape laterally in path (2 mm play per side).
  y_in_chk = 0.5 * sp.width + rt + 0.002
  for sgn, tag in ((-1.0, 'ny'), (1.0, 'py')):
    yc = sgn * (y_in_chk + 0.005)
    lines.append(
        f'<geom name="gun_cheek_low_{tag}" type="box" '
        f'pos="-0.006 {yc:.5f} 0.018" size="0.022 0.005 0.028" '
        'condim="1" priority="1" adhesion="0" solref="0.0022 1" '
        f'solimp="0.999 0.999 0.001" contype="{path_bit}" '
        f'conaffinity="{tape_bit}" group="3" rgba="0.5 0.5 0.5 0.3"/>'
    )
    lines.append(
        f'<geom name="gun_cheek_up_{tag}" type="box" '
        f'pos="{tm_mod.DRUM_CX + 0.012:.5f} {yc:.5f} {tm_mod.DRUM_CZ:.5f}" '
        'size="0.072 0.005 0.062" '
        'condim="1" priority="1" adhesion="0" solref="0.0022 1" '
        f'solimp="0.999 0.999 0.001" contype="{path_bit}" '
        f'conaffinity="{tape_bit}" group="3" rgba="0.5 0.5 0.5 0.3"/>'
    )

  # Continuous outer drum shroud (group 3 internal) and back-stop.
  drum_r_mid = thread.drum_r_mid
  roller_r_mid = thread.roller_r_mid
  play = cfg.shroud_play
  r_in = drum_r_mid + rt + play
  y_half_shroud = 0.5 * sp.width + rt + 0.004

  # Back-stop: flat frictionless radial wall behind the tail at `ad_start` so
  # any backward shift stops purely tangentially with zero inward wedging.
  ht_bail = 0.0030
  hz_bs = 0.0020
  bs_arc_clear = rt + hz_bs + 0.0030
  bs_ang = thread.ad_start_unwrapped + bs_arc_clear / drum_r_mid
  span = max(math.radians(10.0), bs_ang - thread.ad)
  n_bail = max(4, int(math.ceil(math.degrees(span) / 12.0)))
  dth = span / n_bail
  hl_bail = r_in * math.tan(0.5 * dth) + 0.0008
  for bi in range(n_bail):
    br = thread.ad + (bi + 0.5) * dth
    bx = tm_mod.DRUM_CX + (r_in + ht_bail) * math.cos(br)
    bz = tm_mod.DRUM_CZ + (r_in + ht_bail) * math.sin(br)
    lines.append(
        _ybox(
            f'gun_bail_{bi}',
            bx,
            bz,
            ht_bail,
            y_half_shroud,
            hl_bail,
            br,
            ct=path_bit,
            ca=tape_bit,
            condim=1,
            mu=0.01,
            group=3,
            rgba='0.6 0.6 0.6 0.3',
        )
    )
  bk_s_start = -(r_in * math.tan(0.25 * dth) + 0.0008)

  bs_r_in = tm_mod.DRUM_R_COL + min(0.0005, 0.5 * rt)
  bs_r_out = r_in + ht_bail + 0.0005
  hx_bs = 0.5 * (bs_r_out - bs_r_in)
  bs_rc = 0.5 * (bs_r_in + bs_r_out)
  bsx = tm_mod.DRUM_CX + bs_rc * math.cos(bs_ang)
  bsz = tm_mod.DRUM_CZ + bs_rc * math.sin(bs_ang)
  _assert_clears_tan(thread, bsx, bsz, math.hypot(hx_bs, hz_bs) + rt + 0.002)
  lines.append(
      _ybox(
          'gun_backstop',
          bsx,
          bsz,
          hx_bs,
          y_half_shroud,
          hz_bs,
          bs_ang,
          ct=path_bit,
          ca=tape_bit,
          condim=1,
          mu=0.0,
          group=3,
          rgba='0.8 0.3 0.3 0.4',
      )
  )

  # Roller outer lips on glue side (chute around rear of roller).
  r_lip = 0.0016
  lip_rc = roller_r_mid + rt + 0.0007 + r_lip
  ar_deg = math.degrees(thread.ar)
  for li, ldeg in enumerate((ar_deg + 4.0, ar_deg + 16.0, ar_deg + 28.0)):
    lr = math.radians(ldeg)
    lx = lip_rc * math.cos(lr)
    lz = lip_rc * math.sin(lr)
    # Must not protrude below pressed tape/box plane (roller + tape radius).
    assert lz - r_lip > -(tm_mod.ROLLER_R_COL + rt - 0.0002), (ldeg, lz - r_lip)
    lines.append(
        _ycap(
            f'gun_lip_{li}',
            lx,
            lz,
            r_lip,
            ct=path_bit,
            ca=tape_bit,
            mu=0.02,
            group=3,
            rgba='0.6 0.6 0.2 0.4',
        )
    )

  # Continuous tangent chute (backing + glue, drum -> brake -> roller).
  tx, tz = thread.tan_dir
  pnx, pnz = -tz, tx  # Positive/backing normal (up-right).
  brake_s = thread.tan_len - 0.022
  bk_up_in = rt + play
  bk_lo_in = max(rt + play, roller_r_mid - tm_mod.ROLLER_R_COL + 0.00005)
  gl_in = max(rt + 0.0007, drum_r_mid - tm_mod.DRUM_R_COL + 0.00005)
  ht_g = 0.0025
  tan_boxes = (
      ('gun_tguide_bk_up', bk_s_start, brake_s, 1.0, bk_up_in),
      ('gun_tguide_bk_lo', brake_s, thread.tan_len, 1.0, bk_lo_in),
      ('gun_tguide_gl', 0.0, thread.tan_len + 0.0015, -1.0, gl_in),
  )
  for gname, s0, s1, sgn, in_off in tan_boxes:
    sm = 0.5 * (s0 + s1)
    hl_g = 0.5 * (s1 - s0)
    off = sgn * (in_off + ht_g)
    cx = thread.pd[0] + tx * sm + off * pnx
    cz = thread.pd[1] + tz * sm + off * pnz
    lines.append(
        _ybox(
            gname,
            cx,
            cz,
            ht_g,
            y_half_shroud,
            hl_g,
            thread.ad,
            ct=path_bit,
            ca=tape_bit,
            condim=1,
            mu=0.01,
            group=3,
            rgba='0.4 0.7 0.4 0.4',
        )
    )

  # Brake anvil (backing side) + pivoted shoe (glue side) near pr.
  b_base_x = thread.pd[0] + tx * brake_s
  b_base_z = thread.pd[1] + tz * brake_s
  r_brake = 0.0040
  b_off = rt + 0.00005 + r_brake
  anv_x = b_base_x + b_off * pnx
  anv_z = b_base_z + b_off * pnz
  shoe_x = b_base_x - b_off * pnx
  shoe_z = b_base_z - b_off * pnz
  lines.append(
      _ycap(
          'gun_brake_anvil',
          anv_x,
          anv_z,
          r_brake,
          ct=path_bit,
          ca=tape_bit,
          mu=cfg.brake_mu,
          group=3,
          rgba='0.7 0.4 0.2 0.5',
      )
  )
  arm_len = 0.030
  piv_x = shoe_x - tx * arm_len
  piv_z = shoe_z - tz * arm_len
  shoe_lx = shoe_x - piv_x
  shoe_lz = shoe_z - piv_z
  sref = -abs(cfg.brake_springref_offset)
  bodies.append('gun_brake_arm')
  lines.append(
      f'<body name="gun_brake_arm" pos="{piv_x:.6f} 0 {piv_z:.6f}"><inertial'
      ' pos="0 0 0" mass="0.012" diaginertia="8e-6 8e-6 8e-6"/><joint'
      ' name="gun_brake_hinge" type="hinge" axis="0 1 0" limited="true"'
      f' range="-0.090 0.12" stiffness="{sp.brake_stiffness:.6g}"'
      f' springref="{sref:.6f}" damping="0.01" armature="0.001"'
      ' solreflimit="0.004 1" solimplimit="0.95 0.99 0.001"/>'
      + _ycap(
          'gun_brake_shoe',
          shoe_lx,
          shoe_lz,
          r_brake,
          ct=path_bit,
          ca=tape_bit,
          mu=cfg.brake_mu,
          group=3,
          rgba='0.7 0.2 0.2 0.5',
      )
      + '</body>'
  )

  # Spool (braked hub hinge; realistic 0.16 kg full-roll inertia).
  bodies.append('gun_spool')
  lines.append(
      f'<body name="gun_spool" pos="{tm_mod.DRUM_CX:.6f} 0'
      f' {tm_mod.DRUM_CZ:.6f}"><inertial pos="0 0 0" mass="0.16"'
      ' diaginertia="1.8e-4 2.2e-4 1.8e-4"/><joint name="gun_spool_hinge"'
      ' type="hinge" axis="0 1 0" limited="false"'
      f' frictionloss="{cfg.spool_fl:.6g}" damping="{cfg.spool_damp:.6g}"'
      f' armature="{cfg.spool_armature:.6g}"'
      f' solreffriction={saxutils.quoteattr(cfg.spool_solreffriction)}'
      f' solimpfriction={saxutils.quoteattr(cfg.spool_solimpfriction)}/>'
      + _ycap(
          'gun_spool_core',
          0.0,
          0.0,
          tm_mod.DRUM_R_COL,
          ct=path_bit,
          ca=tape_bit,
          mu=cfg.spool_mu,
          adhesion=cfg.spool_adhesion,
          group=3,
          rgba='0.8 0.7 0.4 0.3',
      )
      + _spool_visuals_xml()
      + '</body>'
  )

  # Spring-loaded outer pressure roller (flg_adhesion=0).
  # When `spool_press_geared=True`, a condim=3 wheel with matching `spool_mu` is
  # geared to `gun_spool_hinge` at `-DRUM_R_COL / r_press` to cancel phantom
  # one-sided rotational slip on direct dim=2 flex vertices under gun rotation.
  eq_lines: list[str] = []
  if cfg.spool_press_force > 0.0:
    p_ang = thread.ad + math.radians(cfg.spool_press_deg)
    r_press = cfg.spool_press_radius
    p_rc = drum_r_mid + rt + 0.00005 + r_press
    pcx = tm_mod.DRUM_CX + p_rc * math.cos(p_ang)
    pcz = tm_mod.DRUM_CZ + p_rc * math.sin(p_ang)
    q_seat = (drum_r_mid - tm_mod.DRUM_R_COL - rt) + 0.00005
    preload = 0.0050
    pk = cfg.spool_press_force / preload
    psref = q_seat + preload
    bodies.append('gun_press_arm')
    if cfg.spool_press_geared:
      bodies.append('gun_press_wheel')
      ratio = -tm_mod.DRUM_R_COL / r_press
      roller_xml = (
          '<body name="gun_press_wheel" pos="0 0 0">'
          '<inertial pos="0 0 0" mass="0.001"'
          ' diaginertia="5e-8 5e-8 5e-8"/>'
          '<joint name="gun_press_wheel_hinge" type="hinge" axis="0 1 0"'
          ' limited="false" damping="2e-5" armature="2e-6"/>'
          + _ycap(
              'gun_press_roller',
              0.0,
              0.0,
              r_press,
              ct=path_bit,
              ca=tape_bit,
              condim=3,
              mu=cfg.spool_mu,
              group=3,
              rgba='0.9 0.5 0.1 0.5',
          )
          + '</body>'
      )
      eq_lines.append(
          f'<joint name={saxutils.quoteattr(f"{sp.name}_gun_press_gear")}'
          f' joint1={saxutils.quoteattr(f"{sp.name}_gun_press_wheel_hinge")}'
          f' joint2={saxutils.quoteattr(f"{sp.name}_gun_spool_hinge")}'
          f' polycoef="0 {ratio:.8f} 0 0 0"'
          ' solref="0.004 1" solimp="0.95 0.99 0.001"/>'
      )
      arm_mass = 0.003
    else:
      roller_xml = _ycap(
          'gun_press_roller',
          0.0,
          0.0,
          r_press,
          ct=path_bit,
          ca=tape_bit,
          condim=1,
          mu=0.0,
          group=3,
          rgba='0.9 0.5 0.1 0.5',
      )
      arm_mass = 0.004
    lines.append(
        f'<body name="gun_press_arm" pos="{pcx:.6f} 0 {pcz:.6f}">'
        f'<inertial pos="0 0 0" mass="{arm_mass:.6g}"'
        ' diaginertia="2e-6 2e-6 2e-6"/>'
        '<joint name="gun_press_slide" type="slide"'
        f' axis="{-math.cos(p_ang):.6f} 0 {-math.sin(p_ang):.6f}"'
        f' limited="true" range="-0.0020 {q_seat + 0.0008:.6f}"'
        f' stiffness="{pk:.6g}" springref="{psref:.6f}"'
        ' damping="2.0" armature="0.02"'
        ' solreflimit="0.004 1" solimplimit="0.95 0.99 0.001"/>'
        + roller_xml
        + '</body>'
    )

  # Gun outer frame visuals and collision.
  lines.extend(_outer_frame_geoms(roller_bit, ca_rol))

  # Wiper spring flap.
  bodies.append('gun_wiper')
  lines.append(
      '<body name="gun_wiper" pos="0.032 0 0.012">'
      '<inertial pos="0.025 0 0.015" mass="0.015" diaginertia="8e-6 8e-6'
      ' 8e-6"/>'
      '<joint name="gun_wiper_hinge" type="hinge" axis="0 1 0" limited="true" '
      'range="-0.60 0.05" stiffness="0.15" springref="0" damping="0.01" '
      'armature="2e-4" solreflimit="0.004 1" solimplimit="0.95 0.99 0.001"/>'
      '<geom name="gun_wiper_plate_vis" type="box" pos="0.025 0 0.016" '
      'euler="0 -0.57 0" size="0.028 0.026 0.0015" rgba="0.75 0.85 0.92 0.55" '
      'contype="0" conaffinity="0" group="2"/>'
      + _ycap(
          'gun_wiper_tip',
          0.050,
          0.032,
          0.005,
          y_half=0.022,
          ct=roller_bit,
          ca=ca_rol,
          mu=0.08,
          rgba='0.75 0.85 0.92 0.55',
      )
      + '</body>'
  )

  # Grasp fixture.
  lines.extend(_fixture_geoms(fx))

  # Helper sites for grasping and roller contact alignment.
  pp = pinch_pos_in_gun(fx)
  pq = _mat2quat_str(pinch_xmat_in_gun(fx))
  lines.append(
      f'<site name="grasp_target" pos="{pp[0]:.6f} {pp[1]:.6f} {pp[2]:.6f}" '
      f'quat="{pq}" size="0.003" group="4" rgba="0.2 0.9 0.2 1"/>'
  )
  lines.append(
      f'<site name="roller_tip" pos="0 0 {-tm_mod.ROLLER_R_COL:.6f}"'
      ' size="0.003" group="4" rgba="0.9 0.2 0.2 1"/>'
  )

  lines.append('</body>')

  excl: list[str] = []
  for i in range(len(bodies)):
    for j in range(i + 1, len(bodies)):
      excl.append(
          f'<exclude body1={saxutils.quoteattr(f"{sp.name}_{bodies[i]}")}'
          f' body2={saxutils.quoteattr(f"{sp.name}_{bodies[j]}")}/>'
      )

  def patch(frag: str) -> str:
    root = ET.fromstring(f'<wrap>{frag}</wrap>')
    for el in root.iter():
      if el.tag in ('body', 'joint', 'freejoint', 'geom', 'site', 'frame'):
        nm = el.get('name')
        if nm:
          el.set('name', f'{sp.name}_{nm}')
      if sp.color == 'blue' and el.tag == 'geom':
        mat = el.get('material')
        if mat == 'bt_gun_red':
          el.set('material', 'bt_gun_blue')
        elif mat == 'bt_tape_bulk':
          el.set('material', 'bt_tape_bulk_blue')
    return ''.join(ET.tostring(ch, encoding='unicode') for ch in root)

  holster = _build_holster_xml(cfg, sp)
  return GunBuild(
      body_xml=patch('\n'.join(lines)),
      contact_xml='\n'.join(excl),
      holster_xml=patch(holster),
      gun_bodies=tuple(f'{sp.name}_{bn}' for bn in bodies),
      equality_xml='\n'.join(eq_lines),
  )


def _assert_clears_tan(
    tg: tm_mod.ThreadGeom, cx: float, cz: float, min_dist: float
) -> None:
  tx, tz = tg.tan_dir
  rx = cx - tg.pd[0]
  rz = cz - tg.pd[1]
  t = max(0.0, min(tg.tan_len, rx * tx + rz * tz))
  px = tg.pd[0] + t * tx
  pz = tg.pd[1] + t * tz
  d = math.hypot(cx - px, cz - pz)
  if d < min_dist:
    raise AssertionError(
        f'Backstop/bail violates tan: d={d:.5f} < {min_dist:.5f}'
    )


def _spool_visuals_xml() -> str:
  """Returns group-2 visual geoms for the bulk roll, core, hub, and spokes."""
  r_bulk = tm_mod.DRUM_R_COL - 0.0005
  parts = [
      (
          '<geom name="spool_bulk_vis" type="cylinder" euler="1.5707963 0 0" '
          f'size="{r_bulk:.5f} 0.024" material="bt_tape_bulk" '
          'contype="0" conaffinity="0" group="2"/>'
      ),
      (
          '<geom name="spool_core_vis" type="cylinder" euler="1.5707963 0 0" '
          'size="0.0381 0.0245" material="bt_kraft" '
          'contype="0" conaffinity="0" group="2"/>'
      ),
      (
          '<geom name="spool_hub_vis" type="cylinder" euler="1.5707963 0 0" '
          'size="0.012 0.0265" material="bt_gun_dark" '
          'contype="0" conaffinity="0" group="2"/>'
      ),
  ]
  for si, ang_deg in enumerate((0.0, 120.0, 240.0)):
    ar = math.radians(ang_deg)
    ex = 0.037 * math.cos(ar)
    ez = 0.037 * math.sin(ar)
    for ysg, yt in ((-1, 'n'), (1, 'p')):
      yy = ysg * 0.0252
      parts.append(
          f'<geom name="spool_spoke_{si}_{yt}" type="capsule" '
          f'fromto="0 {yy:.5f} 0 {ex:.5f} {yy:.5f} {ez:.5f}" size="0.0022" '
          'material="bt_gun_dark" contype="0" conaffinity="0" group="2"/>'
      )
  return ''.join(parts)


_GBITS = f'contype="{cfg_mod.BIT_GUN}" conaffinity="{cfg_mod.CA_GUN}"'
_GCONT = (
    'condim="3" friction="0.6 0.005 0.0001" priority="1" adhesion="0" '
    'solref="0.004 1" solimp="0.95 0.99 0.001"'
)


def _outer_frame_geoms(roller_bit: int, ca_rol: int) -> list[str]:
  """Returns outer frame collision guards, visuals, and blade guard geoms."""
  out: list[str] = []
  dcx, dcz = tm_mod.DRUM_CX, tm_mod.DRUM_CZ
  for sgn, tag in ((-1.0, 'ny'), (1.0, 'py')):
    yc = sgn * 0.0345
    out.append(
        f'<geom name="gun_coll_nose_{tag}" type="box" '
        f'pos="0.002 {yc:.5f} 0.016" size="0.032 0.0045 0.026" group="3" '
        f'rgba="0.5 0.1 0.1 0.3" {_GCONT} {_GBITS}/>'
    )
    out.append(
        f'<geom name="gun_coll_drum_{tag}" type="box" pos="{dcx:.5f} {yc:.5f}'
        f' {dcz:.5f}" size="0.056 0.0045 0.056" group="3" rgba="0.5 0.1 0.1'
        f' 0.3" {_GCONT} {_GBITS}/>'
    )
    vy = sgn * 0.034
    vhy = 0.0035
    vis = 'contype="0" conaffinity="0" group="2" material="bt_gun_red"'
    out.append(
        f'<geom name="gv_nose_{tag}" type="box" pos="0.005 {vy:.5f} 0.012" '
        f'size="0.028 {vhy:.4f} 0.022" {vis}/>'
    )
    out.append(
        f'<geom name="gv_bot_{tag}" type="box" pos="{dcx:.5f} {vy:.5f} 0.018" '
        f'size="0.055 {vhy:.4f} 0.004" {vis}/>'
    )
    out.append(
        f'<geom name="gv_rear_{tag}" type="box" pos="{dcx - 0.052:.5f} {vy:.5f}'
        f' 0.030" size="0.003 {vhy:.4f} 0.016" {vis}/>'
    )
    out.append(
        f'<geom name="gv_front_{tag}" type="box" pos="-0.022 {vy:.5f} 0.072" '
        f'size="0.006 {vhy:.4f} 0.058" {vis}/>'
    )
    out.append(
        f'<geom name="gv_diag_{tag}" type="capsule" '
        f'fromto="{dcx:.5f} {vy:.5f} {dcz:.5f} -0.022 {vy:.5f} 0.095" '
        f'size="0.0045" {vis}/>'
    )
    out.append(
        f'<geom name="gv_diag2_{tag}" type="capsule" fromto="{dcx:.5f} {vy:.5f}'
        f' {dcz:.5f} {dcx - 0.052:.5f} {vy:.5f} 0.020" size="0.0040" {vis}/>'
    )
  out.append(
      '<geom name="gun_bridge_top" type="box" pos="-0.038 0 0.130" '
      'size="0.034 0.032 0.004" material="bt_gun_dark" '
      f'{_GCONT} {_GBITS}/>'
  )
  # Group-3 BIT_GUN interior fallback so once tape unthreads fingers, box, and
  # holster cannot pass through the tape-only bulk roll and tangent chute.
  for bi, ang_deg in enumerate((0.0, 45.0, 90.0, 135.0)):
    ar = math.radians(ang_deg)
    out.append(
        f'<geom name="gun_coll_spool_mid_{bi}" type="box" '
        f'pos="{dcx:.5f} 0 {dcz:.5f}" euler="0 {ar:.6f} 0" '
        'size="0.043 0.0305 0.018" group="3" rgba="0.5 0.1 0.1 0.2" '
        f'{_GCONT} {_GBITS}/>'
    )
  out.append(
      '<geom name="gun_coll_chute_low" type="box" pos="0.002 0 0.020" '
      'size="0.028 0.0305 0.016" group="3" rgba="0.5 0.1 0.1 0.2" '
      f'{_GCONT} {_GBITS}/>'
  )
  out.append(
      '<geom name="gun_coll_chute_up" type="box" pos="-0.022 0 0.080" '
      'size="0.012 0.0305 0.048" group="3" rgba="0.5 0.1 0.1 0.2" '
      f'{_GCONT} {_GBITS}/>'
  )
  out.append(
      _ycap(
          'gun_blade_guard',
          0.030,
          -0.0015,
          0.0045,
          y_half=0.025,
          ct=roller_bit,
          ca=ca_rol,
          mu=0.03,
          material='bt_gun_metal',
      )
  )
  for ti, ty in enumerate(np.linspace(-0.024, 0.024, 9)):
    out.append(
        f'<geom name="gun_tooth_{ti}" type="box" pos="0.0330 {float(ty):.5f}'
        ' -0.0068" euler="0 0.5 0" size="0.0018 0.0018 0.0004"'
        ' material="bt_gun_metal" contype="0" conaffinity="0" group="2"/>'
    )
  for sgn, tag in ((-1.0, 'ny'), (1.0, 'py')):
    out.append(
        f'<geom name="gun_knob_{tag}" type="cylinder" euler="1.5707963 0 0" '
        f'pos="{dcx:.5f} {sgn * 0.034:.5f} {dcz:.5f}" '
        'size="0.012 0.006" material="bt_gun_dark" '
        'contype="0" conaffinity="0" group="2"/>'
    )
  return out


def _frustum_mesh(
    name: str,
    za: float,
    xla: float,
    xha: float,
    hya: float,
    zb: float,
    xlb: float,
    xhb: float,
    hyb: float,
) -> str:
  """Returns an 8-vertex convex-hull frustum `<mesh>` XML element."""
  verts = [
      (xla, -hya, za),
      (xha, -hya, za),
      (xha, hya, za),
      (xla, hya, za),
      (xlb, -hyb, zb),
      (xhb, -hyb, zb),
      (xhb, hyb, zb),
      (xlb, hyb, zb),
  ]
  vs = ' '.join(f'{x:.5f} {y:.5f} {z:.5f}' for x, y, z in verts)
  return f'<mesh name="{name}" vertex="{vs}"/>'


def fixture_visual_assets_xml(
    fixture: cfg_mod.FixtureSpec | None = None,
) -> str:
  """Returns convex-hull wedge meshes for the stepped g3 fixture envelope."""
  fx = _DEFAULT_FIXTURE if fixture is None else fixture
  if not fx.include_visual_meshes or fx.kind == 'parallel_block':
    return ''
  zd, xld, xhd, hyd = 0.0130, -0.0110, 0.0038, 0.0120
  zw, xlw, xhw, hyw = -0.0310, -0.0245, 0.0208, 0.0178
  zt, xlt, xht, hyt = -0.0420, -0.0285, 0.0255, 0.0085
  fw = 0.0060
  dy_f = 0.0140
  parts = [
      _frustum_mesh('fv_web_main', zd, xld, xhd, hyd, zw, xlw, xhw, hyw),
      _frustum_mesh('fv_web_cham', zw, xlw, xhw, hyw, zt, xlt, xht, hyt),
      _frustum_mesh(
          'fv_nx_main',
          zd,
          xld - fw,
          xld,
          hyd + dy_f,
          zw,
          xlw - fw,
          xlw,
          hyw + dy_f,
      ),
      _frustum_mesh(
          'fv_nx_cham',
          zw,
          xlw - fw,
          xlw,
          hyw + dy_f,
          zt,
          xlt - fw,
          xlt,
          hyt + dy_f,
      ),
      _frustum_mesh(
          'fv_px_main',
          zd,
          xhd,
          xhd + fw,
          hyd + dy_f,
          zw,
          xhw,
          xhw + fw,
          hyw + dy_f,
      ),
      _frustum_mesh(
          'fv_px_cham',
          zw,
          xhw,
          xhw + fw,
          hyw + dy_f,
          zt,
          xht,
          xht + fw,
          hyt + dy_f,
      ),
  ]
  return '\n'.join(parts)


def _fixture_geoms(fixture: cfg_mod.FixtureSpec) -> list[str]:
  """Returns the pinch-frame XML geoms for the configured grasp fixture."""
  # All fixture geoms are authored in pinch-local coords inside a frame.
  pp = pinch_pos_in_gun(fixture)
  pq = _mat2quat_str(pinch_xmat_in_gun(fixture))
  gbits2 = (
      'condim="6" friction="1.0 0.005 0.0005" priority="2" adhesion="0" '
      'solref="0.004 1" solimp="0.95 0.99 0.001" '
      f'{_GBITS}'
  )
  out = [
      f'<frame name="gun_fixture_frame" pos="{pp[0]:.6f} {pp[1]:.6f}'
      f' {pp[2]:.6f}" quat="{pq}">'
  ]
  if fixture.kind == 'parallel_block':
    hx, hy, hz = fixture.block_half_size
    zc = 0.0130 - hz
    out.append(
        f'<geom name="fix_block" type="box" pos="0 0 {zc:.6f}"'
        f' size="{hx:.5f} {hy:.5f} {hz:.5f}" material="bt_fixture" {gbits2}/>'
    )
  else:
    if fixture.include_visual_meshes:
      for mn, mat in (
          ('fv_web_main', 'bt_fixture'),
          ('fv_web_cham', 'bt_fixture'),
          ('fv_nx_main', 'bt_fixture_dark'),
          ('fv_nx_cham', 'bt_fixture_dark'),
          ('fv_px_main', 'bt_fixture_dark'),
          ('fv_px_cham', 'bt_fixture_dark'),
      ):
        out.append(
            f'<geom name="{mn}_vis" type="mesh" mesh="{mn}" material="{mat}" '
            'contype="0" conaffinity="0" group="2"/>'
        )
    # Tapered stepped slices (name, zlo, zhi, hy, xlo, xhi) with side flanges
    # for ~2 mm/side self-centering and positive form closure.
    slices = [
        ('dist', 0.0030, 0.0130, 0.0126, -0.0125, 0.0055),
        ('mid_d', -0.0070, 0.0030, 0.0140, -0.0155, 0.0095),
        ('mid_p', -0.0190, -0.0070, 0.0157, -0.0195, 0.0145),
        ('prox', -0.0310, -0.0190, 0.0173, -0.0230, 0.0190),
        ('cham1', -0.0365, -0.0310, 0.0135, -0.0255, 0.0220),
        ('cham2', -0.0420, -0.0365, 0.0095, -0.0280, 0.0250),
    ]
    for sname, zlo, zhi, hy, xlo, xhi in slices:
      zc = 0.5 * (zlo + zhi)
      hz = 0.5 * (zhi - zlo)
      xc_web = 0.5 * (xlo + xhi)
      hx = 0.5 * (xhi - xlo)
      out.append(
          f'<geom name="fix_web_{sname}" type="box" pos="{xc_web:.6f} 0'
          f' {zc:.6f}" size="{hx:.5f} {hy:.5f} {hz:.6f}" group="3"'
          f' rgba="0.2 0.6 0.6 0.3" {gbits2}/>'
      )
      fhx = 0.0030
      fhy = hy + 0.0140
      for xedge, xsgn, xtag in ((xlo, -1.0, 'nx'), (xhi, 1.0, 'px')):
        xc = xedge + xsgn * fhx
        out.append(
            f'<geom name="fix_flg_{sname}_{xtag}" type="box" '
            f'pos="{xc:.6f} 0 {zc:.6f}" size="{fhx:.5f} {fhy:.5f} {hz:.6f}" '
            f'group="3" rgba="0.2 0.2 0.3 0.3" {gbits2}/>'
        )
    for ri, (rz, rhy, rxlo, rxhi) in enumerate([
        (-0.002, 0.0140, -0.0145, 0.0085),
        (-0.013, 0.0157, -0.0185, 0.0135),
    ]):
      for ysgn, ytag in ((-1.0, 'ny'), (1.0, 'py')):
        yy = ysgn * rhy
        out.append(
            f'<geom name="fix_rib_{ri}_{ytag}" type="capsule" '
            f'fromto="{rxlo:.5f} {yy:.5f} {rz:.5f}'
            f' {rxhi:.5f} {yy:.5f} {rz:.5f}" '
            f'size="0.0012" material="bt_fixture" {gbits2}/>'
        )

  out.append(
      '<geom name="fix_stop" type="box" pos="-0.002 0 0.0190" '
      f'size="0.032 0.032 0.006" material="bt_fixture_dark" {gbits2}/>'
  )
  out.append(
      '<geom name="fix_riser" type="box" pos="-0.008 0 0.0340" '
      f'size="0.020 0.018 0.008" material="bt_gun_dark" {_GCONT} {_GBITS}/>'
  )
  if fixture.upper_strut_step is not None:
    (px, py, pz), (sx, sy, sz) = fixture.upper_strut_step
    out.append(
        f'<geom name="fix_step" type="box" pos="{px:.6f} {py:.6f}'
        f' {pz:.6f}" size="{sx:.6f} {sy:.6f} {sz:.6f}"'
        f' rgba="0.95 0.72 0.12 1" {gbits2}/>'
    )
  out.append('</frame>')
  return out


def _build_holster_xml(
    cfg: cfg_mod.BoxTapingConfig, sp: cfg_mod.StripSpec
) -> str:
  """Returns the static holster body XML with lead-in funnels for `sp`."""
  gx_w, gy_w, gz = sp.holster_pos
  tz = cfg.table_top_z
  hbits = (
      'condim="3" friction="0.35 0.005 0.0001" priority="2" adhesion="0" '
      'solref="0.004 1" solimp="0.95 0.99 0.001" '
      f'contype="{cfg_mod.BIT_HOLSTER}" conaffinity="{cfg_mod.CA_HOLSTER}"'
  )
  parts = [
      (
          f'<body name="holster_base" pos="{gx_w:.6f} {gy_w:.6f} 0" euler="0 0'
          f' {sp.holster_yaw:.8f}">'
      ),
      (
          f'<site name="holster_target" pos="0 0 {gz:.6f}" size="0.004"'
          ' group="4" rgba="0.9 0.7 0.1 1"/>'
      ),
  ]

  def hb(
      name: str,
      xl: float,
      xh: float,
      yl_g: float,
      yh_g: float,
      zl_abs: float,
      zh_abs: float,
      *,
      mat: str = 'bt_holster',
  ) -> None:
    cx = 0.5 * (xl + xh)
    cy = 0.5 * (yl_g + yh_g)
    cz = 0.5 * (zl_abs + zh_abs)
    parts.append(
        f'<geom name="{name}" type="box" pos="{cx:.6f} {cy:.6f} {cz:.6f}"'
        f' size="{0.5 * (xh - xl):.6f} {0.5 * (yh_g - yl_g):.6f}'
        f' {0.5 * (zh_abs - zl_abs):.6f}" material="{mat}" {hbits}/>'
    )

  # 3.5 mm/side straight play + 35 deg lead-in funnels (~15 mm top play/side)
  # so a 25 Hz policy can reholster without jamming.
  z_plat = tz + 0.012
  hb('hol_platform', -0.155, 0.055, -0.064, 0.064, tz, z_plat)

  nose_bot = gz - 0.010 - 0.0005
  drum_bot = gz + 0.014 - 0.0005
  alpha = math.radians(35.0)
  sa_a, ca_a = math.sin(alpha), math.cos(alpha)
  t_half = 0.0045
  l_half = 0.0100
  h_str = 0.0120

  def add_y_splay(
      name: str, xl: float, xh: float, sgn: float, y_in: float, z0: float
  ) -> None:
    cy_g = sgn * (y_in + l_half * sa_a + t_half * ca_a)
    cz = z0 + l_half * ca_a - t_half * sa_a
    cx = 0.5 * (xl + xh)
    parts.append(
        f'<geom name="{name}" type="box" '
        f'pos="{cx:.6f} {cy_g:.6f} {cz:.6f}" '
        f'euler="{-sgn * alpha:.6f} 0 0" '
        f'size="{0.5 * (xh - xl):.6f} {t_half:.6f} {l_half:.6f}" '
        f'material="bt_holster_accent" {hbits}/>'
    )

  def add_x_splay(
      name: str,
      sgn_x: float,
      x_in: float,
      yl_g: float,
      yh_g: float,
      z0: float,
  ) -> None:
    cx_g = x_in + sgn_x * (l_half * sa_a + t_half * ca_a)
    cz = z0 + l_half * ca_a - t_half * sa_a
    cy = 0.5 * (yl_g + yh_g)
    parts.append(
        f'<geom name="{name}" type="box" '
        f'pos="{cx_g:.6f} {cy:.6f} {cz:.6f}" '
        f'euler="0 {sgn_x * alpha:.6f} 0" '
        f'size="{t_half:.6f} {0.5 * (yh_g - yl_g):.6f} {l_half:.6f}" '
        f'material="bt_holster_accent" {hbits}/>'
    )

  for sgn, tag in ((-1.0, 'ny'), (1.0, 'py')):
    ya, yb = sorted([sgn * 0.031, sgn * 0.056])
    hb(f'hol_fork_front_{tag}', -0.042, 0.045, ya, yb, z_plat, nose_bot)
    hb(f'hol_fork_rear_{tag}', -0.145, -0.044, ya, yb, z_plat, drum_bot)
    ea, eb = sorted([sgn * 0.0425, sgn * 0.056])
    hb(
        f'hol_ear_front_{tag}',
        -0.020,
        0.020,
        ea,
        eb,
        nose_bot,
        nose_bot + h_str,
        mat='bt_holster_accent',
    )
    add_y_splay(
        f'hol_ear_front_lip_{tag}', -0.020, 0.020, sgn, 0.0425, nose_bot + h_str
    )
    hb(
        f'hol_ear_rear_{tag}',
        -0.115,
        -0.050,
        ea,
        eb,
        drum_bot,
        drum_bot + h_str,
        mat='bt_holster_accent',
    )
    add_y_splay(
        f'hol_ear_rear_lip_{tag}',
        -0.115,
        -0.050,
        sgn,
        0.0425,
        drum_bot + h_str,
    )
    sa, sb = sorted([sgn * 0.031, sgn * 0.0425])
    hb(
        f'hol_xstop_rear_{tag}',
        -0.145,
        -0.1375,
        sa,
        sb,
        drum_bot,
        drum_bot + h_str,
        mat='bt_holster_accent',
    )
    add_x_splay(
        f'hol_xstop_rear_lip_{tag}', -1.0, -0.1375, sa, sb, drum_bot + h_str
    )
    hb(
        f'hol_xstop_front_{tag}',
        0.0375,
        0.045,
        sa,
        sb,
        nose_bot,
        nose_bot + h_str,
        mat='bt_holster_accent',
    )
    add_x_splay(
        f'hol_xstop_front_lip_{tag}', 1.0, 0.0375, sa, sb, nose_bot + h_str
    )

  parts.append('</body>')
  return '\n'.join(parts)
