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

"""MuJoCo MjSpec scene builder and model-sync helpers for relief block carving.

Implements the decoupled CPU-only hybrid architecture (stepped by
`CarvingDevice` in `carving_device.py`):
  - Tiled shaving-only `hfield` (`contype=16, conaffinity=32`) + per-tile
    dynamic RGB albedo texture (stained skin, freshly exposed core, woven
    backing, and analytical cavity AO) so only touched tiles re-upload per
    camera frame while the arm and blade stay collision-free against the grid.
  - Explicit post-compile `hfield_data[:] = 1.0` fill to bypass MuJoCo's
    flat-block `[emin, emax] -> 0.0` normalization in `user_objects.cc`.
  - Jointless child-of-world `block` body carrying `mjSENS_FORCE` and
    `mjSENS_TORQUE` so `d->xfrc_applied` enters `cfrc_ext` directly in CPU
    MuJoCo (negated, tared per episode in `on_begin_stepping`, and
    boxcar-averaged across substeps).
  - Two `<skin>` assets: a block-bound `active_curl_skin` and a multi-bone
    `debris_curls_skin` bound per slot to pooled `freejoint` `shaving_k` bodies,
    rendered via `GL_STREAM_DRAW` with full shadows, depth, and segmentation.
  - Robot-free workbench mount frame, angled flange-mounted keyed gouge collet
    helpers, and an optional `mocap` camera proxy (`camera_arm_mount`).
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import math

import mujoco
from mujoco_playground.tasks.evaluation.mujoco.printmaking import carving_physics
from mujoco_playground.tasks.evaluation.mujoco.printmaking import config
import numpy as np

# Collision bitmasks: hfield tiles collide ONLY with pooled freejoint shavings
# (arm, blade, and shank still see ncon=0 against the hfield).
_BIT_TABLE = 1
_BIT_BACKING = 2
_BIT_TOOL = 4
BIT_ROBOT = 8
_BIT_HFIELD = 16
_BIT_SHAVING = 32
_BIT_BLADE_SWEEP = 64
ROBOT_AFFINITY = _BIT_TABLE | _BIT_BACKING | _BIT_TOOL | BIT_ROBOT
_SHAVING_AFFINITY = (
    _BIT_HFIELD
    | _BIT_TABLE
    | _BIT_BACKING
    | _BIT_TOOL
    | _BIT_BLADE_SWEEP
    | _BIT_SHAVING
)
_RIBBON_RING_VERTS = 6

# Named mount frame in `build_arena_spec` where robot embodiments attach.
BENCH_SLOT = 'bench_slot'


@dataclasses.dataclass(frozen=True)
class TileHandle:
  """Mapping from one BlockState sub-tile to its MuJoCo hfield and texture."""

  tile_r: int
  tile_c: int
  r0: int
  r1: int
  c0: int
  c1: int
  hfield_id: int
  texture_id: int
  x_min_b: float
  x_max_b: float
  y_min_b: float
  y_max_b: float


@dataclasses.dataclass(frozen=True)
class ShavingSlot:
  """Compiled MuJoCo IDs for one pre-allocated pooled `freejoint` shaving."""

  slot: int
  body_id: int
  qpos_adr: int
  dof_adr: int
  tree_id: int
  geom_ids: tuple[int, ...]
  park_pos: np.ndarray


def _build_gouge_blade_mesh(
    gouge: config.GougeSpec,
) -> tuple[np.ndarray, np.ndarray]:
  """Builds a closed procedural mesh for the concave fluted steel blade.

  Vertices are in the tool-local frame with the sharp apex at `(0, 0, 0)` and
  the blade extending backward to `x = -gouge.blade_length_m`.

  Args:
    gouge: Gouge geometry specification.

  Returns:
    Tuple `(verts (V, 3) float32, faces (F, 3) int32)`.
  """
  n_prof = 11
  half_w = 0.5 * gouge.width_m
  ys = np.linspace(-half_w, half_w, n_prof)
  zs = config.gouge_profile_z(gouge, ys)
  thick = gouge.blade_thickness_m
  length = gouge.blade_length_m
  bevel_dx = gouge.bevel_length_m
  verts: list[tuple[float, float, float]] = []
  # Ring 0: sharp tip inner/outer (x=0, slightly tapered outside for bevel).
  # Ring 1: bevel heel (x=-bevel_dx).
  # Ring 2: blade rear (x=-length).
  for x_pos, t_cur in (
      (0.0, 0.15 * thick),
      (-bevel_dx, thick),
      (-length, thick),
  ):
    for y_val, z_val in zip(ys, zs, strict=True):
      verts.append((x_pos, float(y_val), float(z_val)))
    for y_val, z_val in zip(ys, zs, strict=True):
      verts.append((x_pos, float(y_val), float(z_val - t_cur)))
  ring_stride = 2 * n_prof
  faces: list[tuple[int, int, int]] = []
  for r_idx in range(2):
    a = r_idx * ring_stride
    b = (r_idx + 1) * ring_stride
    for j in range(n_prof - 1):
      # Inner flute face (+Z upward).
      faces.append((a + j, b + j, b + j + 1))
      faces.append((a + j, b + j + 1, a + j + 1))
      # Outer bevel/back face (-Z downward).
      faces.append((a + n_prof + j, b + n_prof + j + 1, b + n_prof + j))
      faces.append((a + n_prof + j, a + n_prof + j + 1, b + n_prof + j + 1))
    # Left/right rim caps.
    for edge in (0, n_prof - 1):
      faces.append((a + edge, a + n_prof + edge, b + n_prof + edge))
      faces.append((a + edge, b + n_prof + edge, b + edge))
  # Close front and rear thin strips.
  for r_idx in (0, 2):
    a = r_idx * ring_stride
    for j in range(n_prof - 1):
      if r_idx == 0:
        faces.append((a + j, a + j + 1, a + n_prof + j + 1))
        faces.append((a + j, a + n_prof + j + 1, a + n_prof + j))
      else:
        faces.append((a + j, a + n_prof + j + 1, a + j + 1))
        faces.append((a + j, a + n_prof + j, a + n_prof + j + 1))
  return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def _camera_xyaxes(
    cam_pos: Sequence[float] | np.ndarray,
    target_pos: Sequence[float] | np.ndarray,
    up: Sequence[float] | np.ndarray = (0.0, 0.0, 1.0),
) -> list[float]:
  """Computes MuJoCo camera `xyaxes` pointing from cam_pos toward target_pos."""
  pos = np.asarray(cam_pos, dtype=np.float64)
  tgt = np.asarray(target_pos, dtype=np.float64)
  up_v = np.asarray(up, dtype=np.float64)
  z_axis = pos - tgt
  z_axis /= max(float(np.linalg.norm(z_axis)), 1e-12)
  x_axis = np.cross(up_v, z_axis)
  if float(np.linalg.norm(x_axis)) < 1e-8:
    x_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
  else:
    x_axis /= float(np.linalg.norm(x_axis))
  y_axis = np.cross(z_axis, x_axis)
  return list(x_axis) + list(y_axis)


def _add_tool_geoms(
    tool_body: mujoco.MjsBody,
    gouge: config.GougeSpec,
    tip_pos_in_body: np.ndarray,
    tip_rot_in_body: np.ndarray,
    tcp_offset_tool_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
  """Populates the angled blade mesh, sweep collider, ferrule, and collet."""
  tip_quat = np.zeros(4, dtype=np.float64)
  mujoco.mju_mat2Quat(
      tip_quat, np.asarray(tip_rot_in_body, dtype=np.float64).ravel()
  )
  x_axis = tip_rot_in_body[:, 0]
  # Physical blade/sweep reflect any uncalibrated TCP offset; `blade_tip` stays
  # at the nominal kinematic TCP so controllers must observe/adapt to the error.
  phys_tip = tip_pos_in_body + tip_rot_in_body @ np.asarray(
      tcp_offset_tool_m, dtype=np.float64
  )
  # Visual fluted blade mesh.
  tool_body.add_geom(
      name='gouge_blade_vis',
      type=mujoco.mjtGeom.mjGEOM_MESH,
      meshname='gouge_blade_mesh',
      material='tool_steel',
      pos=phys_tip,
      quat=tip_quat,
      contype=0,
      conaffinity=0,
  )
  # Dedicated shaving-only sweep collider so the blade can flick detached chips.
  sweep_r = float(np.clip(0.32 * gouge.width_m, 0.0005, 0.0022))
  sweep_start = phys_tip - 0.0005 * x_axis
  sweep_end = phys_tip - gouge.blade_length_m * x_axis
  tool_body.add_geom(
      name='blade_sweep',
      type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=list(sweep_start) + list(sweep_end),
      size=[sweep_r, 0.0, 0.0],
      mass=0.0,
      rgba=[0.90, 0.42, 0.22, 0.0],
      group=4,
      contype=_BIT_BLADE_SWEEP,
      conaffinity=_BIT_SHAVING,
      priority=2,
      solref=[0.002, 1.0],
      solimp=[0.95, 0.99, 0.0002, 0.5, 2.0],
  )
  # Steel ferrule / shank behind the fluted blade.
  shank_start = tip_pos_in_body - gouge.blade_length_m * x_axis
  shank_end = shank_start - gouge.shank_length_m * x_axis
  tool_body.add_geom(
      name='gouge_shank',
      type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=list(shank_start) + list(shank_end),
      size=[0.0045, 0.0, 0.0],
      material='tool_ferrule',
      contype=_BIT_TOOL,
      conaffinity=_BIT_TABLE | _BIT_BACKING | _BIT_SHAVING,
  )
  # Rigid keyed aluminum flange collet connecting (0,0,0) to shank_end.
  collet_mid = np.array([0.0, 0.0, gouge.collet_length_m], dtype=np.float64)
  tool_body.add_geom(
      name='collet_base',
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      fromto=[0.0, 0.0, 0.0, 0.0, 0.0, gouge.collet_length_m],
      size=[0.028, 0.0, 0.0],
      material='tool_collet',
      contype=_BIT_TOOL,
      conaffinity=_BIT_TABLE | _BIT_BACKING | _BIT_SHAVING,
  )
  clamp_back = collet_mid - 0.012 * x_axis
  clamp_front = collet_mid + 0.018 * x_axis
  tool_body.add_geom(
      name='collet_clamp',
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      fromto=list(clamp_back) + list(clamp_front),
      size=[0.012, 0.0, 0.0],
      material='tool_collet',
      contype=_BIT_TOOL,
      conaffinity=_BIT_TABLE | _BIT_BACKING | _BIT_SHAVING,
  )
  # Nominal cutting-apex site.
  tool_body.add_site(
      name='blade_tip',
      pos=tip_pos_in_body,
      quat=tip_quat,
      size=[0.0012, 0.0012, 0.0012],
      rgba=[1.0, 0.25, 0.1, 0.9],
      group=4,
  )


def _add_shaving_pool(spec: mujoco.MjSpec, cfg: config.CarvingConfig) -> None:
  """Pre-allocates parked `freejoint` shaving bodies with capsule colliders."""
  for k in range(cfg.max_debris_curls):
    park = [0.35, -0.50 - 0.02 * k, cfg.table_top_z_m - 0.25]
    body = spec.worldbody.add_body(
        name=f'shaving_{k}',
        pos=park,
        mass=1.0e-4,
        ipos=[0.0, 0.0, 0.0],
        inertia=[1.0e-10, 1.0e-10, 1.0e-10],
        gravcomp=1.0,
        sleep=mujoco.mjtSleepPolicy.mjSLEEP_INIT,
    )
    body.add_freejoint(name=f'shaving_jnt_{k}')
    for j in range(cfg.shaving_capsules_per_slot):
      body.add_geom(
          name=f'shaving_{k}_cap_{j}',
          type=mujoco.mjtGeom.mjGEOM_CAPSULE,
          size=[0.0004, 0.0008, 0.0],
          pos=[0.0, 0.0, 0.0],
          quat=[1.0, 0.0, 0.0, 0.0],
          mass=0.0,
          rgba=[0.85, 0.80, 0.72, 0.0],
          group=4,
          # Compile with active collision bits so MuJoCo includes every capsule
          # in `body_bvhadr`; `park_all_shavings()` disables them post-compile.
          contype=_BIT_SHAVING,
          conaffinity=_SHAVING_AFFINITY,
          condim=3,
          priority=1,
          friction=[0.65, 0.005, 0.0005],
          solref=[0.003, 1.0],
          solimp=[0.95, 0.99, 0.0002, 0.5, 2.0],
          fluid_ellipsoid=1,
          fluid_coefs=[1.2, 0.35, 1.5, 0.0, 0.0],
      )


def _add_ribbon_skin(
    spec: mujoco.MjSpec,
    name: str,
    num_curls: int,
    nodes_per_curl: int,
    material_name: str,
    bone_names: Sequence[str] = ('block',),
) -> None:
  """Adds a pre-allocated `<skin>` bound either to `block` or per-slot bodies."""
  texcoords, faces = carving_physics.build_ribbon_skin_topology(
      num_curls, nodes_per_curl
  )
  n_verts = len(texcoords)
  n_bones = len(bone_names)
  if n_bones == 1:
    init_verts = np.tile(
        np.array([0.0, 0.0, -0.006], dtype=np.float32), (n_verts, 1)
    )
    vertid = [list(range(n_verts))]
    vertweight = [[1.0] * n_verts]
  else:
    if n_bones != num_curls:
      raise ValueError(
          f'Expected 1 or {num_curls} bone names for {name}, got {n_bones}.'
      )
    init_verts = np.zeros((n_verts, 3), dtype=np.float32)
    stride = nodes_per_curl * _RIBBON_RING_VERTS
    vertid = [list(range(k * stride, (k + 1) * stride)) for k in range(n_bones)]
    vertweight = [[1.0] * stride for _ in range(n_bones)]
  spec.add_skin(
      name=name,
      material=material_name,
      group=0,
      vert=init_verts.ravel().tolist(),
      texcoord=texcoords.ravel().tolist(),
      face=faces.ravel().tolist(),
      bindpos=[0.0, 0.0, 0.0] * n_bones,
      bindquat=[1.0, 0.0, 0.0, 0.0] * n_bones,
      bodyname=list(bone_names),
      vertid=vertid,
      vertweight=vertweight,
  )


def default_tip_frame_in_body(
    gouge: config.GougeSpec,
) -> tuple[np.ndarray, np.ndarray]:
  """Returns nominal `(tip_pos, tip_rot)` in the collet/tool body frame.

  At a downward-pointing flange pose (such as `fr3_link7` at its ready pose),
  the flange has `R_f = diag(+1, -1, -1)` in world
  (`+Z_f` down, `+X_f` forward, `+Y_f` right), so `y_t = -Y_f` aligns `+Y_tool`
  with `+Y_world` (left) and `z_t = (+cos, 0, -sin)` points `+Z_tool` upward
  out of the open concave flute.

  Args:
    gouge: Gouge geometry specification.
  """
  tilt = gouge.flange_tilt_rad
  tip_rot_in_body = np.array(
      [
          [math.sin(tilt), 0.0, math.cos(tilt)],
          [0.0, -1.0, 0.0],
          [math.cos(tilt), 0.0, -math.sin(tilt)],
      ],
      dtype=np.float64,
  )
  reach = gouge.shank_length_m + gouge.blade_length_m
  tip_pos_in_body = (
      np.array([0.0, 0.0, gouge.collet_length_m], dtype=np.float64)
      + reach * tip_rot_in_body[:, 0]
  )
  return tip_pos_in_body, tip_rot_in_body


def add_gouge_tool_assets(spec: mujoco.MjSpec, gouge: config.GougeSpec) -> None:
  """Ensures tool materials and the procedural blade mesh exist on `spec`."""
  if spec.material('tool_steel') is None:
    spec.add_material(
        name='tool_steel',
        rgba=[0.84, 0.86, 0.90, 1.0],
        metallic=0.85,
        roughness=0.20,
    )
  if spec.material('tool_ferrule') is None:
    spec.add_material(
        name='tool_ferrule',
        rgba=[0.72, 0.58, 0.28, 1.0],
        metallic=0.7,
        roughness=0.35,
    )
  if spec.material('tool_collet') is None:
    spec.add_material(
        name='tool_collet',
        rgba=[0.22, 0.36, 0.56, 1.0],
        metallic=0.45,
        roughness=0.38,
    )
  if spec.mesh('gouge_blade_mesh') is None:
    blade_verts, blade_faces = _build_gouge_blade_mesh(gouge)
    spec.add_mesh(
        name='gouge_blade_mesh',
        uservert=blade_verts.ravel().tolist(),
        userface=blade_faces.ravel().tolist(),
    )


def attach_gouge_tool(
    spec: mujoco.MjSpec,
    parent_body: mujoco.MjsBody,
    gouge: config.GougeSpec,
    *,
    pos: Sequence[float] = (0.0, 0.0, 0.0),
    quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    ipos: Sequence[float] = (0.02, 0.0, 0.04),
    tcp_offset_tool_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    gravcomp: float = 1.0,
    add_freejoint: bool = False,
    add_wrist_cam: bool = False,
) -> mujoco.MjsBody:
  """Attaches the keyed collet, ferrule, blade, and `blade_tip` site to `spec`."""
  add_gouge_tool_assets(spec, gouge)
  tip_pos_in_body, tip_rot_in_body = default_tip_frame_in_body(gouge)
  tool_body = parent_body.add_body(
      name='tool_body',
      pos=list(pos),
      quat=list(quat),
      mass=gouge.tool_mass_kg,
      ipos=list(ipos),
      inertia=[0.0002, 0.0002, 0.0001],
      gravcomp=gravcomp,
  )
  if add_freejoint:
    tool_body.add_freejoint(name='tool_free')
  _add_tool_geoms(
      tool_body,
      gouge,
      tip_pos_in_body,
      tip_rot_in_body,
      tcp_offset_tool_m,
  )
  if add_wrist_cam:
    # Mount on the dorsal (flute) side of the flange so the camera stays well
    # above the block at shallow cutting pitches and views the open flute,
    # cutting apex, active curl, and upcoming transfer guide ahead.
    wrist_pos = tip_pos_in_body + tip_rot_in_body @ np.array(
        [-0.050, -0.028, 0.056], dtype=np.float64
    )
    wrist_target = tip_pos_in_body + 0.015 * tip_rot_in_body[:, 0]
    tool_body.add_camera(
        name='wrist_cam',
        pos=wrist_pos.tolist(),
        xyaxes=_camera_xyaxes(wrist_pos, wrist_target, tip_rot_in_body[:, 2]),
        fovy=52.0,
    )
  return tool_body


def add_shaving_pool_and_skin(
    spec: mujoco.MjSpec, cfg: config.CarvingConfig
) -> None:
  """Adds pooled `freejoint` shaving bodies and `debris_curls_skin` to `spec`."""
  _add_shaving_pool(spec, cfg)
  if cfg.max_debris_curls > 0:
    _add_ribbon_skin(
        spec,
        'debris_curls_skin',
        num_curls=cfg.max_debris_curls,
        nodes_per_curl=cfg.debris_nodes_per_curl,
        material_name='ribbon_mat',
        bone_names=[f'shaving_{k}' for k in range(cfg.max_debris_curls)],
    )


def build_arena_spec(
    cfg: config.CarvingConfig,
    block: carving_physics.BlockState,
    *,
    include_shaving_pool: bool = True,
    include_camera_arm: bool = True,
) -> mujoco.MjSpec:
  """Constructs the robot-free `MjSpec` for the carving workbench and block."""
  if cfg.texels_per_cell < 1:
    raise ValueError(
        f'texels_per_cell must be >= 1, got {cfg.texels_per_cell!r}.'
    )
  spec = mujoco.MjSpec()
  spec.modelname = f'printmaking_{cfg.substrate.name}_{cfg.gouge.name}'
  spec.compiler.degree = True
  spec.option.timestep = cfg.timestep_s
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  spec.option.impratio = 5.0
  spec.option.density = 1.2
  spec.option.viscosity = 1.8e-5
  spec.option.enableflags |= int(mujoco.mjtEnableBit.mjENBL_SLEEP)
  spec.visual.global_.offwidth = 1280
  spec.visual.global_.offheight = 720
  spec.visual.quality.shadowsize = 4096
  spec.visual.map.znear = 0.01
  spec.visual.map.shadowclip = 0.36
  spec.stat.center = [cfg.block_center_xy_m[0] * 0.5, 0.0, 0.25]
  spec.stat.extent = 1.0
  spec.memory = 128 * 1024 * 1024

  # Skybox, table, pedestal, and two-tone ribbon materials.
  spec.add_texture(
      name='skybox',
      type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
      rgb1=[0.78, 0.80, 0.84],
      rgb2=[0.52, 0.55, 0.60],
      width=128,
      height=128,
  )
  spec.add_material(
      name='table_mat', rgba=[0.72, 0.70, 0.66, 1.0], roughness=0.78
  )
  spec.add_material(
      name='ft_mat', rgba=[0.28, 0.30, 0.34, 1.0], metallic=0.6, roughness=0.35
  )
  spec.add_material(
      name='platen_mat',
      rgba=[0.76, 0.78, 0.80, 1.0],
      metallic=0.7,
      roughness=0.32,
  )
  spec.add_material(
      name='bezel_mat', rgba=[0.20, 0.21, 0.23, 1.0], roughness=0.55
  )
  spec.add_material(
      name='cam_proxy_mat', rgba=[0.18, 0.18, 0.20, 1.0], roughness=0.45
  )

  # Two-tone ribbon texture (u < 0.5: stained skin; u >= 0.5: raw cut core).
  spec.add_texture(
      name='ribbon_two_tone',
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
      rgb1=list(cfg.substrate.core_rgb),
      width=16,
      height=4,
  )
  rib_mat = spec.add_material(name='ribbon_mat', roughness=0.65, specular=0.15)
  rib_mat.textures[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = 'ribbon_two_tone'

  # Workbench top.
  spec.worldbody.add_geom(
      name='table_top',
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.35, 0.0, cfg.table_top_z_m - 0.02],
      size=[0.75, 0.60, 0.02],
      material='table_mat',
      contype=_BIT_TABLE,
      conaffinity=_BIT_TOOL | BIT_ROBOT | _BIT_SHAVING,
  )
  spec.worldbody.add_frame(name=BENCH_SLOT, pos=[0.0, 0.0, cfg.table_top_z_m])

  # Fixed F/T pedestal below the sensing plane (static on world).
  bx, by = cfg.block_center_xy_m
  spec.worldbody.add_geom(
      name='ft_pedestal',
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[bx, by, cfg.table_top_z_m + 0.5 * cfg.ft_sensor_height_m],
      size=[0.042, 0.5 * cfg.ft_sensor_height_m, 0.0],
      material='ft_mat',
      contype=_BIT_TABLE,
      conaffinity=_BIT_TOOL | BIT_ROBOT | _BIT_SHAVING,
  )

  # Jointless child-of-world `block` body so mj_rnePostConstraint includes
  # d->xfrc_applied, rigid backing contacts, and static gravity accurately.
  sub = cfg.substrate
  block_body = spec.worldbody.add_body(
      name='block',
      pos=[bx, by, cfg.block_base_z_m],
      mass=sub.platen_mass_kg,
      ipos=[0.0, 0.0, -0.5 * cfg.platen_height_m],
      inertia=[0.0005, 0.0008, 0.0012],
  )
  block_body.add_site(
      name='ft_sensor_site',
      pos=[0.0, 0.0, -cfg.platen_height_m],
      size=[0.004, 0.004, 0.004],
      rgba=[0.2, 0.9, 0.3, 0.7],
      group=4,
  )
  # Rigid insulated aluminum platen + backing collision slab.
  block_body.add_geom(
      name='platen',
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, 0.0, -0.5 * cfg.platen_height_m],
      size=[
          0.5 * sub.size_x_m + 0.010,
          0.5 * sub.size_y_m + 0.010,
          0.5 * cfg.platen_height_m,
      ],
      material='platen_mat',
      contype=_BIT_BACKING,
      conaffinity=_BIT_TOOL | BIT_ROBOT | _BIT_SHAVING,
  )
  if sub.has_backing and sub.backing_height_m > 0.0:
    block_body.add_geom(
        name='backing_floor',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.5 * sub.backing_height_m],
        size=[
            0.5 * sub.size_x_m,
            0.5 * sub.size_y_m,
            0.5 * sub.backing_height_m,
        ],
        rgba=[*sub.backing_rgb, 1.0],
        contype=_BIT_BACKING,
        conaffinity=_BIT_TOOL | BIT_ROBOT | _BIT_SHAVING,
    )
  # Four slim bezel strips hide outer hfield skirt UV stretching.
  bezel_w = 0.004
  bezel_h = sub.thickness_m + 0.0002
  for label, bpos, bsize in (
      (
          'bezel_nx',
          [-block.half_x_m - bezel_w, 0.0, 0.5 * bezel_h],
          [bezel_w, block.half_y_m + 2 * bezel_w, 0.5 * bezel_h],
      ),
      (
          'bezel_px',
          [block.half_x_m + bezel_w, 0.0, 0.5 * bezel_h],
          [bezel_w, block.half_y_m + 2 * bezel_w, 0.5 * bezel_h],
      ),
      (
          'bezel_ny',
          [0.0, -block.half_y_m - bezel_w, 0.5 * bezel_h],
          [block.half_x_m, bezel_w, 0.5 * bezel_h],
      ),
      (
          'bezel_py',
          [0.0, block.half_y_m + bezel_w, 0.5 * bezel_h],
          [block.half_x_m, bezel_w, 0.5 * bezel_h],
      ),
  ):
    block_body.add_geom(
        name=label,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=bpos,
        size=bsize,
        material='bezel_mat',
        contype=_BIT_BACKING,
        conaffinity=_BIT_TOOL | BIT_ROBOT | _BIT_SHAVING,
    )

  # Tiled shaving-only hfields + matching per-tile dynamic RGB textures.
  for tr in range(block.ntile_y):
    for tc in range(block.ntile_x):
      r0, r1, c0, c1 = block.tile_bounds(tr, tc)
      rn = r1 - r0
      cn = c1 - c0
      x_min = -block.half_x_m + c0 * block.dx_m
      x_max = -block.half_x_m + (c1 - 1) * block.dx_m
      y_min = -block.half_y_m + r0 * block.dy_m
      y_max = -block.half_y_m + (r1 - 1) * block.dy_m
      hf_name = f'tile_hf_{tr}_{tc}'
      tex_name = f'tile_tex_{tr}_{tc}'
      mat_name = f'tile_mat_{tr}_{tc}'
      # Dummy elevation; reset() writes 1.0f after compile to avoid
      # MuJoCo's flat-block (emin == emax -> 0.0) normalization.
      spec.add_hfield(
          name=hf_name,
          nrow=rn,
          ncol=cn,
          size=[
              0.5 * (x_max - x_min),
              0.5 * (y_max - y_min),
              sub.thickness_m,
              sub.base_thickness_m,
          ],
          userdata=np.zeros(rn * cn, dtype=np.float32),
      )
      cell_w = max(1, (cn - 1) * cfg.texels_per_cell)
      cell_h = max(1, (rn - 1) * cfg.texels_per_cell)
      # Pad by 1 texel on every side and shrink texrepeat symmetrically so
      # GL_REPEAT never bleeds 0.5 texel across opposite edges of a tile.
      spec.add_texture(
          name=tex_name,
          type=mujoco.mjtTexture.mjTEXTURE_2D,
          builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
          rgb1=list(sub.skin_rgb),
          width=cell_w + 2,
          height=cell_h + 2,
      )
      mat = spec.add_material(
          name=mat_name,
          texrepeat=[cell_w / (cell_w + 2), cell_h / (cell_h + 2)],
          texuniform=False,
          roughness=0.72,
          specular=0.14,
      )
      mat.textures[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = tex_name
      block_body.add_geom(
          name=f'tile_geom_{tr}_{tc}',
          type=mujoco.mjtGeom.mjGEOM_HFIELD,
          hfieldname=hf_name,
          material=mat_name,
          pos=[0.5 * (x_min + x_max), 0.5 * (y_min + y_max), 0.0],
          contype=_BIT_HFIELD,
          conaffinity=_BIT_SHAVING,
      )

  # Active growing curl `<skin>` bound to `block`.
  _add_ribbon_skin(
      spec,
      'active_curl_skin',
      num_curls=1,
      nodes_per_curl=cfg.max_active_ribbon_nodes,
      material_name='ribbon_mat',
  )

  # 6-axis table F/T sensors (parent/table ON block -> negate on read).
  spec.add_sensor(
      name='block_ft_force',
      type=mujoco.mjtSensor.mjSENS_FORCE,
      objtype=mujoco.mjtObj.mjOBJ_SITE,
      objname='ft_sensor_site',
  )
  spec.add_sensor(
      name='block_ft_torque',
      type=mujoco.mjtSensor.mjSENS_TORQUE,
      objtype=mujoco.mjtObj.mjOBJ_SITE,
      objname='ft_sensor_site',
  )

  if include_shaving_pool:
    add_shaving_pool_and_skin(spec, cfg)

  # Secondary movable camera-arm proxy (solves single-arm occlusion).
  top_z = cfg.block_top_z_m
  if include_camera_arm:
    cam_init_pos = [bx + 0.14, by - 0.14, top_z + 0.13]
    cam_init_quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(
        cam_init_quat,
        np.asarray(
            _lookat_rotmat(cam_init_pos, [bx, by, top_z]), dtype=np.float64
        ).ravel(),
    )
    cam_mount = spec.worldbody.add_body(
        name='camera_arm_mount',
        mocap=True,
        pos=cam_init_pos,
        quat=cam_init_quat,
    )
    cam_mount.add_geom(
        name='camera_proxy_box',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.02],
        size=[0.018, 0.014, 0.012],
        material='cam_proxy_mat',
        # Group 4 keeps the debug proxy from blocking the fixed overhead camera.
        group=4,
        contype=0,
        conaffinity=0,
    )
    cam_mount.add_camera(name='active_cam', pos=[0.0, 0.0, 0.0], fovy=42.0)
  spec.worldbody.add_camera(
      name='overhead',
      pos=[bx, by - 0.015, top_z + 0.195],
      xyaxes=_camera_xyaxes(
          [bx, by - 0.015, top_z + 0.195], [bx, by, top_z], [0.0, 1.0, 0.0]
      ),
      fovy=42.0,
  )
  spec.worldbody.add_camera(
      name='overview',
      pos=[0.30, -1.05, 0.55],
      xyaxes=_camera_xyaxes([0.30, -1.05, 0.55], [0.24, 0.0, 0.24]),
      fovy=46.0,
  )
  spec.worldbody.add_camera(
      name='closeup_side',
      pos=[bx + 0.06, by - 0.11, top_z + 0.065],
      xyaxes=_camera_xyaxes(
          [bx + 0.06, by - 0.11, top_z + 0.065], [bx, by, top_z + 0.002]
      ),
      fovy=36.0,
  )

  # Tight low-angle raking spot light reveals 0.2-1.5 mm groove relief.
  spot_pos = np.array([bx + 0.22, by + 0.24, top_z + 0.09], dtype=np.float64)
  spot_dir = np.array([bx, by, top_z], dtype=np.float64) - spot_pos
  spot_dir /= float(np.linalg.norm(spot_dir))
  spec.worldbody.add_light(
      name='raking_spot',
      type=mujoco.mjtLightType.mjLIGHT_SPOT,
      pos=spot_pos,
      dir=spot_dir,
      cutoff=26.0,
      exponent=4.0,
      castshadow=True,
      diffuse=[0.95, 0.92, 0.88],
      specular=[0.45, 0.45, 0.45],
      ambient=[0.18, 0.18, 0.20],
  )
  spec.worldbody.add_light(
      name='fill_top',
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
      pos=[bx, by, top_z + 0.8],
      dir=[0.0, 0.15, -1.0],
      castshadow=False,
      diffuse=[0.42, 0.44, 0.48],
      specular=[0.10, 0.10, 0.10],
      ambient=[0.12, 0.12, 0.12],
  )
  return spec


def _lookat_rotmat(
    cam_pos: Sequence[float] | np.ndarray,
    target_pos: Sequence[float] | np.ndarray,
    up: Sequence[float] | np.ndarray = (0.0, 0.0, 1.0),
) -> np.ndarray:
  """Returns 3x3 body rotation whose -Z looks from cam_pos to target_pos."""
  xy = _camera_xyaxes(cam_pos, target_pos, up)
  x_ax = np.asarray(xy[:3], dtype=np.float64)
  y_ax = np.asarray(xy[3:], dtype=np.float64)
  z_ax = np.cross(x_ax, y_ax)
  return np.column_stack([x_ax, y_ax, z_ax])


def resolve_tiles(
    model: mujoco.MjModel, block: carving_physics.BlockState
) -> tuple[TileHandle, ...]:
  """Resolves compiled MuJoCo hfield and texture IDs for every block tile."""
  handles: list[TileHandle] = []
  for tr in range(block.ntile_y):
    for tc in range(block.ntile_x):
      r0, r1, c0, c1 = block.tile_bounds(tr, tc)
      hf_id = mujoco.mj_name2id(
          model, mujoco.mjtObj.mjOBJ_HFIELD, f'tile_hf_{tr}_{tc}'
      )
      tex_id = mujoco.mj_name2id(
          model, mujoco.mjtObj.mjOBJ_TEXTURE, f'tile_tex_{tr}_{tc}'
      )
      if hf_id < 0 or tex_id < 0:
        raise ValueError(
            f'Missing tile asset for ({tr}, {tc}): hf={hf_id}, tex={tex_id}.'
        )
      hf_shape = (int(model.hfield_nrow[hf_id]), int(model.hfield_ncol[hf_id]))
      if hf_shape != (r1 - r0, c1 - c0):
        raise ValueError(
            f'Tile hfield ({tr}, {tc}) shape {hf_shape} does not match'
            f' expected {(r1 - r0, c1 - c0)}.'
        )
      x_min = -block.half_x_m + c0 * block.dx_m
      x_max = -block.half_x_m + (c1 - 1) * block.dx_m
      y_min = -block.half_y_m + r0 * block.dy_m
      y_max = -block.half_y_m + (r1 - 1) * block.dy_m
      handles.append(
          TileHandle(
              tr,
              tc,
              r0,
              r1,
              c0,
              c1,
              hf_id,
              tex_id,
              x_min,
              x_max,
              y_min,
              y_max,
          )
      )
  return tuple(handles)


def resolve_shaving_slots(
    model: mujoco.MjModel, cfg: config.CarvingConfig
) -> tuple[ShavingSlot, ...]:
  """Resolves compiled MuJoCo IDs for every pooled `freejoint` shaving slot."""
  slots: list[ShavingSlot] = []
  for k in range(cfg.max_debris_curls):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'shaving_{k}')
    if bid < 0:
      break
    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, f'shaving_jnt_{k}'
    )
    gids = tuple(
        mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, f'shaving_{k}_cap_{j}'
        )
        for j in range(cfg.shaving_capsules_per_slot)
    )
    tree_id = int(model.body_treeid[bid])
    if jid < 0 or tree_id < 0 or any(g < 0 for g in gids):
      raise ValueError(f'Incomplete shaving slot {k} in compiled model.')
    if int(model.jnt_type[jid]) != int(mujoco.mjtJoint.mjJNT_FREE):
      raise ValueError(f'shaving_jnt_{k} must be a freejoint.')
    park = np.array(
        [0.35, -0.50 - 0.02 * k, cfg.table_top_z_m - 0.25],
        dtype=np.float64,
    )
    slots.append(
        ShavingSlot(
            slot=k,
            body_id=bid,
            qpos_adr=int(model.jnt_qposadr[jid]),
            dof_adr=int(model.jnt_dofadr[jid]),
            tree_id=tree_id,
            geom_ids=gids,
            park_pos=park,
        )
    )
  return tuple(slots)


def park_all_shavings(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    shaving_slots: Sequence[ShavingSlot],
    scratch: mujoco.MjData,
    *,
    shaving_active: np.ndarray | None = None,
    shaving_masses_kg: np.ndarray | None = None,
) -> None:
  """Disables and parks every pooled `freejoint` shaving below the table.

  Mutates `mj_model` directly (bypassing `reaf-sim`'s `TorchWrapper` so
  `mj_setConst` runs on `scratch` without waking sleeping trees or cloning full
  `tex_data`), so every field modified by `spawn_shaving_in_model` is restored
  here before calling `mj_setConst`.

  Args:
    model: Compiled CPU `MjModel` owning the pooled shaving bodies.
    data: Live `MjData` whose shaving `qpos`, `qvel`, and `xfrc_applied` reset.
    shaving_slots: Resolved handles for the pooled shaving slots.
    scratch: Scratch `MjData` sized for `model`, passed to `mj_setConst`.
    shaving_active: Optional boolean activity mask cleared in place.
    shaving_masses_kg: Optional per-slot mass array zeroed in place.
  """
  inv_m = 1.0 / 1.0e-4
  inv_i = 1.0 / 1.0e-10
  for s in shaving_slots:
    data.qpos[s.qpos_adr : s.qpos_adr + 3] = s.park_pos
    data.qpos[s.qpos_adr + 3 : s.qpos_adr + 7] = (1.0, 0.0, 0.0, 0.0)
    data.qvel[s.dof_adr : s.dof_adr + 6] = 0.0
    data.xfrc_applied[s.body_id, :] = 0.0
    model.body_mass[s.body_id] = 1.0e-4
    model.body_inertia[s.body_id, :] = 1.0e-10
    model.body_ipos[s.body_id, :] = 0.0
    model.body_iquat[s.body_id, :] = (1.0, 0.0, 0.0, 0.0)
    model.body_gravcomp[s.body_id] = 1.0
    model.body_invweight0[s.body_id, 0] = inv_m
    model.body_invweight0[s.body_id, 1] = inv_i
    model.dof_invweight0[s.dof_adr : s.dof_adr + 3] = inv_m
    model.dof_invweight0[s.dof_adr + 3 : s.dof_adr + 6] = inv_i
    model.body_contype[s.body_id] = 0
    model.body_conaffinity[s.body_id] = 0
    for gid in s.geom_ids:
      model.geom_pos[gid, :] = 0.0
      model.geom_quat[gid, :] = (1.0, 0.0, 0.0, 0.0)
      model.geom_size[gid, :] = (0.0004, 0.0008, 0.0)
      model.geom_contype[gid] = 0
      model.geom_conaffinity[gid] = 0
      model.geom_fluid[gid, 0] = 0.0
      model.geom_fluid[gid, 6:12] = 0.0
  if shaving_active is not None:
    shaving_active.fill(False)
  if shaving_masses_kg is not None:
    shaving_masses_kg.fill(0.0)
  if shaving_slots:
    mujoco.mj_setConst(model, scratch)


def wake_active_shavings(
    data: mujoco.MjData,
    shaving_slots: Sequence[ShavingSlot],
    shaving_active: np.ndarray,
) -> None:
  """Marks all active sleeping shaving islands for wake on the next step."""
  for s in shaving_slots:
    if shaving_active[s.slot] and data.tree_asleep[s.tree_id] >= 0:
      data.tree_awake[s.tree_id] = 1


def spawn_shaving_in_model(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scratch: mujoco.MjData,
    block: carving_physics.BlockState,
    ribbons: carving_physics.RibbonCurlState,
    cfg: config.CarvingConfig,
    block_body_id: int,
    debris_skin_id: int,
    shaving_slots: Sequence[ShavingSlot],
    shaving: carving_physics.SpawnedShaving,
    *,
    init_vel_world: np.ndarray | None = None,
    init_omega_world: np.ndarray | None = None,
) -> float | None:
  """Activates a pooled `freejoint` shaving with exact mass and colliders."""
  if not 0 <= shaving.slot < len(shaving_slots):
    return None
  slot = shaving_slots[shaving.slot]
  bpos = data.xpos[block_body_id]
  brot = data.xmat[block_body_id].reshape(3, 3)
  c_w = bpos[None, :] + (brot @ shaving.centers_b.T).T
  n_w = (brot @ shaving.normals_b.T).T
  left_w = brot @ shaving.left_b

  n_pts = len(c_w)
  seg = np.linalg.norm(np.diff(c_w, axis=0), axis=1)
  ds = np.zeros(n_pts, dtype=np.float64)
  if n_pts > 1:
    ds[:-1] += 0.5 * seg
    ds[1:] += 0.5 * seg
  else:
    ds[0] = 1.0
  weights = np.maximum(ds * np.maximum(shaving.widths_m, 1e-4), 1e-12)
  mass_kg = max(float(shaving.mass_kg), cfg.shaving_min_mass_kg)
  m_i = mass_kg * (weights / weights.sum())
  com_w = (m_i[:, None] * c_w).sum(axis=0) / mass_kg
  rel = c_w - com_w[None, :]
  r2 = np.sum(rel * rel, axis=1)
  inertia_w = (
      np.eye(3, dtype=np.float64) * float(np.dot(m_i, r2))
      - (rel * m_i[:, None]).T @ rel
  )
  mean_w = float(np.mean(shaving.widths_m))
  i_iso = mass_kg * (0.25 * mean_w * mean_w + 9.0e-8) / 3.0
  inertia_w += np.eye(3, dtype=np.float64) * i_iso
  evals, evecs = np.linalg.eigh(inertia_w)
  evals = np.maximum(evals, max(1.0e-12, mass_kg * 1.0e-8))
  if np.linalg.det(evecs) < 0.0:
    evecs[:, 2] *= -1.0

  radii = np.clip(0.28 * shaving.widths_m, 0.00025, 0.00080)
  floor_b, in_b = block.bilinear_sample(
      shaving.centers_b[:, 0], shaving.centers_b[:, 1]
  )
  if np.any(in_b):
    floor_w = float(bpos[2]) + floor_b[in_b]
    pen = float((floor_w + radii[in_b] + 0.00015 - c_w[in_b, 2]).max())
    if pen > 0.0:
      com_w[2] += pen

  c_l = rel @ evecs
  n_l = n_w @ evecs
  left_l = left_w @ evecs
  quat_w = np.zeros(4, dtype=np.float64)
  mujoco.mju_mat2Quat(quat_w, evecs.ravel())
  data.qpos[slot.qpos_adr : slot.qpos_adr + 3] = com_w
  data.qpos[slot.qpos_adr + 3 : slot.qpos_adr + 7] = quat_w
  data.qvel[slot.dof_adr : slot.dof_adr + 3] = (
      np.zeros(3, dtype=np.float64)
      if init_vel_world is None
      else np.asarray(init_vel_world, dtype=np.float64)
  )
  # MuJoCo stores mjJNT_FREE angular velocity in the body-local frame.
  data.qvel[slot.dof_adr + 3 : slot.dof_adr + 6] = (
      np.zeros(3, dtype=np.float64)
      if init_omega_world is None
      else evecs.T @ np.asarray(init_omega_world, dtype=np.float64)
  )
  data.xfrc_applied[slot.body_id, :] = 0.0

  model.body_mass[slot.body_id] = mass_kg
  model.body_inertia[slot.body_id, :] = evals
  model.body_ipos[slot.body_id, :] = 0.0
  model.body_iquat[slot.body_id, :] = (1.0, 0.0, 0.0, 0.0)
  model.body_gravcomp[slot.body_id] = 0.0
  inv_m = 1.0 / mass_kg
  inv_i = float(np.mean(1.0 / evals))
  model.body_invweight0[slot.body_id, 0] = inv_m
  model.body_invweight0[slot.body_id, 1] = inv_i
  model.dof_invweight0[slot.dof_adr : slot.dof_adr + 3] = inv_m
  model.dof_invweight0[slot.dof_adr + 3 : slot.dof_adr + 6] = inv_i

  k_caps = len(slot.geom_ids)
  knots = np.linspace(0, n_pts - 1, k_caps + 1).astype(np.int32)
  q_cap = np.zeros(4, dtype=np.float64)
  for j, gid in enumerate(slot.geom_ids):
    i0, i1 = int(knots[j]), int(knots[j + 1])
    pa, pb = c_l[i0], c_l[i1]
    mid = 0.5 * (pa + pb)
    diff = pb - pa
    length = float(np.linalg.norm(diff))
    rad = float(np.clip(0.5 * (radii[i0] + radii[i1]), 0.00025, 0.00080))
    if length < 1e-6:
      half_len = 1.0e-4
      q_cap[:] = (1.0, 0.0, 0.0, 0.0)
    else:
      half_len = 0.5 * length
      mujoco.mju_quatZ2Vec(q_cap, diff / length)
    model.geom_pos[gid, :] = mid
    model.geom_quat[gid, :] = q_cap
    model.geom_size[gid, :] = (rad, half_len, 0.0)
    model.geom_rbound[gid] = half_len + rad
    model.geom_contype[gid] = _BIT_SHAVING
    model.geom_conaffinity[gid] = _SHAVING_AFFINITY
    model.geom_fluid[gid, 0] = 1.0
    model.geom_fluid[gid, 6:12] = 0.0
  model.body_contype[slot.body_id] = _BIT_SHAVING
  model.body_conaffinity[slot.body_id] = _SHAVING_AFFINITY
  # Recompute geom_aabb, body BVH AABBs, invweight0, and fluid added mass on a
  # scratch MjData so `data` (including sleep states) stays intact.
  mujoco.mj_setConst(model, scratch)

  ribbons.set_slot_local_ribbon(
      shaving.slot, c_l, n_l, left_l, shaving.widths_m
  )
  if debris_skin_id >= 0:
    d_adr = int(model.skin_vertadr[debris_skin_id])
    stride = ribbons.debris_nodes * _RIBBON_RING_VERTS
    s0 = shaving.slot * stride
    model.skin_vert[d_adr + s0 : d_adr + s0 + stride] = ribbons.debris_verts[
        s0 : s0 + stride
    ]
  if data.tree_asleep[slot.tree_id] >= 0:
    data.tree_awake[slot.tree_id] = 1
  # Refresh body/geom poses immediately (and wake the perturbed sleeping tree)
  # so same-substep camera renders never draw the shaving at its parked pose.
  mujoco.mj_kinematics(model, data)
  return mass_kg


def sync_dirty_hfields_cpu(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    block: carving_physics.BlockState,
    tiles: Sequence[TileHandle],
    block_body_id: int,
    shaving_slots: Sequence[ShavingSlot],
    shaving_active: np.ndarray,
) -> list[int]:
  """Copies dirty heightfield tiles into `model.hfield_data` for collision."""
  dirty = block.hfield_dirty_tiles
  if not dirty.any():
    return []
  inv_top = np.float32(1.0 / max(block.substrate.thickness_m, 1e-6))
  zero_f32 = np.float32(0.0)
  one_f32 = np.float32(1.0)
  bpos = data.xpos[block_body_id]
  has_active = bool(shaving_active.any())
  hf_data = model.hfield_data
  hf_adr_arr = model.hfield_adr
  ntile_x = block.ntile_x
  dirty_r, dirty_c = dirty.nonzero()
  synced: list[int] = []
  for tr_np, tc_np in zip(dirty_r, dirty_c):
    tr = int(tr_np)
    tc = int(tc_np)
    idx = tr * ntile_x + tc
    tile = tiles[idx]
    patch_h = block.height_m[tile.r0 : tile.r1, tile.c0 : tile.c1]
    norm_h = patch_h * inv_top
    np.maximum(norm_h, zero_f32, out=norm_h)
    np.minimum(norm_h, one_f32, out=norm_h)
    hf_id = tile.hfield_id
    if hf_id < 0:
      raise ValueError(f'Invalid tile hfield_id {hf_id}.')
    hf_adr = int(hf_adr_arr[hf_id])
    hf_n = int(model.hfield_nrow[hf_id] * model.hfield_ncol[hf_id])
    if hf_adr < 0 or hf_n != norm_h.size:
      raise ValueError(
          f'Tile hfield {hf_id} size mismatch: {norm_h.size} != {hf_n}.'
      )
    hf_data[hf_adr : hf_adr + norm_h.size] = norm_h.ravel()
    block.mark_hfield_tile_clean(tr, tc)
    synced.append(idx)
    if has_active:
      for s in shaving_slots:
        if shaving_active[s.slot] and data.tree_asleep[s.tree_id] >= 0:
          sx = float(data.xpos[s.body_id, 0] - bpos[0])
          sy = float(data.xpos[s.body_id, 1] - bpos[1])
          if (
              tile.x_min_b - 0.01 <= sx <= tile.x_max_b + 0.01
              and tile.y_min_b - 0.01 <= sy <= tile.y_max_b + 0.01
          ):
            data.tree_awake[s.tree_id] = 1
  return synced


def paint_ribbon_texture(
    model: mujoco.MjModel,
    ribbon_tex_id: int,
    substrate: config.SubstrateSpec,
) -> None:
  """Paints left half = stained skin, right half = freshly cut core."""
  if ribbon_tex_id < 0:
    return
  w = int(model.tex_width[ribbon_tex_id])
  h = int(model.tex_height[ribbon_tex_id])
  nch = int(model.tex_nchannel[ribbon_tex_id])
  adr = int(model.tex_adr[ribbon_tex_id])
  skin_u8 = np.clip(
      np.round(np.asarray(substrate.skin_rgb) * 255), 0, 255
  ).astype(np.uint8)
  core_u8 = np.clip(
      np.round(np.asarray(substrate.core_rgb) * 255), 0, 255
  ).astype(np.uint8)
  buf = np.zeros((h, w, nch), dtype=np.uint8)
  buf[:, : w // 2, :3] = skin_u8
  buf[:, w // 2 :, :3] = core_u8
  if nch == 4:
    buf[:, :, 3] = 255
  model.tex_data[adr : adr + h * w * nch] = buf.ravel()


def sync_visuals_cpu(
    model: mujoco.MjModel,
    block: carving_physics.BlockState,
    ribbons: carving_physics.RibbonCurlState,
    cfg: config.CarvingConfig,
    tiles: Sequence[TileHandle],
    active_skin_id: int,
    debris_skin_id: int,
    *,
    guide_mask: np.ndarray | None = None,
) -> list[int]:
  """Syncs `<skin>` verts and dirty tile hfields/textures into CPU `model`."""
  if cfg.texels_per_cell < 1:
    raise ValueError(
        f'texels_per_cell must be >= 1, got {cfg.texels_per_cell!r}.'
    )
  if active_skin_id >= 0:
    a_adr = int(model.skin_vertadr[active_skin_id])
    a_num = int(model.skin_vertnum[active_skin_id])
    model.skin_vert[a_adr : a_adr + a_num] = ribbons.active_verts
  if debris_skin_id >= 0:
    d_adr = int(model.skin_vertadr[debris_skin_id])
    d_num = int(model.skin_vertnum[debris_skin_id])
    model.skin_vert[d_adr : d_adr + d_num] = ribbons.debris_verts

  sub = cfg.substrate
  inv_top = np.float32(1.0 / max(sub.thickness_m, 1e-6))
  skin_u8 = np.asarray(sub.skin_rgb, dtype=np.float32) * 255.0
  core_u8 = np.asarray(sub.core_rgb, dtype=np.float32) * 255.0
  back_u8 = np.asarray(sub.backing_rgb, dtype=np.float32) * 255.0
  guide_tint: np.ndarray | None = None
  if guide_mask is not None:
    luma = (
        0.299 * sub.skin_rgb[0]
        + 0.587 * sub.skin_rgb[1]
        + 0.114 * sub.skin_rgb[2]
    )
    guide_tint = (
        np.array([232.0, 214.0, 148.0], dtype=np.float32)
        if luma < 0.5
        else np.array([58.0, 82.0, 122.0], dtype=np.float32)
    )

  updated_indices: list[int] = []
  for idx, tile in enumerate(tiles):
    if not block.dirty_tiles[tile.tile_r, tile.tile_c]:
      continue
    patch_h = block.height_m[tile.r0 : tile.r1, tile.c0 : tile.c1]
    patch_init = block.initial_height_m[tile.r0 : tile.r1, tile.c0 : tile.c1]
    norm_h = np.clip(patch_h * inv_top, 0.0, 1.0)
    hf_id = tile.hfield_id
    if hf_id < 0:
      raise ValueError(f'Invalid tile hfield_id {hf_id}.')
    hf_adr = int(model.hfield_adr[hf_id])
    hf_n = int(model.hfield_nrow[hf_id] * model.hfield_ncol[hf_id])
    if hf_adr < 0 or hf_n != norm_h.size:
      raise ValueError(
          f'Tile hfield {hf_id} size mismatch: {norm_h.size} != {hf_n}.'
      )
    model.hfield_data[hf_adr : hf_adr + norm_h.size] = norm_h.ravel()

    cell_h = 0.25 * (
        patch_h[:-1, :-1]
        + patch_h[:-1, 1:]
        + patch_h[1:, :-1]
        + patch_h[1:, 1:]
    )
    cell_init_h = 0.25 * (
        patch_init[:-1, :-1]
        + patch_init[:-1, 1:]
        + patch_init[1:, :-1]
        + patch_init[1:, 1:]
    )
    pad_h = np.pad(cell_h, 1, mode='edge')
    neigh_mean = 0.25 * (
        pad_h[:-2, 1:-1] + pad_h[2:, 1:-1] + pad_h[1:-1, :-2] + pad_h[1:-1, 2:]
    )
    cavity = np.clip((neigh_mean - cell_h) / 0.00035, 0.0, 1.0)
    depth = np.maximum(0.0, cell_init_h - cell_h)
    depth_shade = np.clip(depth / max(sub.thickness_m, 1e-6), 0.0, 1.0)
    ao = 1.0 - 0.35 * cavity - 0.18 * depth_shade

    is_core = depth >= np.float32(sub.skin_thickness_m)
    base_rgb = np.where(is_core[:, :, None], core_u8, skin_u8)
    if guide_mask is not None and guide_tint is not None:
      g_patch = np.clip(
          guide_mask[tile.r0 : tile.r1 - 1, tile.c0 : tile.c1 - 1].astype(
              np.float32
          ),
          0.0,
          1.0,
      )
      alpha = np.where(is_core, np.float32(0.0), np.float32(0.70) * g_patch)
      base_rgb = base_rgb * (1.0 - alpha[:, :, None]) + guide_tint * (
          alpha[:, :, None]
      )
    rgb = base_rgb * ao[:, :, None]
    if sub.has_backing and sub.backing_height_m > 0.0:
      is_back = cell_h <= np.float32(sub.backing_height_m + 0.00008)
      rgb = np.where(is_back[:, :, None], back_u8 * ao[:, :, None], rgb)
    if cfg.texels_per_cell > 1:
      k = cfg.texels_per_cell
      rgb = np.repeat(np.repeat(rgb, k, axis=0), k, axis=1)
    # Flip Y (MuJoCo planar UV maps y=+s1 to row 0) and pad 1-texel apron.
    rgb_padded = np.pad(rgb[::-1, :, :], ((1, 1), (1, 1), (0, 0)), mode='edge')
    rgb_u8 = np.clip(np.round(rgb_padded), 0, 255).astype(np.uint8)
    tid = tile.texture_id
    if tid < 0:
      raise ValueError(f'Invalid tile texture_id {tid}.')
    t_adr = int(model.tex_adr[tid])
    tex_shape = (int(model.tex_height[tid]), int(model.tex_width[tid]))
    if t_adr < 0 or rgb_u8.shape[:2] != tex_shape:
      raise ValueError(
          f'Tile texture {tid} shape mismatch: {rgb_u8.shape[:2]} !='
          f' {tex_shape} (adr={t_adr}).'
      )
    nch = int(model.tex_nchannel[tid])
    if nch == 3:
      model.tex_data[t_adr : t_adr + rgb_u8.size] = rgb_u8.ravel()
    elif nch == 4:
      rgba = np.empty((*rgb_u8.shape[:2], 4), dtype=np.uint8)
      rgba[:, :, :3] = rgb_u8
      rgba[:, :, 3] = 255
      model.tex_data[t_adr : t_adr + rgba.size] = rgba.ravel()
    else:
      raise ValueError(f'Unsupported tex_nchannel={nch} for texture {tid}.')
    block.mark_tile_clean(tile.tile_r, tile.tile_c)
    updated_indices.append(idx)
  return updated_indices


def upload_tiles_to_renderer(
    model: mujoco.MjModel,
    renderer: mujoco.Renderer,
    tiles: Sequence[TileHandle],
    tile_indices: Sequence[int],
    *,
    ribbon_tex_id: int | None = None,
) -> bool:
  """Uploads tile hfields/textures under `renderer`; returns `True` if done."""
  need_ribbon = ribbon_tex_id is not None and ribbon_tex_id >= 0
  if not tile_indices and not need_ribbon:
    return True
  # pylint: disable=protected-access
  gl_ctx = renderer._gl_context  # pyrefly: ignore[missing-attribute]
  mjr_ctx = renderer._mjr_context  # pyrefly: ignore[missing-attribute]
  # pylint: enable=protected-access
  if mjr_ctx is None:
    return False
  max_tex = min(int(model.ntex), int(mjr_ctx.ntexture))
  max_hf = min(int(model.nhfield), int(mjr_ctx.rangeHField))
  for idx in tile_indices:
    tile = tiles[idx]
    if not (0 <= tile.hfield_id < max_hf and 0 <= tile.texture_id < max_tex):
      raise ValueError(
          f'Tile ({tile.tile_r}, {tile.tile_c}) IDs out of range for renderer:'
          f' hf={tile.hfield_id} (max {max_hf}),'
          f' tex={tile.texture_id} (max {max_tex}).'
      )
  if need_ribbon:
    assert ribbon_tex_id is not None
    if ribbon_tex_id >= max_tex:
      raise ValueError(
          f'ribbon_tex_id {ribbon_tex_id} out of range [0, {max_tex}).'
      )
  if gl_ctx is not None:
    gl_ctx.make_current()
  for idx in tile_indices:
    tile = tiles[idx]
    mujoco.mjr_uploadHField(model, mjr_ctx, tile.hfield_id)
    mujoco.mjr_uploadTexture(model, mjr_ctx, tile.texture_id)
  if need_ribbon:
    assert ribbon_tex_id is not None
    mujoco.mjr_uploadTexture(model, mjr_ctx, ribbon_tex_id)
  return True


def copy_dynamic_model_fields(
    src_model: mujoco.MjModel,
    dst_model: mujoco.MjModel,
    *,
    tiles: Sequence[TileHandle] = (),
    ribbon_tex_id: int = -1,
    active_skin_id: int = -1,
    debris_skin_id: int = -1,
    shaving_slots: Sequence[ShavingSlot] = (),
) -> None:
  """Copies runtime-mutated carving and shaving arrays from `src` to `dst`."""
  for tile in tiles:
    hf_id = tile.hfield_id
    tid = tile.texture_id
    if hf_id < 0 or tid < 0:
      raise ValueError(f'Invalid tile IDs: hf={hf_id}, tex={tid}.')
    hf_adr = int(src_model.hfield_adr[hf_id])
    hf_n = int(src_model.hfield_nrow[hf_id] * src_model.hfield_ncol[hf_id])
    dst_hf_adr = int(dst_model.hfield_adr[hf_id])
    dst_hf_n = int(dst_model.hfield_nrow[hf_id] * dst_model.hfield_ncol[hf_id])
    if hf_adr < 0 or dst_hf_adr < 0 or hf_n != dst_hf_n:
      raise ValueError(f'Hfield {hf_id} mismatch between src and dst models.')
    dst_model.hfield_data[dst_hf_adr : dst_hf_adr + hf_n] = (
        src_model.hfield_data[hf_adr : hf_adr + hf_n]
    )
    t_adr = int(src_model.tex_adr[tid])
    t_n = int(
        src_model.tex_width[tid]
        * src_model.tex_height[tid]
        * src_model.tex_nchannel[tid]
    )
    dst_t_adr = int(dst_model.tex_adr[tid])
    dst_t_n = int(
        dst_model.tex_width[tid]
        * dst_model.tex_height[tid]
        * dst_model.tex_nchannel[tid]
    )
    if t_adr < 0 or dst_t_adr < 0 or t_n != dst_t_n:
      raise ValueError(f'Texture {tid} mismatch between src and dst models.')
    dst_model.tex_data[dst_t_adr : dst_t_adr + t_n] = src_model.tex_data[
        t_adr : t_adr + t_n
    ]

  if ribbon_tex_id >= 0:
    t_adr = int(src_model.tex_adr[ribbon_tex_id])
    t_n = int(
        src_model.tex_width[ribbon_tex_id]
        * src_model.tex_height[ribbon_tex_id]
        * src_model.tex_nchannel[ribbon_tex_id]
    )
    dst_t_adr = int(dst_model.tex_adr[ribbon_tex_id])
    dst_t_n = int(
        dst_model.tex_width[ribbon_tex_id]
        * dst_model.tex_height[ribbon_tex_id]
        * dst_model.tex_nchannel[ribbon_tex_id]
    )
    if t_adr < 0 or dst_t_adr < 0 or t_n != dst_t_n:
      raise ValueError(
          f'Ribbon texture {ribbon_tex_id} mismatch between src and dst models.'
      )
    dst_model.tex_data[dst_t_adr : dst_t_adr + t_n] = src_model.tex_data[
        t_adr : t_adr + t_n
    ]

  for sid in (active_skin_id, debris_skin_id):
    if sid >= 0:
      s_adr = int(src_model.skin_vertadr[sid])
      s_num = int(src_model.skin_vertnum[sid])
      dst_s_adr = int(dst_model.skin_vertadr[sid])
      dst_s_num = int(dst_model.skin_vertnum[sid])
      if s_adr < 0 or dst_s_adr < 0 or s_num != dst_s_num:
        raise ValueError(f'Skin {sid} mismatch between src and dst models.')
      dst_model.skin_vert[dst_s_adr : dst_s_adr + s_num] = src_model.skin_vert[
          s_adr : s_adr + s_num
      ]

  for s in shaving_slots:
    bid = s.body_id
    dst_model.body_mass[bid] = src_model.body_mass[bid]
    dst_model.body_subtreemass[bid] = src_model.body_subtreemass[bid]
    dst_model.body_inertia[bid, :] = src_model.body_inertia[bid, :]
    dst_model.body_ipos[bid, :] = src_model.body_ipos[bid, :]
    dst_model.body_iquat[bid, :] = src_model.body_iquat[bid, :]
    dst_model.body_gravcomp[bid] = src_model.body_gravcomp[bid]
    dst_model.body_invweight0[bid, :] = src_model.body_invweight0[bid, :]
    dst_model.body_contype[bid] = src_model.body_contype[bid]
    dst_model.body_conaffinity[bid] = src_model.body_conaffinity[bid]
    dst_model.dof_invweight0[s.dof_adr : s.dof_adr + 6] = (
        src_model.dof_invweight0[s.dof_adr : s.dof_adr + 6]
    )
    dst_model.dof_length[s.dof_adr : s.dof_adr + 6] = src_model.dof_length[
        s.dof_adr : s.dof_adr + 6
    ]
    for gid in s.geom_ids:
      dst_model.geom_pos[gid, :] = src_model.geom_pos[gid, :]
      dst_model.geom_quat[gid, :] = src_model.geom_quat[gid, :]
      dst_model.geom_sameframe[gid] = src_model.geom_sameframe[gid]
      dst_model.geom_size[gid, :] = src_model.geom_size[gid, :]
      dst_model.geom_rbound[gid] = src_model.geom_rbound[gid]
      dst_model.geom_aabb[gid, :] = src_model.geom_aabb[gid, :]
      dst_model.geom_contype[gid] = src_model.geom_contype[gid]
      dst_model.geom_conaffinity[gid] = src_model.geom_conaffinity[gid]
      dst_model.geom_fluid[gid, :] = src_model.geom_fluid[gid, :]
  if shaving_slots:
    dst_model.body_subtreemass[0] = src_model.body_subtreemass[0]
  if src_model.bvh_aabb.shape == dst_model.bvh_aabb.shape:
    dst_model.bvh_aabb[:] = src_model.bvh_aabb


def estimate_cop_block_xy(
    cfg: config.CarvingConfig,
    ft_force_n: np.ndarray,
    ft_torque_nm: np.ndarray,
    min_downward_force_n: float = 0.5,
) -> tuple[float, float] | None:
  """Estimates 2D center of pressure on the nominal block top plane.

  Solves `(r_p - r_s) x F = T_s` on the horizontal plane `z = z_top` (i.e.
  `dz = platen_height + thickness` above the F/T sensor site):
  `T_x = y*F_z - dz*F_y`, `T_y = dz*F_x - x*F_z`.

  Args:
    cfg: Carving configuration supplying platen height and thickness.
    ft_force_n: Force BY tool ON block in the sensor frame (N).
    ft_torque_nm: Torque BY tool ON block about the sensor site (N*m).
    min_downward_force_n: Minimum `-F_z` required to return a valid CoP.

  Returns:
    `(x_m, y_m)` in block frame, or `None` if `-F_z < min_downward_force_n`.
  """
  fz = float(ft_force_n[2])
  if -fz < min_downward_force_n:
    return None
  dz = cfg.platen_height_m + cfg.substrate.thickness_m
  x_m = (dz * float(ft_force_n[0]) - float(ft_torque_nm[1])) / fz
  y_m = (float(ft_torque_nm[0]) + dz * float(ft_force_n[1])) / fz
  return (x_m, y_m)


def apply_cutting_wrench(
    data: mujoco.MjData,
    block_body_id: int,
    tool_body_id: int,
    wrench: carving_physics.StepWrench,
) -> None:
  """Writes equal-and-opposite wrenches into `data.xfrc_applied` at `xipos`."""
  f_b = wrench.force_on_block_world
  t_b = wrench.torque_on_block_world
  fx = float(f_b[0])
  fy = float(f_b[1])
  fz = float(f_b[2])
  tx = float(t_b[0])
  ty = float(t_b[1])
  tz = float(t_b[2])
  xfrc = data.xfrc_applied
  if (
      fx == 0.0
      and fy == 0.0
      and fz == 0.0
      and tx == 0.0
      and ty == 0.0
      and tz == 0.0
  ):
    xfrc[block_body_id, :] = 0.0
    xfrc[tool_body_id, :] = 0.0
    return
  cp = wrench.contact_point_world
  bx, by, bz = data.xipos[block_body_id]
  ux, uy, uz = data.xipos[tool_body_id]
  rbx = float(cp[0] - bx)
  rby = float(cp[1] - by)
  rbz = float(cp[2] - bz)
  rtx = float(cp[0] - ux)
  rty = float(cp[1] - uy)
  rtz = float(cp[2] - uz)
  xfrc[block_body_id, 0] = fx
  xfrc[block_body_id, 1] = fy
  xfrc[block_body_id, 2] = fz
  xfrc[block_body_id, 3] = tx + rby * fz - rbz * fy
  xfrc[block_body_id, 4] = ty + rbz * fx - rbx * fz
  xfrc[block_body_id, 5] = tz + rbx * fy - rby * fx
  xfrc[tool_body_id, 0] = -fx
  xfrc[tool_body_id, 1] = -fy
  xfrc[tool_body_id, 2] = -fz
  xfrc[tool_body_id, 3] = -tx - rty * fz + rtz * fy
  xfrc[tool_body_id, 4] = -ty - rtz * fx + rtx * fz
  xfrc[tool_body_id, 5] = -tz - rtx * fy + rty * fx
