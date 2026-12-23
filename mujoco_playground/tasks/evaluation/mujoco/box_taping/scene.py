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
"""Robot-free scene assembly and `flat_scene` builder for box taping."""

from collections.abc import Sequence
import dataclasses
import math
from typing import Unpack

from etils import epath
import mujoco
from mujoco_playground import evaluation
from mujoco_playground.tasks.evaluation import reset
from mujoco_playground.tasks.evaluation import scene_utils
from mujoco_playground.tasks.evaluation.mujoco.box_taping import config as cfg_mod
from mujoco_playground.tasks.evaluation.mujoco.box_taping import scorer as scorer_mod
from mujoco_playground.tasks.evaluation.mujoco.box_taping.assets import box_mesh as box_mod
from mujoco_playground.tasks.evaluation.mujoco.box_taping.assets import holiday_theme
from mujoco_playground.tasks.evaluation.mujoco.box_taping.assets import tape_gun as gun_mod
from mujoco_playground.tasks.evaluation.mujoco.box_taping.assets import tape_mesh as tape_mod
import numpy as np
from reaf.simulation.torch import flat_scene

FLOOR_SLOT = "floor_slot"
BENCH_SLOT = "bench_slot"
SCENE_CAMERAS_DEVICE = "scene_cameras"
IMAGE_SIZE: tuple[int, int] = (320, 180)
CAMERA_RATE_HZ: float = 10.0
CONTROL_TIMESTEP: float = 0.04  # 25 Hz (integer substeps at 2.0 and 2.5 ms).

_ALL_WARNINGS: tuple[mujoco.mjtWarning, ...] = tuple(
    mujoco.mjtWarning(i) for i in range(int(mujoco.mjtWarning.mjNWARNING))
)

_MEMORY_SUFFIX_BYTES: dict[str, int] = {
    "K": 1024,
    "M": 1024**2,
    "G": 1024**3,
}

_STATIC_FRICTION: list[float] = [0.60, 0.005, 0.0001]


def collect_warning_counts(data: mujoco.MjData) -> dict[str, int]:
  """Returns nonzero MuJoCo warning counts indexed by warning name."""
  return {
      w.name: int(data.warning[w].number)
      for w in _ALL_WARNINGS
      if int(data.warning[w].number) > 0
  }


def _parse_memory_bytes(memory: str) -> int:
  suffix = memory[-1].upper()
  if suffix in _MEMORY_SUFFIX_BYTES:
    return int(memory[:-1]) * _MEMORY_SUFFIX_BYTES[suffix]
  return int(memory)


def _camera_xyaxes(
    cam_pos: Sequence[float],
    target_pos: Sequence[float],
    up: Sequence[float] = (0.0, 0.0, 1.0),
) -> list[float]:
  """Computes MuJoCo `xyaxes` from `cam_pos` toward `target_pos`."""
  p = np.asarray(cam_pos, dtype=np.float64)
  t = np.asarray(target_pos, dtype=np.float64)
  u = np.asarray(up, dtype=np.float64)
  zc = p - t
  zc /= max(1e-12, float(np.linalg.norm(zc)))
  xc = np.cross(u, zc)
  xn = float(np.linalg.norm(xc))
  xc = np.array([0.0, 1.0, 0.0]) if xn < 1e-8 else xc / xn
  yc = np.cross(zc, xc)
  yc /= max(1e-12, float(np.linalg.norm(yc)))
  return [float(v) for v in (*xc, *yc)]


@dataclasses.dataclass
class BuiltTapingScene:
  """Procedural meshes, dispenser descriptors, and XML fragments for a scene."""

  config: cfg_mod.BoxTapingConfig
  box: box_mod.BoxMesh
  tapes: dict[str, tape_mod.TapeMesh]
  guns: dict[str, gun_mod.GunBuild]
  asset_xml: str
  body_xml: str
  contact_xml: str
  equality_xml: str = ""


@dataclasses.dataclass(frozen=True)
class BoxTapingScene:
  """Typed metadata returned by `box_taping_scene()` for downstream tasks."""

  config: cfg_mod.BoxTapingConfig
  task_config: scorer_mod.TaskConfig


def _configure_options_and_visual(
    spec: mujoco.MjSpec,
    cfg: cfg_mod.BoxTapingConfig,
    model_name: str,
    *,
    include_visual: bool = True,
) -> None:
  """Sets compiler, solver, arena memory, statistic, and visual defaults."""
  spec.modelname = model_name
  spec.compiler.degree = False
  spec.compiler.autolimits = True
  spec.option.timestep = cfg.timestep
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
  spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
  spec.option.iterations = cfg.solver_iterations
  spec.option.tolerance = cfg.tolerance
  spec.option.noslip_iterations = 0
  spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  spec.option.impratio = 10.0
  spec.option.fricmix = mujoco.mjtFricMix.mjFRICMIX_GEOMETRIC
  spec.option.gravity = [0.0, 0.0, -9.81]
  spec.option.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
  if cfg.enable_speculative:
    spec.option.enableflags |= int(mujoco.mjtEnableBit.mjENBL_SPECULATIVE)
  spec.memory = _parse_memory_bytes(cfg.arena_memory)

  spec.stat.extent = 1.0
  spec.stat.center = [cfg.box_cx, 0.0, cfg.box_top_z]
  if include_visual:
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.visual.quality.shadowsize = 2048
    spec.visual.headlight.ambient = [0.20, 0.20, 0.21]
    spec.visual.headlight.diffuse = [0.16, 0.16, 0.16]
    spec.visual.headlight.specular = [0.03, 0.03, 0.03]
    spec.visual.map.force = 0.015
    spec.visual.map.znear = 0.015
    spec.visual.map.zfar = 20.0


def _add_assets(spec: mujoco.MjSpec) -> None:
  """Adds procedural textures and materials referenced by scene and assets."""
  spec.add_texture(
      name="bt_skybox",
      type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
      rgb1=[0.72, 0.75, 0.80],
      rgb2=[0.52, 0.55, 0.60],
      width=256,
      height=256,
  )
  spec.add_texture(
      name="bt_floor_tex",
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      width=512,
      height=512,
      rgb1=[0.50, 0.51, 0.52],
      rgb2=[0.46, 0.47, 0.48],
      mark=mujoco.mjtMark.mjMARK_EDGE,
      markrgb=[0.32, 0.33, 0.35],
  )
  floor_mat = spec.add_material(
      name="bt_floor",
      texrepeat=[2.5, 2.5],
      texuniform=True,
      reflectance=0.03,
      specular=0.15,
      shininess=0.15,
      metallic=0.0,
      roughness=0.68,
      rgba=[1.0, 1.0, 1.0, 1.0],
  )
  floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "bt_floor_tex"

  materials = [
      ("bt_table", [0.54, 0.57, 0.60, 1.0], 0.12, 0.15, 0.0, 0.70, 0.0),
      ("bt_table_steel", [0.30, 0.32, 0.36, 1.0], 0.30, 0.30, 0.25, 0.48, 0.0),
      ("bt_kraft", [0.62, 0.48, 0.32, 1.0], 0.08, 0.10, 0.0, 0.85, 0.0),
      # Bright pastel green foam insert so overstuff is clearly visible in RGB.
      ("bt_pillow", [0.52, 0.82, 0.58, 1.0], 0.06, 0.08, 0.0, 0.92, 0.0),
      ("bt_tape_mat", [0.90, 0.74, 0.40, 1.0], 0.45, 0.55, 0.0, 0.28, 0.04),
      ("bt_tape_bulk", [0.80, 0.66, 0.36, 1.0], 0.35, 0.45, 0.0, 0.35, 0.0),
      ("bt_tape_blue", [0.28, 0.56, 0.86, 1.0], 0.45, 0.55, 0.0, 0.28, 0.04),
      (
          "bt_tape_bulk_blue",
          [0.24, 0.48, 0.76, 1.0],
          0.35,
          0.45,
          0.0,
          0.35,
          0.0,
      ),
      ("bt_rubber", [0.12, 0.12, 0.13, 1.0], 0.10, 0.12, 0.0, 0.82, 0.0),
      ("bt_gun_red", [0.72, 0.12, 0.10, 1.0], 0.35, 0.40, 0.0, 0.42, 0.0),
      ("bt_gun_blue", [0.12, 0.30, 0.68, 1.0], 0.35, 0.40, 0.0, 0.42, 0.0),
      ("bt_gun_dark", [0.18, 0.19, 0.22, 1.0], 0.22, 0.25, 0.0, 0.55, 0.0),
      ("bt_gun_metal", [0.58, 0.60, 0.64, 1.0], 0.60, 0.65, 0.50, 0.32, 0.0),
      ("bt_fixture", [0.22, 0.58, 0.62, 1.0], 0.15, 0.18, 0.0, 0.72, 0.0),
      ("bt_fixture_dark", [0.16, 0.22, 0.26, 1.0], 0.15, 0.18, 0.0, 0.68, 0.0),
      ("bt_holster", [0.24, 0.26, 0.30, 1.0], 0.18, 0.20, 0.0, 0.62, 0.0),
      (
          "bt_holster_accent",
          [0.82, 0.58, 0.10, 1.0],
          0.20,
          0.22,
          0.0,
          0.55,
          0.0,
      ),
  ]
  for (
      name,
      rgba,
      specular,
      shininess,
      metallic,
      roughness,
      reflectance,
  ) in materials:
    spec.add_material(
        name=name,
        rgba=rgba,
        specular=specular,
        shininess=shininess,
        metallic=metallic,
        roughness=roughness,
        reflectance=reflectance,
    )


def _add_lights(spec: mujoco.MjSpec) -> None:
  """Adds directional three-point lighting."""
  spec.worldbody.add_light(
      name="bt_key",
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
      pos=[-0.6, -1.0, 2.8],
      dir=[0.35, 0.25, -0.90],
      diffuse=[0.60, 0.60, 0.58],
      ambient=[0.04, 0.04, 0.04],
      specular=[0.15, 0.15, 0.15],
      castshadow=True,
  )
  spec.worldbody.add_light(
      name="bt_fill",
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
      pos=[-0.4, 1.6, 2.2],
      dir=[0.30, -0.45, -0.84],
      diffuse=[0.34, 0.35, 0.37],
      specular=[0.05, 0.05, 0.05],
      castshadow=False,
  )
  spec.worldbody.add_light(
      name="bt_bounce",
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
      pos=[2.2, 0.0, 0.5],
      dir=[-0.85, 0.0, 0.30],
      diffuse=[0.18, 0.19, 0.21],
      specular=[0.02, 0.02, 0.02],
      castshadow=False,
  )


def _add_bench(spec: mujoco.MjSpec, cfg: cfg_mod.BoxTapingConfig) -> None:
  """Adds floor plane, packing bench, and robot mount slot frames."""
  x0, x1 = cfg.table_x_range
  y0, y1 = cfg.table_y_range
  tz = cfg.table_top_z
  thick = 0.040
  cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
  hx, hy = 0.5 * (x1 - x0), 0.5 * (y1 - y0)

  spec.worldbody.add_geom(
      name="fc_floor",
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      pos=[0.0, 0.0, 0.0],
      size=[4.0, 4.0, 0.1],
      material="bt_floor",
      condim=3,
      friction=_STATIC_FRICTION,
      priority=1,
      contype=cfg_mod.BIT_STATIC,
      conaffinity=cfg_mod.CA_STATIC,
      castshadow=cfg.theme != "holiday",
  )
  bench = spec.worldbody.add_body(name="packing_bench", pos=[0.0, 0.0, 0.0])
  bench.add_geom(
      name="bench_top",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[cx, cy, tz - 0.5 * thick],
      size=[hx, hy, 0.5 * thick],
      material="bt_table",
      condim=3,
      friction=_STATIC_FRICTION,
      priority=1,
      contype=cfg_mod.BIT_STATIC,
      conaffinity=cfg_mod.CA_STATIC,
  )
  half_yaw = 0.5 * cfg.box_yaw
  bench.add_site(
      name="box_start_top",
      pos=[cfg.box_cx, cfg.box_cy, cfg.box_top_z],
      quat=[math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)],
      size=[0.004, 0.004, 0.004],
      group=4,
      rgba=[0.2, 0.8, 0.2, 1.0],
  )
  inset = 0.05
  leg_top = tz - thick
  for lxi, lx in enumerate((x0 + inset, x1 - inset)):
    for lyi, ly in enumerate((y0 + inset, y1 - inset)):
      bench.add_geom(
          name=f"bench_leg_{lxi}_{lyi}",
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[lx, ly, 0.5 * leg_top],
          size=[0.025, 0.025, 0.5 * leg_top],
          material="bt_table_steel",
          condim=3,
          friction=_STATIC_FRICTION,
          priority=1,
          contype=cfg_mod.BIT_STATIC,
          conaffinity=cfg_mod.CA_STATIC,
      )
  bench.add_geom(
      name="bench_apron_rear",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[x1 - inset, cy, 0.30],
      size=[0.020, hy - inset - 0.025, 0.020],
      material="bt_table_steel",
      condim=3,
      friction=_STATIC_FRICTION,
      priority=1,
      contype=cfg_mod.BIT_STATIC,
      conaffinity=cfg_mod.CA_STATIC,
  )
  spec.worldbody.add_frame(name=FLOOR_SLOT, pos=[0.0, 0.0, 0.0])
  spec.worldbody.add_frame(name=BENCH_SLOT, pos=[x0 + 0.04, 0.0, tz])


def _add_cameras(spec: mujoco.MjSpec, cfg: cfg_mod.BoxTapingConfig) -> None:
  """Adds fixed overview and close-up scene cameras."""
  cx, cy, top = cfg.box_cx, cfg.box_cy, cfg.box_top_z
  yf = cy - 0.5 * cfg.box_l
  cams = [
      ("overview_iso", (2.537, -0.949, 1.925), (0.94, -0.10, 1.12), 45.0),
      ("table_front_high", (1.52, -0.10, 1.66), (1.02, -0.02, top), 46.0),
      ("seam_side_close", (1.58, 0.24, 1.12), (cx, cy, top - 0.01), 42.0),
      ("seam_overhead", (cx + 0.08, cy, top + 0.56), (cx, cy, top), 44.0),
      ("holster_close", (1.46, -0.52, 1.24), (0.76, -0.44, 0.88), 46.0),
      (
          "near_tuck_close",
          (1.36, yf - 0.14, top + 0.08),
          (cx, yf, top - 0.02),
          42.0,
      ),
  ]
  for name, pos, tgt, fovy in cams:
    spec.worldbody.add_camera(
        name=name,
        pos=list(pos),
        xyaxes=_camera_xyaxes(pos, tgt),
        fovy=fovy,
    )


def _add_direct_solve_tendon(
    spec: mujoco.MjSpec, cfg: cfg_mod.BoxTapingConfig
) -> None:
  """Adds a negligible damped tendon keeping pure-2D `easy` on direct solve.

  Under IPC on pure-2D `easy`, a negligible intra-tree multi-dof damped fixed
  tendon routes `qacc_smooth` to direct `effSolveNewton`, matching `hard` and
  robot-attached scenes without altering dynamics.
  """
  if not cfg.strips:
    return
  pn = cfg_mod.validate_xml_identifier(cfg.strips[0].name, "strip.name")
  tendon = spec.add_tendon(name=f"{pn}_direct_solve_stub", damping=1e-10)
  tendon.wrap_joint(f"{pn}_gun_spool_hinge", 1.0)
  tendon.wrap_joint(f"{pn}_gun_wiper_hinge", 1.0)


def build_scene(cfg: cfg_mod.BoxTapingConfig) -> BuiltTapingScene:
  """Builds all procedural meshes and XML fragments for `cfg`."""
  is_holiday = cfg.theme == "holiday"
  bm = box_mod.build_box_mesh(cfg)
  if is_holiday:
    box_xml = box_mod.build_box_xml(
        cfg,
        bm,
        material=holiday_theme.BOX_MATERIAL,
        texcoord=holiday_theme.box_texcoord(cfg, bm),
    )
  else:
    box_xml = box_mod.build_box_xml(cfg, bm)
  body_parts = [box_xml]
  contact_parts: list[str] = []
  equality_parts: list[str] = []
  tapes: dict[str, tape_mod.TapeMesh] = {}
  guns: dict[str, gun_mod.GunBuild] = {}
  ctr_bit = 0
  edge_bits = 0
  for si, sp in enumerate(cfg.strips):
    if sp.kind == "center":
      ctr_bit = cfg_mod.STRIP_BITS[si][0]
    elif sp.kind == "edge":
      edge_bits |= cfg_mod.STRIP_BITS[si][0]
    else:
      raise ValueError(f"Unknown strip kind {sp.kind!r}.")
  for si, sp in enumerate(cfg.strips):
    tb, pb, rb = cfg_mod.STRIP_BITS[si]
    tm = tape_mod.build_tape_mesh(sp, tape_radius=cfg.tape_radius)
    gb = gun_mod.build_gun(
        cfg,
        sp,
        tm.thread,
        tape_bit=tb,
        path_bit=pb,
        roller_bit=rb,
        fixture=cfg.fixture,
    )
    tca = cfg_mod.ROBOT_BITS | cfg_mod.BIT_BOX | pb | rb | cfg_mod.BIT_STATIC
    if sp.collides_with_center and ctr_bit and ctr_bit != tb:
      tca |= ctr_bit
    if sp.collides_with_edges:
      tca |= edge_bits & ~tb
    tape_tc = holiday_theme.tape_texcoord(sp, tm) if is_holiday else None
    body_parts.extend([
        gb.holster_xml,
        gb.body_xml,
        tape_mod.build_tape_xml(cfg, sp, tm, ct=tb, ca=tca, texcoord=tape_tc),
    ])
    contact_parts.append(gb.contact_xml)
    if gb.equality_xml:
      equality_parts.append(gb.equality_xml)
    tapes[sp.name] = tm
    guns[sp.name] = gb
  fixture_vis = gun_mod.fixture_visual_assets_xml(cfg.fixture)
  if is_holiday:
    body_parts.append(holiday_theme.props_xml(cfg))
    asset_xml = "\n".join(
        p for p in (holiday_theme.assets_xml(), fixture_vis) if p
    )
  else:
    asset_xml = fixture_vis
  return BuiltTapingScene(
      config=cfg,
      box=bm,
      tapes=tapes,
      guns=guns,
      asset_xml=asset_xml,
      body_xml="\n".join(body_parts),
      contact_xml="\n".join(contact_parts),
      equality_xml="\n".join(equality_parts),
  )


def home_key_path(preset: cfg_mod.DifficultyPreset) -> epath.Path:
  """Returns the asset path for the pre-settled `home` keyframe XML."""
  if preset not in cfg_mod.ALL_PRESETS:
    raise ValueError(f"Unknown preset {preset!r}.")
  return epath.Path(__file__).parent / "assets" / f"home_key_{preset}.xml"


def build_task_config(built: BuiltTapingScene) -> scorer_mod.TaskConfig:
  """Builds the typed `TaskConfig` dataclass consumed by `BoxTapingScorer`."""
  cfg = built.config
  bm = built.box
  ref_ids = tuple(sorted(set(bm.bottom_ids) | set(bm.mid1_ids)))
  strips = tuple(
      scorer_mod.StripTaskConfig(
          name=sp.name,
          kind=sp.kind,
          tape_name=f"{sp.name}_tape",
          tape_nvert=int(built.tapes[sp.name].nvert),
          gun_body_name=f"{sp.name}_tape_gun",
          gun_bodies=tuple(built.guns[sp.name].gun_bodies),
          holster_body=f"{sp.name}_holster_base",
          holster_pos=(
              float(sp.holster_pos[0]),
              float(sp.holster_pos[1]),
              float(sp.holster_pos[2]),
          ),
          holster_yaw=float(sp.holster_yaw),
      )
      for sp in cfg.strips
  )
  return scorer_mod.TaskConfig(
      preset=cfg.preset,
      box_name=cfg.box_name,
      has_filler=cfg.has_filler,
      payload_name=cfg.payload_name if cfg.has_filler else None,
      strips=strips,
      table_x_range=cfg.table_x_range,
      table_y_range=cfg.table_y_range,
      table_top_z=cfg.table_top_z,
      box_l=cfg.box_l,
      box_w=cfg.box_w,
      box_h=cfg.box_h,
      dz_min=cfg.dz_min,
      box_radius=cfg.box_radius,
      box_nvert=bm.nvert,
      points_local_rest=np.asarray(
          bm.points_local_rest, dtype=np.float64
      ).copy(),
      ref_ids=ref_ids,
      bottom_ids=tuple(bm.bottom_ids),
      wall_ids=tuple(bm.wall_ids),
      top_corner_ids=tuple(bm.top_corner_ids),
      maj_pos_hinge=tuple(bm.maj_pos_hinge),
      maj_pos_tip=tuple(bm.maj_pos_tip),
      maj_neg_hinge=tuple(bm.maj_neg_hinge),
      maj_neg_tip=tuple(bm.maj_neg_tip),
      min_pos_hinge=tuple(bm.min_pos_hinge),
      min_pos_tip=tuple(bm.min_pos_tip),
      min_neg_hinge=tuple(bm.min_neg_hinge),
      min_neg_tip=tuple(bm.min_neg_tip),
      maj_pos_all=tuple(bm.maj_pos_all),
      maj_neg_all=tuple(bm.maj_neg_all),
      min_pos_all=tuple(bm.min_pos_all),
      min_neg_all=tuple(bm.min_neg_all),
      thresholds=scorer_mod.ScoreThresholds(
          maj_max_deg=cfg.max_maj_deg,
          maj_min_deg=cfg.min_maj_deg,
          min_abs_deg=cfg.max_min_abs_deg,
          seam_max_dy_m=cfg.max_seam_gap,
      ),
  )


def _apply_gun_mass_and_gravcomp(
    spec: mujoco.MjSpec, cfg: cfg_mod.BoxTapingConfig
) -> None:
  """Scales each dispenser subtree's mass/inertia and zeros scene gravcomp."""
  if cfg.gun_mass_kg is not None:
    for sp in cfg.strips:
      root = spec.body(f"{sp.name}_tape_gun")
      if root is None:
        raise ValueError(f"Missing gun body {sp.name}_tape_gun.")
      subtree = [root, *root.find_all("body")]
      total_mass = sum(float(body.mass) for body in subtree)
      scale = cfg.gun_mass_kg / total_mass
      for body in subtree:
        body.mass = float(body.mass) * scale
        body.inertia = [float(v) * scale for v in body.inertia]
  for body in spec.bodies:
    if body.name != "world":
      body.gravcomp = 0.0


def build_mj_spec(
    cfg: cfg_mod.BoxTapingConfig,
    *,
    include_home_key: bool = True,
    model_name: str | None = None,
) -> tuple[mujoco.MjSpec, BuiltTapingScene]:
  """Builds an `MjSpec` for `cfg`, optionally including the settled `home` key.

  Procedural `<flexcomp>` meshes, dispenser assemblies, and optional holiday
  theme assets/props come from `assets/` as XML fragments; all scene geometry,
  default materials, lights, visual settings, cameras, mount frames, options,
  and the direct-solve tendon are added via the `MjSpec` API.
  """
  name = cfg_mod.validate_xml_identifier(
      f"box_taping_{cfg.preset}" if model_name is None else model_name,
      "model_name",
  )
  is_holiday = cfg.theme == "holiday"
  built = build_scene(cfg)
  parts = ["<mujoco>", '<compiler angle="radian" autolimits="true"/>']
  if built.asset_xml.strip():
    parts.extend(["<asset>", built.asset_xml, "</asset>"])
  parts.extend(["<worldbody>", built.body_xml, "</worldbody>"])
  if built.contact_xml.strip():
    parts.extend(["<contact>", built.contact_xml, "</contact>"])
  if built.equality_xml.strip():
    parts.extend(["<equality>", built.equality_xml, "</equality>"])
  if include_home_key:
    if cfg != cfg_mod.make_config(cfg.preset, theme=cfg.theme):
      raise ValueError(
          f"include_home_key=True requires the default {cfg.preset!r} preset;"
          " pass include_home_key=False when overriding config fields."
      )
    parts.append(home_key_path(cfg.preset).read_text(encoding="utf-8"))
  parts.append("</mujoco>\n")

  spec = mujoco.MjSpec.from_string("\n".join(parts))
  _configure_options_and_visual(spec, cfg, name, include_visual=not is_holiday)
  if is_holiday:
    holiday_theme.configure_visual(spec)
    holiday_theme.embed_spec_textures(spec)
    holiday_theme.add_lights(spec)
  else:
    _add_assets(spec)
    _add_lights(spec)
  _add_bench(spec, cfg)
  _add_cameras(spec, cfg)
  _add_direct_solve_tendon(spec, cfg)
  _apply_gun_mass_and_gravcomp(spec, cfg)
  return spec, built


def compile_standalone(
    cfg: cfg_mod.BoxTapingConfig,
    *,
    include_home_key: bool = False,
    model_name: str | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData, BuiltTapingScene]:
  """Compiles a standalone robot-free `MjModel` and `MjData`."""
  spec, built = build_mj_spec(
      cfg,
      include_home_key=include_home_key,
      model_name=model_name,
  )
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  return model, data, built


def box_taping_scene(
    preset: cfg_mod.DifficultyPreset = "easy",
    *,
    fixture: cfg_mod.FixtureSpec | None = None,
    image_size: tuple[int, int] = IMAGE_SIZE,
    camera_rate_hz: float = CAMERA_RATE_HZ,
    include_cameras: bool = True,
    include_home_key: bool = True,
    **overrides: Unpack[cfg_mod.BoxTapingEvalOverrides],
) -> evaluation.SceneFn[BoxTapingScene]:
  """Returns a `SceneFn` building the robot-free `flat_scene.Environment`."""

  def _scene_fn() -> tuple[flat_scene.Environment, BoxTapingScene]:
    cfg = cfg_mod.make_config(preset, fixture=fixture, **overrides)
    spec, built = build_mj_spec(cfg, include_home_key=include_home_key)
    env_config = flat_scene.Environment(
        base_scene=spec,
        sim=flat_scene.Sim(
            nworld=1,
            xpu_device="cpu",
            impl="cpp",
            simulation_timestep=cfg.timestep,
            control_timestep=CONTROL_TIMESTEP,
        ),
    )
    if include_home_key:
      env_config.resetters["scene"] = flat_scene.Component(
          reset.KeyframeResetter
      )
    if include_cameras:
      scene_utils.add_cameras(
          env_config,
          SCENE_CAMERAS_DEVICE,
          [camera.name for camera in spec.cameras],
          image_size=image_size,
          render_rate_hz=camera_rate_hz,
      )
    return env_config, BoxTapingScene(
        config=cfg,
        task_config=build_task_config(built),
    )

  return _scene_fn
