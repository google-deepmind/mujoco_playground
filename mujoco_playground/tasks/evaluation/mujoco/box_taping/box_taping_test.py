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
"""CPU-only unit, scorer, lifecycle, and REAF contract tests for box taping."""

from collections.abc import Sequence
import dataclasses
import math
import tempfile
import warnings

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
import mujoco
from mujoco_playground import evaluation
from mujoco_playground.evaluation import registry as eval_registry
from mujoco_playground.tasks.evaluation import scene_utils
from mujoco_playground.tasks.evaluation.mujoco.box_taping import config as cfg_mod
from mujoco_playground.tasks.evaluation.mujoco.box_taping import evals as evals_mod
from mujoco_playground.tasks.evaluation.mujoco.box_taping import scene as scene_mod
from mujoco_playground.tasks.evaluation.mujoco.box_taping import scorer as scorer_mod
from mujoco_playground.tasks.evaluation.mujoco.box_taping import task as task_mod
from mujoco_playground.tasks.evaluation.mujoco.box_taping import yam as yam_mod
from mujoco_playground.tasks.evaluation.mujoco.box_taping.assets import settle as settle_mod
import numpy as np
from reaf.simulation import torch as reaf_sim
from reaf.simulation.torch import flat_scene
import torch

_HOME_FLAPS: dict[str, tuple[float, float]] = {
    "easy": (55.0, 0.0),
    "hard": (95.0, 85.0),
}
_BOX_XY = (1.08, 0.06)
_BOX_YAW = -0.5 * math.pi
_DEFAULT_CTR_NY = 4
_DEFAULT_EDGE_NY = 5
_EXPECTED_NQ = {"easy": 1395, "hard": 1431}


def _fmt(vals: Sequence[float] | np.ndarray) -> str:
  return " ".join(f"{float(x):.6f}" for x in vals)


def _origin(cfg: scorer_mod.TaskConfig) -> np.ndarray:
  return np.array([
      _BOX_XY[0],
      _BOX_XY[1],
      float(cfg.table_top_z) + float(cfg.box_radius),
  ])


def _to_world(
    cfg: scorer_mod.TaskConfig, loc: np.ndarray, yaw: float = _BOX_YAW
) -> np.ndarray:
  c, s = math.cos(yaw), math.sin(yaw)
  rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
  return loc @ rot.T + _origin(cfg)[None, :]


def _box_local(
    cfg: scorer_mod.TaskConfig,
    maj_deg: float,
    min_deg: float,
    *,
    maj_pos_deg: float | None = None,
    maj_neg_deg: float | None = None,
    min_pos_deg: float | None = None,
    min_neg_deg: float | None = None,
    min_dz_extra: float = 0.0,
) -> np.ndarray:
  rest = np.asarray(cfg.points_local_rest, dtype=np.float64)
  loc = rest.copy()
  hw = 0.5 * float(cfg.box_w)
  hl = 0.5 * float(cfg.box_l)
  ml = hw - 0.002
  nl = hl - 0.004

  def _fill(
      hinges: tuple[int, ...],
      all_ids: tuple[int, ...],
      axis: int,
      sign: float,
      flen: float,
      deg: float,
      dz_ex: float = 0.0,
  ) -> None:
    ncol = len(hinges)
    nrows = len(all_ids) // ncol
    ar = math.radians(deg)
    ca, sa = math.cos(ar), math.sin(ar)
    for ri in range(1, nrows):
      frac = ri / (nrows - 1)
      for ci, hid in enumerate(hinges):
        vid = all_ids[ri * ncol + ci]
        p = loc[hid].copy()
        p[axis] += sign * flen * frac * ca
        p[2] += flen * frac * sa + dz_ex * frac
        loc[vid] = p

  _fill(
      cfg.maj_neg_hinge,
      cfg.maj_neg_all,
      1,
      +1.0,
      ml,
      maj_deg if maj_neg_deg is None else maj_neg_deg,
  )
  _fill(
      cfg.maj_pos_hinge,
      cfg.maj_pos_all,
      1,
      -1.0,
      ml,
      maj_deg if maj_pos_deg is None else maj_pos_deg,
  )
  _fill(
      cfg.min_neg_hinge,
      cfg.min_neg_all,
      0,
      +1.0,
      nl,
      min_deg if min_neg_deg is None else min_neg_deg,
      min_dz_extra,
  )
  _fill(
      cfg.min_pos_hinge,
      cfg.min_pos_all,
      0,
      -1.0,
      nl,
      min_deg if min_pos_deg is None else min_pos_deg,
      min_dz_extra,
  )
  return loc


def _box_points(
    cfg: scorer_mod.TaskConfig,
    maj_deg: float,
    min_deg: float,
    *,
    yaw: float = _BOX_YAW,
    maj_pos_deg: float | None = None,
    maj_neg_deg: float | None = None,
    min_pos_deg: float | None = None,
    min_neg_deg: float | None = None,
    min_dz_extra: float = 0.0,
) -> np.ndarray:
  return _to_world(
      cfg,
      _box_local(
          cfg,
          maj_deg,
          min_deg,
          maj_pos_deg=maj_pos_deg,
          maj_neg_deg=maj_neg_deg,
          min_pos_deg=min_pos_deg,
          min_neg_deg=min_neg_deg,
          min_dz_extra=min_dz_extra,
      ),
      yaw=yaw,
  )


def _home_tape(sp: scorer_mod.StripTaskConfig) -> np.ndarray:
  nv = int(sp.tape_nvert)
  hp = np.asarray(sp.holster_pos, dtype=np.float64)
  angs = np.linspace(0.0, 2.0 * math.pi, nv, endpoint=False)
  pts = np.zeros((nv, 3), dtype=np.float64)
  pts[:, 0] = hp[0] - 0.05 + 0.04 * np.cos(angs)
  pts[:, 1] = hp[1] + np.linspace(-0.02, 0.02, nv)
  pts[:, 2] = hp[2] + 0.05 + 0.04 * np.sin(angs)
  return pts


def _sealed_ctr(
    cfg: scorer_mod.TaskConfig,
    sp: scorer_mod.StripTaskConfig,
    *,
    ny: int = _DEFAULT_CTR_NY,
    y_shift: float = 0.0,
    neg_belly: float = 0.0,
    pos_depth: float = 0.050,
    yaw: float = _BOX_YAW,
) -> np.ndarray:
  nv = int(sp.tape_nvert)
  assert nv % ny == 0
  nx = nv // ny
  hl = 0.5 * float(cfg.box_l)
  h = float(cfg.box_h)
  ys = np.linspace(-0.024, 0.024, ny) + y_shift
  n_end = 6
  n_top = nx - 2 * n_end
  loc = np.zeros((nv, 3), dtype=np.float64)
  idx = 0
  for z in np.linspace(h - pos_depth, h - 0.004, n_end):
    for y in ys:
      loc[idx] = (hl + 0.001, y, z)
      idx += 1
  for x in np.linspace(hl, -hl, n_top):
    for y in ys:
      loc[idx] = (x, y, h + 0.001)
      idx += 1
  for ri, z in enumerate(np.linspace(h - 0.004, h - 0.050, n_end)):
    belly = neg_belly if 1 <= ri <= n_end - 2 else 0.0
    for y in ys:
      loc[idx] = (-hl - 0.001 - belly, y, z)
      idx += 1
  return _to_world(cfg, loc, yaw=yaw)


def _sealed_edge(
    cfg: scorer_mod.TaskConfig,
    sp: scorer_mod.StripTaskConfig,
    sign_x: int,
    *,
    ny: int = _DEFAULT_EDGE_NY,
    wall_belly: float = 0.0,
    inboard_only: bool = False,
    yaw: float = _BOX_YAW,
) -> np.ndarray:
  nv = int(sp.tape_nvert)
  assert nv % ny == 0
  nx = nv // ny
  hl = 0.5 * float(cfg.box_l)
  hw = 0.5 * float(cfg.box_w)
  h = float(cfg.box_h)
  if ny == 3:
    if inboard_only:
      cols = [
          (hl - 0.026, h + 0.001),
          (hl - 0.008, h + 0.001),
          (hl + 0.002, h - 0.005),
      ]
    else:
      cols = [
          (hl - 0.018, h + 0.001),
          (hl + 0.001, h + 0.001),
          (hl + 0.002 + wall_belly, h - 0.020),
      ]
  elif ny == 5:
    if inboard_only:
      cols = [
          (hl - 0.032, h + 0.001),
          (hl - 0.020, h + 0.001),
          (hl - 0.008, h + 0.001),
          (hl + 0.002, h - 0.001),
          (hl + 0.002, h - 0.005),
      ]
    else:
      cols = [
          (hl - 0.022, h + 0.001),
          (hl - 0.010, h + 0.001),
          (hl + 0.002, h + 0.001),
          (hl + 0.002 + wall_belly, h - 0.011),
          (hl + 0.002 + wall_belly, h - 0.023),
      ]
  else:
    raise ValueError(f"Unsupported ny={ny}")
  loc = np.zeros((nv, 3), dtype=np.float64)
  idx = 0
  for y in np.linspace(-hw, hw, nx):
    for xa, za in cols:
      loc[idx] = (sign_x * xa, y, za)
      idx += 1
  return _to_world(cfg, loc, yaw=yaw)


def _flex_xml(
    name: str, nv: int, y_off: float, *, collide: bool = False
) -> str:
  pts = " ".join(f"{0.01 * i:.4f} {y_off:.4f} 2.0" for i in range(nv))
  els = " ".join(f"{i} {i + 1}" for i in range(nv - 1))
  cbit = "1" if collide else "0"
  return (
      f'<flexcomp name="{name}" type="direct" dim="1" point="{pts}" '
      f'element="{els}" radius="0.001" inertiabox="0.002" dof="full" '
      f'mass="0.1"><contact contype="{cbit}" conaffinity="{cbit}" '
      'selfcollide="none"/></flexcomp>'
  )


def _payload_inside(
    cfg: scorer_mod.TaskConfig, *, poke_z: float = 0.0, yaw: float = _BOX_YAW
) -> np.ndarray:
  h = float(cfg.box_h)
  loc = np.array([
      [-0.04, -0.04, 0.02],
      [0.04, -0.04, 0.02],
      [-0.04, 0.04, h - 0.015],
      [0.04, 0.04, h - 0.015 + poke_z],
  ])
  return _to_world(cfg, loc, yaw=yaw)


def _set_flex(
    model: mujoco.MjModel, data: mujoco.MjData, name: str, pts: np.ndarray
) -> None:
  fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, name)
  va, nv = int(model.flex_vertadr[fid]), int(model.flex_vertnum[fid])
  assert pts.shape == (nv, 3), (name, pts.shape, nv)
  for k in range(nv):
    bid = int(model.flex_vertbodyid[va + k])
    delta = pts[k] - np.asarray(data.xpos[bid], dtype=np.float64)
    jadr = int(model.body_jntadr[bid])
    for jo in range(int(model.body_jntnum[bid])):
      jid = jadr + jo
      if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_SLIDE):
        data.qpos[int(model.jnt_qposadr[jid])] += float(
            np.dot(model.jnt_axis[jid], delta)
        )
  data.qvel[:] = 0.0
  mujoco.mj_forward(model, data)


def _set_gun(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    sp_name: str,
    pos: Sequence[float] | np.ndarray,
    quat: Sequence[float] | np.ndarray = (1.0, 0.0, 0.0, 0.0),
) -> None:
  jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{sp_name}_free")
  qa = int(model.jnt_qposadr[jid])
  data.qpos[qa : qa + 3] = np.asarray(pos, dtype=np.float64)
  data.qpos[qa + 3 : qa + 7] = np.asarray(quat, dtype=np.float64)
  mujoco.mj_forward(model, data)


def _build_synth_scene(
    cfg: scorer_mod.TaskConfig,
    *,
    tape_collide: bool = False,
    finger_at: tuple[float, float, float] | None = None,
    finger_site: bool = True,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
  parts = [
      (
          '<geom name="floor" type="plane" size="3 3 0.1" contype="0"'
          ' conaffinity="0"/>'
      ),
      _flex_xml(cfg.box_name, int(cfg.box_nvert), 0.0),
  ]
  for si, sp in enumerate(cfg.strips):
    parts.append(
        _flex_xml(
            sp.tape_name,
            int(sp.tape_nvert),
            0.2 + 0.1 * si,
            collide=tape_collide,
        )
    )
  pname = cfg.payload_name
  if cfg.has_filler and pname is not None:
    parts.append(_flex_xml(pname, 4, 0.7))
  for sp in cfg.strips:
    hp = sp.holster_pos
    sub = "".join(
        f'<body name="{bn}" pos="0 0 0.01"><inertial pos="0 0 0" mass="0.01" '
        'diaginertia="1e-5 1e-5 1e-5"/></body>'
        for bn in sp.gun_bodies
        if bn != sp.gun_body_name
    )
    parts.append(
        f'<body name="{sp.gun_body_name}" pos="{_fmt(hp)}">'
        f'<freejoint name="{sp.name}_free"/>'
        '<inertial pos="0 0 0" mass="0.5" diaginertia="1e-3 1e-3 1e-3"/>'
        '<geom type="sphere" size="0.015" contype="1" conaffinity="1"/>'
        f"{sub}</body>"
    )
  if finger_at is not None:
    site = '<site name="left_pinch_site" pos="0 0 0"/>' if finger_site else ""
    parts.append(
        f'<body name="left_robot_finger" pos="{_fmt(finger_at)}">'
        '<geom type="sphere" size="0.008" contype="1" conaffinity="1"/>'
        f"{site}</body>"
    )
  xml = (
      '<mujoco model="bt_synth"><compiler angle="radian" autolimits="true"/>'
      '<option timestep="0.002" integrator="discrete" solver="Newton"/>'
      "<worldbody>"
      + "\n".join(parts)
      + "</worldbody></mujoco>"
  )
  model = mujoco.MjModel.from_xml_string(xml)
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  md, nd = _HOME_FLAPS[str(cfg.preset)]
  _set_flex(model, data, cfg.box_name, _box_points(cfg, md, nd))
  for sp in cfg.strips:
    _set_flex(model, data, sp.tape_name, _home_tape(sp))
  if cfg.has_filler and pname is not None:
    _set_flex(model, data, pname, _payload_inside(cfg, poke_z=0.025))
  return model, data


def _sp(cfg: scorer_mod.TaskConfig, name: str) -> scorer_mod.StripTaskConfig:
  return next(s for s in cfg.strips if s.name == name)


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
  return (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))


def _set_goal(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cfg: scorer_mod.TaskConfig,
    *,
    yaw: float = _BOX_YAW + math.pi,
    swap_edges: bool = False,
) -> None:
  _set_flex(model, data, cfg.box_name, _box_points(cfg, 0.0, 0.0, yaw=yaw))
  _set_flex(model, data, "ctr_tape", _sealed_ctr(cfg, _sp(cfg, "ctr"), yaw=yaw))
  sa, sb = (+1, -1) if swap_edges else (-1, +1)
  _set_flex(
      model, data, "ea_tape", _sealed_edge(cfg, _sp(cfg, "ea"), sa, yaw=yaw)
  )
  _set_flex(
      model, data, "eb_tape", _sealed_edge(cfg, _sp(cfg, "eb"), sb, yaw=yaw)
  )
  pname = cfg.payload_name
  if cfg.has_filler and pname is not None:
    _set_flex(model, data, pname, _payload_inside(cfg, yaw=yaw))
  for sp in cfg.strips:
    _set_gun(
        model,
        data,
        sp.name,
        sp.holster_pos,
        _yaw_quat(sp.holster_yaw),
    )


def _task_config(preset: cfg_mod.DifficultyPreset) -> scorer_mod.TaskConfig:
  built = scene_mod.build_scene(cfg_mod.make_config(preset))
  return scene_mod.build_task_config(built)


class _FakeSim(reaf_sim.Simulator):
  """Minimal `reaf_sim.Simulator` test double for CPU device lifecycle tests."""

  def __init__(
      self,
      model: mujoco.MjModel,
      data: mujoco.MjData,
      *,
      nworld: int = 1,
      control_dt: float = 0.04,
      raw_data: object | None = None,
  ) -> None:
    self._nworld = nworld
    self._mj_model = model
    self._mj_data = data
    sim_dt = float(model.opt.timestep)
    self._clock = reaf_sim.Clock(
        sim_dt=sim_dt,
        control_dt=control_dt,
        n_substeps=max(1, round(control_dt / sim_dt)),
        nworld=nworld,
    )
    wrapped = data if raw_data is None else raw_data
    self._data_torch = reaf_sim.TorchWrapper(wrapped, nworld=1)


class _BrokenDataSim(reaf_sim.Simulator):
  """Fake simulator raising if `reset()` accesses live `data` or `mj_data`."""

  def __init__(self) -> None:
    self._nworld = 1

  @property
  def data(self) -> reaf_sim.Data:
    raise AssertionError("reset() must not read simulator.data.")

  @property
  def mj_data(self) -> mujoco.MjData:
    raise AssertionError("reset() must not read simulator.mj_data.")


class ConfigAndSceneTest(parameterized.TestCase):

  def test_presets(self) -> None:
    easy = cfg_mod.make_config("easy")
    hard = cfg_mod.make_config("hard")
    self.assertFalse(easy.has_filler)
    self.assertTrue(hard.has_filler)
    self.assertAlmostEqual(easy.timestep, 0.002)
    self.assertEqual([sp.nvert for sp in easy.strips], [128, 105, 105])
    self.assertAlmostEqual(easy.strips[0].length, 0.31, places=5)
    self.assertAlmostEqual(easy.strips[1].length, 0.20, places=5)
    self.assertAlmostEqual(easy.strips[0].mass, 0.000744, places=6)
    self.assertAlmostEqual(easy.strips[1].mass, 0.000480, places=6)

  def test_invalid_configs_rejected(self) -> None:
    self.assertEqual(cfg_mod.BoxTapingConfig().max_min_abs_deg, 14.0)
    with self.assertRaises(ValueError):
      cfg_mod.FixtureSpec(block_half_size=(0.0, 0.01, 0.01))
    with self.assertRaises(ValueError):
      cfg_mod.FixtureSpec(block_half_size=(float("nan"), 0.01, 0.01))
    with self.assertRaises(ValueError):
      cfg_mod.FixtureSpec(
          upper_strut_step=((0.0, float("inf"), 0.0), (0.01, 0.01, 0.01))
      )
    with self.assertRaises(ValueError):
      cfg_mod.make_config("easy", maj_flap_len=0.10)
    with self.assertRaises(ValueError):
      cfg_mod.make_config("easy", maj_flap_len=float("nan"))
    with self.assertRaises(ValueError):
      cfg_mod.make_config("easy", spool_adhesion=float("nan"))
    with self.assertRaises(ValueError):
      cfg_mod.make_config("easy", spool_press_force=float("inf"))
    with self.assertRaises(ValueError):
      cfg_mod.make_config("easy", shroud_play=float("nan"))
    with self.assertRaises(ValueError):
      cfg_mod.make_config("easy", min_flap_len=0.11)
    with self.assertRaises(ValueError):
      scene_mod.build_scene(cfg_mod.make_config("hard", filler_xy_margin=0.002))
    with self.assertRaises(ValueError):
      cfg_mod.make_config("easy", box_name='bad"><mesh file="x"/>')
    with self.assertRaises(ValueError):
      cfg_mod.make_config("easy", payload_name="bad name")
    with self.assertRaises(ValueError):
      cfg_mod.make_config("easy", arena_memory="512M bad")
    with self.assertRaises(ValueError):
      cfg_mod.make_config("easy", spool_solreffriction="0.01 nope")
    base_strip = cfg_mod.v4_strips()[0]
    with self.assertRaises(ValueError):
      dataclasses.replace(base_strip, name='ctr"bad')
    with self.assertRaises(ValueError):
      scene_mod.build_mj_spec(
          cfg_mod.make_config("easy"), model_name='bad"model'
      )
    with self.assertRaises(ValueError):
      scene_mod.build_mj_spec(cfg_mod.make_config("easy", table_top_z=0.90))
    with self.assertRaises(ValueError):
      scene_mod.home_key_path("../escape")  # pyrefly: ignore[bad-argument-type]
    with self.assertRaises(ValueError):
      settle_mod.save_home_key("easy", "/tmp/unused.xml", settle_steps=0)
    with self.assertRaises(ValueError):
      settle_mod.save_home_key("easy", "/tmp/unused.xml", settle_steps=-5)
    with self.assertRaisesRegex(ValueError, "Unknown theme"):
      cfg_mod.make_config(
          "easy", theme="spooky"  # pyrefly: ignore[bad-argument-type]
      )
    with self.assertRaises(ValueError):
      scene_mod.build_mj_spec(
          cfg_mod.make_config("easy", theme="holiday", table_top_z=0.90)
      )

  @parameterized.named_parameters(("easy", "easy"), ("hard", "hard"))
  def test_holiday_theme_registry_and_physics_parity(
      self, preset: cfg_mod.DifficultyPreset
  ) -> None:
    hol_reg = eval_registry.load(
        "mujoco_playground.tasks.evaluation.mujoco.box_taping.evals"
        ":HOLIDAY_REGISTRY"
    )
    self.assertEqual(hol_reg.list_ids(), evals_mod.REGISTRY.list_ids())
    hol_env = hol_reg.eval_spec(evals_mod.eval_id(preset)).config_fn()
    assert isinstance(hol_env.base_scene, mujoco.MjSpec)
    self.assertIsNotNone(hol_env.base_scene.material("bt_hol_box_wrap"))

    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      env_d = flat_scene.build_env(
          evals_mod.make_eval(preset, theme="default", include_cameras=False)
      )
      env_h = flat_scene.build_env(
          evals_mod.make_eval(preset, theme="holiday", include_cameras=False)
      )
    self.assertEmpty(
        [str(w.message) for w in caught if "asset dict" in str(w.message)]
    )
    try:
      env_d.reset()
      env_h.reset()
      sim_d, sim_h = env_d.device_layer.sim, env_h.device_layer.sim
      assert sim_d is not None and sim_h is not None
      md, dd = sim_d.mj_model, sim_d.mj_data
      mh, dh = sim_h.mj_model, sim_h.mj_data

      self.assertEmpty(sim_h.mj_spec.assets)
      self.assertGreater(mh.ntex, md.ntex)
      self.assertEqual(
          (mh.nbody, mh.nq, mh.nv, mh.nu, mh.neq, mh.nflex),
          (md.nbody, md.nq, md.nv, md.nu, md.neq, md.nflex),
      )
      np.testing.assert_array_equal(mh.body_mass, md.body_mass)
      np.testing.assert_array_equal(mh.qpos0, md.qpos0)

      default_geoms = {
          mujoco.mj_id2name(md, mujoco.mjtObj.mjOBJ_GEOM, i)
          for i in range(int(md.ngeom))
      }
      extra = 0
      for i in range(int(mh.ngeom)):
        name = mujoco.mj_id2name(mh, mujoco.mjtObj.mjOBJ_GEOM, i)
        if name and name not in default_geoms:
          extra += 1
          self.assertEqual(
              (
                  int(mh.geom_contype[i]),
                  int(mh.geom_conaffinity[i]),
                  int(mh.geom_bodyid[i]),
              ),
              (0, 0, 0),
              name,
          )
          self.assertIn(int(mh.geom_group[i]), (0, 1, 2), name)
      self.assertGreater(extra, 0)
      self.assertEqual(extra, int(mh.ngeom) - int(md.ngeom))

      # Viewer texture-passthrough compilation keeps embedded textures intact.
      viewer_spec = sim_h.mj_spec.copy()
      viewer_spec.compiler.passthrough |= (
          mujoco.mjtPassthrough.mjPASSTHROUGH_TEXTURES
      )
      self.assertTrue(np.all(np.asarray(viewer_spec.compile().tex_width) > 0))

      np.testing.assert_array_equal(dh.qpos, dd.qpos)
      for _ in range(50):
        mujoco.mj_step(md, dd)
        mujoco.mj_step(mh, dh)
      np.testing.assert_array_equal(dh.qpos, dd.qpos)
      np.testing.assert_array_equal(dh.qvel, dd.qvel)
      self.assertEmpty(scene_mod.collect_warning_counts(dh))
    finally:
      env_d.close()
      env_h.close()

  @parameterized.named_parameters(
      ("tapered_meshes", cfg_mod.FixtureSpec(kind="tapered_m_top"), True),
      (
          "tapered_no_meshes",
          cfg_mod.FixtureSpec(
              kind="tapered_m_top", include_visual_meshes=False
          ),
          False,
      ),
      ("parallel_block", cfg_mod.FixtureSpec(kind="parallel_block"), False),
      ("default_fixture", cfg_mod.default_fixture_spec(), False),
  )
  def test_fixture_specs_compile_cleanly(
      self, fixture: cfg_mod.FixtureSpec, has_meshes: bool
  ) -> None:
    cfg = cfg_mod.make_config("easy", fixture=fixture)
    model, data, _ = scene_mod.compile_standalone(cfg)
    self.assertEmpty(scene_mod.collect_warning_counts(data))
    self.assertEqual(model.nmesh > 0, has_meshes)
    for sp in cfg.strips:
      sid = mujoco.mj_name2id(
          model, mujoco.mjtObj.mjOBJ_SITE, f"{sp.name}_grasp_target"
      )
      self.assertGreaterEqual(sid, 0)
    for ci in range(int(data.ncon)):
      self.assertGreaterEqual(float(data.contact[ci].dist), -1e-4)

  @parameterized.named_parameters(("easy", "easy", 4), ("hard", "hard", 5))
  def test_standalone_compile_home_key_and_stability(
      self, preset: cfg_mod.DifficultyPreset, expected_nflex: int
  ) -> None:
    cfg = cfg_mod.make_config(preset)
    model, data, _ = scene_mod.compile_standalone(cfg, include_home_key=True)
    self.assertEqual(model.nflex, expected_nflex)
    self.assertEqual(model.nq, _EXPECTED_NQ[preset])
    self.assertEqual(model.nkey, 1)
    self.assertEqual(
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_KEY, 0), "home"
    )
    eflags = int(model.opt.enableflags)
    self.assertFalse(eflags & int(mujoco.mjtEnableBit.mjENBL_IPC))
    self.assertTrue(np.all(np.asarray(model.flex_ipc) == 1))
    self.assertTrue(eflags & int(mujoco.mjtEnableBit.mjENBL_SPECULATIVE))
    self.assertEqual(model.opt.noslip_iterations, 0)

    # Short qpos0 stability check.
    x0 = data.flexvert_xpos.copy()
    for _ in range(50):
      mujoco.mj_step(model, data)
    self.assertLess(
        float(np.max(np.linalg.norm(data.flexvert_xpos - x0, axis=1))), 0.05
    )
    self.assertEmpty(scene_mod.collect_warning_counts(data))

    # Home keyframe is plastic-free, unbonded, and quiescent before and after
    # stepping (catches stale keyframes if physics change; rerun assets/settle.py).
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    self.assertEqual(float(np.max(np.abs(data.plastic))), 0.0)
    self.assertEqual(int(np.sum(data.flexvert_lambda < 0.0)), 0)
    xh = data.flexvert_xpos.copy()
    bh = data.xpos.copy()
    for _ in range(40):
      mujoco.mj_step(model, data)
    self.assertLess(
        float(np.max(np.linalg.norm(data.flexvert_xpos - xh, axis=1))), 0.005
    )
    self.assertLess(
        float(np.max(np.linalg.norm(data.xpos - bh, axis=1))), 0.005
    )
    self.assertLess(float(np.max(np.abs(data.qvel))), 0.08)
    self.assertLess(float(np.sqrt(np.mean(np.square(data.qvel)))), 0.03)
    self.assertEqual(float(np.max(np.abs(data.plastic))), 0.0)
    self.assertEqual(int(np.sum(data.flexvert_lambda < 0.0)), 0)
    self.assertEmpty(scene_mod.collect_warning_counts(data))

  def test_save_home_key_roundtrip(self) -> None:
    tmpdir = epath.Path(self.enterContext(tempfile.TemporaryDirectory()))
    out = tmpdir / "home_key_easy.xml"
    qpos = settle_mod.save_home_key("easy", out, settle_steps=20)
    self.assertLen(qpos, _EXPECTED_NQ["easy"])
    key_xml = out.read_text(encoding="utf-8")
    spec = mujoco.MjSpec.from_string(f"<mujoco>{key_xml}</mujoco>")
    self.assertLen(spec.keys, 1)
    self.assertEqual(spec.keys[0].name, "home")
    np.testing.assert_allclose(spec.keys[0].qpos, qpos, rtol=0.0, atol=0.0)


class ScorerCounterfactualTest(parameterized.TestCase):

  def test_home_pressed_rebound_partials_and_goal_dwell(self) -> None:
    rebound_deg = {"easy": 11.7, "hard": 16.0}
    for preset in cfg_mod.ALL_PRESETS:
      with self.subTest(preset=preset):
        cfg = _task_config(preset)
        model, data = _build_synth_scene(cfg)
        sc = scorer_mod.BoxTapingScorer(cfg, dwell_seconds=0.12)
        sc.reset()
        t = 0.0
        r0 = sc.evaluate(
            model, data, sim_time=t, control_dt=0.04, at_episode_start=True
        )
        self.assertFalse(r0.success, r0.debug)
        self.assertFalse(r0.failure, r0.debug)
        self.assertEqual(r0.progress, 0.0)
        self.assertIn("major_flaps_ajar_or_overpressed", r0.debug["reasons"])
        if preset == "hard":
          self.assertIn("minor_flaps_not_tucked", r0.debug["reasons"])

        _set_flex(model, data, cfg.box_name, _box_points(cfg, 0.0, 0.0))
        pname = cfg.payload_name
        if cfg.has_filler and pname is not None:
          _set_flex(model, data, pname, _payload_inside(cfg))
        t += 0.04
        rp = sc.evaluate(model, data, sim_time=t, control_dt=0.04)
        self.assertFalse(rp.success)
        self.assertGreater(rp.progress, 0.0)
        self.assertLessEqual(rp.progress, 0.85)

        _set_flex(
            model,
            data,
            cfg.box_name,
            _box_points(cfg, rebound_deg[preset], 0.0),
        )
        t += 0.04
        rr = sc.evaluate(model, data, sim_time=t, control_dt=0.04)
        self.assertFalse(rr.success)
        self.assertIn("major_flaps_ajar_or_overpressed", rr.debug["reasons"])

        _set_flex(model, data, cfg.box_name, _box_points(cfg, 0.5, 0.0))
        _set_flex(model, data, "ctr_tape", _sealed_ctr(cfg, _sp(cfg, "ctr")))
        t += 0.04
        rc = sc.evaluate(model, data, sim_time=t, control_dt=0.04)
        self.assertGreater(rc.progress, rp.progress)
        self.assertIn("edge_top_seal_incomplete", rc.debug["reasons"])

        _set_flex(model, data, "ea_tape", _sealed_edge(cfg, _sp(cfg, "ea"), -1))
        t += 0.04
        re1 = sc.evaluate(model, data, sim_time=t, control_dt=0.04)
        self.assertTrue(re1.debug["edge_neg_ok"])
        self.assertFalse(re1.debug["edge_pos_ok"])
        self.assertGreater(re1.progress, rc.progress)

        _set_goal(model, data, cfg, swap_edges=True)
        strips = cfg.strips
        for si, sp in enumerate(strips):
          dst = strips[(si + 1) % 3]
          _set_gun(
              model,
              data,
              sp.name,
              dst.holster_pos,
              _yaw_quat(dst.holster_yaw),
          )
        t += 0.04
        rw = sc.evaluate(model, data, sim_time=t, control_dt=0.04)
        self.assertFalse(rw.success, rw.debug)
        self.assertEqual(rw.debug["reason"], "waiting_dwell")
        self.assertAlmostEqual(rw.progress, 0.95)
        last = rw
        for _ in range(3):
          t += 0.04
          last = sc.evaluate(model, data, sim_time=t, control_dt=0.04)
        self.assertTrue(last.success, last.debug)
        self.assertEqual(last.progress, 1.0)
        self.assertEqual(last.debug["ctr_cov"], 1.0)

  def test_negative_seal_order_and_payload_gates(self) -> None:
    cfg = _task_config("hard")
    model, data = _build_synth_scene(cfg)
    yaw = _BOX_YAW + math.pi

    def _eval() -> scorer_mod.ScoreResult:
      return scorer_mod.BoxTapingScorer(cfg, dwell_seconds=0.04).evaluate(
          model, data, sim_time=0.0, control_dt=0.04
      )

    _set_goal(model, data, cfg, yaw=yaw)
    _set_flex(
        model,
        data,
        "ctr_tape",
        _sealed_ctr(cfg, _sp(cfg, "ctr"), y_shift=0.032, yaw=yaw),
    )
    rs = _eval()
    self.assertFalse(rs.success)
    self.assertEqual(rs.debug["ctr_cov"], 0.0)

    _set_flex(
        model,
        data,
        "ctr_tape",
        _sealed_ctr(cfg, _sp(cfg, "ctr"), neg_belly=0.011, yaw=yaw),
    )
    self.assertIn("center_end_wrap_not_tamped", _eval().debug["reasons"])

    _set_flex(
        model,
        data,
        "ctr_tape",
        _sealed_ctr(cfg, _sp(cfg, "ctr"), pos_depth=0.025, yaw=yaw),
    )
    self.assertIn("center_end_wrap_not_tamped", _eval().debug["reasons"])

    _set_goal(model, data, cfg, yaw=yaw)
    _set_flex(
        model,
        data,
        "ea_tape",
        _sealed_edge(cfg, _sp(cfg, "ea"), -1, wall_belly=0.010, yaw=yaw),
    )
    self.assertIn(
        "edge_wall_crease_incomplete_or_unbuffed", _eval().debug["reasons"]
    )

    _set_flex(
        model,
        data,
        "ea_tape",
        _sealed_edge(cfg, _sp(cfg, "ea"), -1, inboard_only=True, yaw=yaw),
    )
    self.assertIn(
        "edge_wall_crease_incomplete_or_unbuffed", _eval().debug["reasons"]
    )

    _set_goal(model, data, cfg, yaw=yaw)
    _set_flex(
        model, data, "eb_tape", _sealed_edge(cfg, _sp(cfg, "eb"), -1, yaw=yaw)
    )
    self.assertFalse(_eval().debug["edge_pos_ok"])

    _set_goal(model, data, cfg, yaw=yaw)
    _set_flex(
        model,
        data,
        cfg.box_name,
        _box_points(cfg, -2.0, 0.0, min_dz_extra=0.008, yaw=yaw),
    )
    self.assertIn("wrong_flap_overlap_order", _eval().debug["reasons"])

    _set_flex(
        model,
        data,
        cfg.box_name,
        _box_points(cfg, 0.0, 0.0, min_pos_deg=6.0, yaw=yaw),
    )
    self.assertIn("wrong_flap_overlap_order", _eval().debug["reasons"])

    _set_goal(model, data, cfg, yaw=yaw)
    pname = cfg.payload_name
    assert pname is not None
    _set_flex(
        model,
        data,
        pname,
        _payload_inside(cfg, poke_z=0.020, yaw=yaw),
    )
    rpl = _eval()
    self.assertFalse(rpl.success)
    self.assertFalse(rpl.failure)
    self.assertIn("payload_outside_or_protruding", rpl.debug["reasons"])

    far = _payload_inside(cfg, yaw=yaw) + np.array([0.20, 0.0, 0.0])
    _set_flex(model, data, pname, far)
    rej = _eval()
    self.assertFalse(rej.failure)
    self.assertIn("payload_outside_or_protruding", rej.debug["reasons"])

    fallen = _payload_inside(cfg, yaw=yaw) + np.array([0.60, 0.0, -0.40])
    _set_flex(model, data, pname, fallen)
    rfall = _eval()
    self.assertTrue(rfall.failure)
    self.assertEqual(rfall.debug["reason"], "payload_dropped_off_bench")

  def test_reholster_hands_off_and_explicit_robot_bodies(self) -> None:
    cfg = _task_config("easy")
    tilt_q = np.array([math.cos(0.20), math.sin(0.20), 0.0, 0.0])
    for sp in cfg.strips:
      hp = np.asarray(sp.holster_pos, dtype=np.float64)
      yq = np.asarray(_yaw_quat(sp.holster_yaw), dtype=np.float64)
      tilted_yq = np.empty(4, dtype=np.float64)
      mujoco.mju_mulQuat(tilted_yq, yq, tilt_q)
      wrong_yq = _yaw_quat(sp.holster_yaw + math.pi)
      for tag, pos, quat in (
          ("missing", hp + np.array([0.0, 0.0, 0.15]), yq),
          ("perched", hp + np.array([0.0, 0.0, 0.012]), yq),
          ("teetering", hp, tilted_yq),
          ("wrong_yaw", hp, wrong_yq),
      ):
        with self.subTest(gun=sp.name, case=tag):
          model, data = _build_synth_scene(cfg)
          _set_goal(model, data, cfg)
          _set_gun(model, data, sp.name, pos, quat)
          res = scorer_mod.BoxTapingScorer(cfg, dwell_seconds=0.04).evaluate(
              model, data, sim_time=0.0, control_dt=0.04
          )
          self.assertIn(
              "gun_not_reholstered_and_released", res.debug["reasons"]
          )

    # Still-gripped gun detected only when robot body is declared explicitly.
    hp0 = tuple(float(x) for x in cfg.strips[0].holster_pos)
    model, data = _build_synth_scene(
        cfg, finger_at=(hp0[0], hp0[1], hp0[2] + 0.020), finger_site=False
    )
    _set_goal(model, data, cfg)
    res_with = scorer_mod.BoxTapingScorer(
        cfg, dwell_seconds=0.04, robot_body_names=("left_robot_finger",)
    ).evaluate(model, data, sim_time=0.0, control_dt=0.04)
    self.assertFalse(res_with.success)
    self.assertIn("gun_not_reholstered_and_released", res_with.debug["reasons"])

    # Unretracted grasp site hovering above box -> 0.88.
    o = _origin(cfg)
    h = float(cfg.box_h)
    model, data = _build_synth_scene(
        cfg, finger_at=(float(o[0]), float(o[1]), float(o[2]) + h + 0.02)
    )
    _set_goal(model, data, cfg)
    rh = scorer_mod.BoxTapingScorer(
        cfg,
        dwell_seconds=0.04,
        robot_body_names=("left_robot_finger",),
        grasp_site_names=("left_pinch_site",),
    ).evaluate(model, data, sim_time=0.0, control_dt=0.04)
    self.assertAlmostEqual(rh.progress, 0.88)
    self.assertFalse(rh.debug["gripper_clear"])

    # Robot touching tape (contact scan, no grasp site).
    model, data = _build_synth_scene(
        cfg,
        tape_collide=True,
        finger_at=(float(o[0]), float(o[1]), float(o[2]) + h + 0.008),
        finger_site=False,
    )
    _set_goal(model, data, cfg)
    rt = scorer_mod.BoxTapingScorer(
        cfg, dwell_seconds=0.04, robot_body_names=("left_robot_finger",)
    ).evaluate(model, data, sim_time=0.0, control_dt=0.04)
    self.assertTrue(rt.debug["touch_pkg"])
    self.assertAlmostEqual(rt.progress, 0.88)

  def test_crush_debounce_rewind_and_non_finite(self) -> None:
    cfg = _task_config("easy")
    model, data = _build_synth_scene(cfg)
    sc = scorer_mod.BoxTapingScorer(
        cfg, dwell_seconds=0.08, crush_debounce_seconds=0.5
    )
    t = 0.0
    self.assertEqual(
        sc.evaluate(model, data, sim_time=t, control_dt=0.04).progress, 0.0
    )

    ok_pts = _box_points(cfg, 0.0, 0.0)
    _set_flex(model, data, cfg.box_name, ok_pts)
    _set_flex(model, data, "ctr_tape", _sealed_ctr(cfg, _sp(cfg, "ctr")))
    t += 0.04
    rpart = sc.evaluate(model, data, sim_time=t, control_dt=0.04)
    self.assertGreater(rpart.progress, 0.1)

    crushed = ok_pts.copy()
    crushed[int(cfg.top_corner_ids[0]), 2] -= 0.070
    _set_flex(model, data, cfg.box_name, crushed)
    for _ in range(12):
      t += 0.04
      self.assertFalse(
          sc.evaluate(model, data, sim_time=t, control_dt=0.04).failure
      )
    t += 0.04
    rlat = sc.evaluate(model, data, sim_time=t, control_dt=0.04)
    self.assertTrue(rlat.failure)
    self.assertEqual(rlat.progress, 0.0)
    self.assertEqual(rlat.debug["reason"], "box_crushed_unrecoverable")
    self.assertAlmostEqual(rlat.debug["pre_failure_progress"], rpart.progress)

    # Rewind clears latch.
    _set_goal(model, data, cfg)
    rr = sc.evaluate(
        model, data, sim_time=0.0, control_dt=0.04, at_episode_start=True
    )
    self.assertFalse(rr.failure)
    self.assertEqual(rr.debug["reason"], "waiting_dwell")

    # Non-finite caps pre_failure_progress at 0.85.
    data.qvel[0] = float("nan")
    rnf = sc.evaluate(model, data, sim_time=0.04, control_dt=0.04)
    self.assertTrue(rnf.failure)
    self.assertEqual(rnf.debug["reason"], "non_finite_state")
    self.assertAlmostEqual(rnf.debug["pre_failure_progress"], 0.85)

  def test_fn_robustness_corner_bead_sag_and_bow(self) -> None:
    cfg = _task_config("hard")
    yaw = _BOX_YAW + math.pi
    model, data = _build_synth_scene(cfg)
    _set_goal(model, data, cfg, yaw=yaw)

    def _eval() -> scorer_mod.ScoreResult:
      return scorer_mod.BoxTapingScorer(cfg, dwell_seconds=0.04).evaluate(
          model, data, sim_time=0.0, control_dt=0.04
      )

    sp_ea = _sp(cfg, "ea")
    nx = sp_ea.tape_nvert // _DEFAULT_EDGE_NY
    ep = _sealed_edge(cfg, sp_ea, -1, yaw=0.0) - _origin(cfg)[None, :]
    mid_idx = (nx // 2) * _DEFAULT_EDGE_NY + (_DEFAULT_EDGE_NY // 2)
    ep[mid_idx, 0] -= 0.013
    ep[mid_idx, 2] += 0.008
    _set_flex(model, data, "ea_tape", _to_world(cfg, ep, yaw=yaw))
    self.assertTrue(_eval().success)

    _set_goal(model, data, cfg, yaw=yaw)
    bloc = _box_local(cfg, 0.0, 0.0)
    top_mk = bloc[:, 2] > float(cfg.box_h) - 0.02
    bloc[top_mk, 2] -= 0.006
    _set_flex(model, data, cfg.box_name, _to_world(cfg, bloc, yaw=yaw))
    for nm, pts in (
        ("ctr_tape", _sealed_ctr(cfg, _sp(cfg, "ctr"), yaw=yaw)),
        ("ea_tape", _sealed_edge(cfg, sp_ea, -1, yaw=yaw)),
        ("eb_tape", _sealed_edge(cfg, _sp(cfg, "eb"), +1, yaw=yaw)),
    ):
      _set_flex(model, data, nm, pts + np.array([0.0, 0.0, -0.006]))
    self.assertTrue(_eval().success)

    bad_e = _sealed_edge(cfg, sp_ea, -1, inboard_only=True, yaw=yaw)
    _set_flex(model, data, "ea_tape", bad_e + np.array([0.0, 0.0, -0.006]))
    self.assertIn(
        "edge_wall_crease_incomplete_or_unbuffed", _eval().debug["reasons"]
    )

  def test_scorer_input_validation(self) -> None:
    cfg = _task_config("easy")
    extra_strip = dataclasses.replace(cfg.strips[1], name="extra", kind="extra")
    bad_count = dataclasses.replace(cfg, strips=(*cfg.strips, extra_strip))
    with self.assertRaises(ValueError):
      scorer_mod.BoxTapingScorer(bad_count)

    dup_strip = dataclasses.replace(cfg.strips[2], name="ea")
    bad_dup = dataclasses.replace(
        cfg, strips=(cfg.strips[0], cfg.strips[1], dup_strip)
    )
    with self.assertRaises(ValueError):
      scorer_mod.BoxTapingScorer(bad_dup)

    with self.assertRaises(ValueError):
      scorer_mod.BoxTapingScorer(cfg, dwell_seconds=float("nan"))
    with self.assertRaises(ValueError):
      scorer_mod.BoxTapingScorer(cfg, dwell_seconds=-0.1)
    with self.assertRaises(ValueError):
      scorer_mod.BoxTapingScorer(cfg, robot_contact_max_dist_m=-1e-3)
    with self.assertRaises(ValueError):
      scorer_mod.BoxTapingScorer(cfg, crush_debounce_seconds=float("inf"))
    with self.assertRaises(ValueError):
      scorer_mod.BoxTapingScorer(cfg, dwell_steps=-1)
    with self.assertRaises(ValueError):
      scorer_mod.ScoreThresholds(seam_max_dy_m=float("inf"))
    with self.assertRaises(ValueError):
      scorer_mod.ScoreThresholds(ctr_cover_required=float("nan"))

    model, data = _build_synth_scene(cfg)
    _set_goal(model, data, cfg)
    sc = scorer_mod.BoxTapingScorer(cfg, dwell_seconds=0.08)
    for bad_t, bad_dt in (
        (float("nan"), 0.04),
        (float("inf"), 0.04),
        (0.0, float("nan")),
        (0.0, float("inf")),
        (0.0, -0.04),
    ):
      with self.assertRaises(ValueError):
        sc.evaluate(model, data, sim_time=bad_t, control_dt=bad_dt)
    # Rejected calls do not corrupt internal dwell state.
    r1 = sc.evaluate(model, data, sim_time=0.0, control_dt=0.04)
    self.assertAlmostEqual(r1.progress, 0.95)
    r2 = sc.evaluate(model, data, sim_time=0.04, control_dt=0.04)
    self.assertTrue(r2.success)

    # Unrecognized explicit robot bodies or grasp sites fail closed.
    for bad_body in ("missing_robot_body", "world"):
      with self.assertRaises(KeyError):
        scorer_mod.BoxTapingScorer(cfg, robot_body_names=(bad_body,)).evaluate(
            model, data, sim_time=0.0, control_dt=0.04
        )
    with self.assertRaises(KeyError):
      scorer_mod.BoxTapingScorer(
          cfg, grasp_site_names=("missing_grasp_site",)
      ).evaluate(model, data, sim_time=0.0, control_dt=0.04)


class DeviceAndEnvContractTest(parameterized.TestCase):

  def test_device_rejects_warp_and_multiworld(self) -> None:
    cfg = _task_config("easy")
    model, data = _build_synth_scene(cfg)
    dev = task_mod.BoxTapingDevice(task_config=cfg)
    non_cpp_sim = _FakeSim(model, data, nworld=1, raw_data=object())
    with self.assertRaisesRegex(ValueError, "MjData"):
      dev.initialize(non_cpp_sim)
    multi_sim = _FakeSim(model, data, nworld=2)
    with self.assertRaisesRegex(ValueError, "nworld=1"):
      dev.initialize(multi_sim)

  def test_device_lifecycle_and_side_effect_free_reads(self) -> None:
    cfg = _task_config("easy")
    model, data = _build_synth_scene(cfg)
    _set_goal(model, data, cfg)
    sim = _FakeSim(model, data, nworld=1, control_dt=0.04)
    dev = task_mod.BoxTapingDevice(task_config=cfg, dwell_seconds=0.08)
    dev.initialize(sim)

    # reset() must never touch simulator.data or mj_data.
    dev.reset(_BrokenDataSim())

    # All-False on_begin_stepping is a no-op.
    dev.on_begin_stepping(sim, env_mask=torch.tensor([False]))
    self.assertEqual(dev.last_debug, {})

    dev.on_begin_stepping(sim, env_mask=torch.tensor([True]))
    m0 = dev.get_measurements(sim)
    ptr_s = m0["box_taping/success"].data_ptr()
    self.assertFalse(bool(m0["box_taping/success"][0]))
    self.assertAlmostEqual(float(m0["box_taping/progress"][0]), 0.95)
    self.assertAlmostEqual(float(dev.last_debug["dwell_s"]), 0.04)

    # Repeated get_measurements() must not advance dwell.
    for _ in range(5):
      m_rep = dev.get_measurements(sim)
      self.assertFalse(bool(m_rep["box_taping/success"][0]))
    self.assertAlmostEqual(float(dev.last_debug["dwell_s"]), 0.04)

    # on_step() completes dwell in-place (preserving tensor buffer address).
    sim.clock.episode_substep.fill_(20)
    data.time = 0.04
    dev.on_step(sim)
    m1 = dev.get_measurements(sim)
    self.assertEqual(m1["box_taping/success"].data_ptr(), ptr_s)
    self.assertTrue(bool(m1["box_taping/success"][0]))
    self.assertAlmostEqual(float(m1["box_taping/progress"][0]), 1.0)

    # All-False reset preserves completed state.
    dev.reset(sim, env_mask=torch.tensor([False]))
    self.assertTrue(bool(dev.get_measurements(sim)["box_taping/success"][0]))

    # Rewind via on_begin_stepping clears success.
    sim.clock.episode_substep.fill_(0)
    data.time = 0.0
    dev.on_begin_stepping(sim, env_mask=torch.tensor([True]))
    self.assertFalse(bool(dev.get_measurements(sim)["box_taping/success"][0]))

  @parameterized.named_parameters(("easy", "easy"), ("hard", "hard"))
  def test_registry_build_reset_clears_ipc_state_and_steps(
      self, preset: cfg_mod.DifficultyPreset
  ) -> None:
    reg = eval_registry.load(
        "mujoco_playground.tasks.evaluation.mujoco.box_taping.evals"
    )
    self.assertEqual(
        reg.list_ids(), ["box_taping/easy/dual_yam", "box_taping/hard/dual_yam"]
    )
    with self.assertRaises(KeyError):
      evals_mod.make_eval(preset, robot="unknown")
    spec = evaluation.EvalSpec(
        id=evals_mod.eval_id(preset),
        config_fn=lambda: evals_mod.make_eval(
            preset, include_cameras=False, episode_length_secs=0.08
        ),
    )
    env = evaluation.build_env(spec)
    sim = env.device_layer.sim
    assert sim is not None
    cfg = cfg_mod.make_config(preset)
    scene_nq = _EXPECTED_NQ[preset]
    self.assertEqual(sim.mj_model.nq, scene_nq + 16)
    self.assertEqual(sim.mj_model.nu, 14)
    self.assertEqual(sim.mj_model.neq, 5)
    self.assertEqual(sim.mj_model.nmocap, 0)
    self.assertAlmostEqual(float(sim.mj_model.opt.timestep), cfg.timestep)
    self.assertAlmostEqual(float(env.device_layer.control_timestep), 0.04)

    ts = env.reset()
    self.assertTrue(bool(torch.as_tensor(ts.first()).reshape(-1)[0]))
    q_home = np.asarray(sim.mj_model.key_qpos[0, :scene_nq], dtype=np.float64)
    np.testing.assert_allclose(sim.mj_data.qpos[:scene_nq], q_home, atol=1e-12)
    want_arm = np.array(
        (
            *yam_mod.HOME_ARM_QPOS,
            yam_mod.HOME_GRIP_M,
            yam_mod.HOME_GRIP_M,
        ),
        dtype=np.float64,
    )
    np.testing.assert_allclose(
        sim.mj_data.qpos[scene_nq:],
        np.concatenate([want_arm, want_arm]),
        atol=1e-12,
    )
    # Every gun subtree matches configured mass with zero gravcomp on non-robot
    # bodies.
    for sp in cfg.strips:
      gbid = int(
          mujoco.mj_name2id(
              sim.mj_model, mujoco.mjtObj.mjOBJ_BODY, f"{sp.name}_tape_gun"
          )
      )
      self.assertAlmostEqual(
          float(sim.mj_model.body_subtreemass[gbid]), 0.28, places=6
      )
      self.assertEqual(float(sim.mj_model.body_gravcomp[gbid]), 0.0)
    bt_devs = [
        d
        for d in env.device_layer.devices
        if isinstance(d, task_mod.BoxTapingDevice)
    ]
    self.assertLen(bt_devs, 1)
    robot_bodies = [
        mujoco.mj_id2name(sim.mj_model, mujoco.mjtObj.mjOBJ_BODY, bi) or ""
        for bi in range(1, int(sim.mj_model.nbody))
        if (
            mujoco.mj_id2name(sim.mj_model, mujoco.mjtObj.mjOBJ_BODY, bi) or ""
        ).startswith(("left/", "right/"))
    ]
    self.assertLen(robot_bodies, 24)

    # Dirty IPC state arrays and verify env.reset() zeroes them all.
    if sim.mj_model.nplastic > 0:
      sim.mj_data.plastic[:] = 0.123
    sim.mj_data.flexvert_lambda[:] = -5.0
    sim.mj_data.flexvert_conage[:] = 7
    sim.mj_data.qacc_warmstart[:] = 9.0
    sim.mj_data.qpos[0] += 0.5
    env.reset()
    if sim.mj_model.nplastic > 0:
      self.assertEqual(float(np.max(np.abs(sim.mj_data.plastic))), 0.0)
    self.assertEqual(float(np.max(np.abs(sim.mj_data.flexvert_lambda))), 0.0)
    self.assertEqual(int(np.max(np.abs(sim.mj_data.flexvert_conage))), 0)
    self.assertEqual(float(np.max(np.abs(sim.mj_data.qacc_warmstart))), 0.0)
    np.testing.assert_allclose(sim.mj_data.qpos[:scene_nq], q_home, atol=1e-12)

    # Dual-YAM action spec exposes 14 total actuated controls; step to timeout.
    act_spec = dict(env.action_spec())
    self.assertEqual(
        sum(int(np.prod(s.shape)) for s in act_spec.values()), 14, act_spec
    )
    home_ctrl = np.asarray(sim.mj_data.ctrl, dtype=np.float32).copy()
    action: dict[str, torch.Tensor] = {}
    offset = 0
    for key in sorted(act_spec):
      n = int(np.prod(act_spec[key].shape))
      action[key] = torch.from_numpy(
          home_ctrl[offset : offset + n].reshape((1, *act_spec[key].shape))
      )
      offset += n
    ts1 = env.step(action)
    self.assertFalse(bool(torch.as_tensor(ts1.last()).reshape(-1)[0]))
    ts2 = env.step(action)
    self.assertTrue(bool(torch.as_tensor(ts2.last()).reshape(-1)[0]))
    metrics = evaluation.get_episode_metrics(env)
    self.assertFalse(metrics.success)
    self.assertFalse(metrics.failure)
    self.assertEqual(metrics.final_progress, 0.0)
    self.assertEqual(metrics.max_progress, 0.0)

    # Failure termination triggers immediately when box is dropped off bench.
    env.reset()
    bfid = mujoco.mj_name2id(
        sim.mj_model, mujoco.mjtObj.mjOBJ_FLEX, cfg.box_name
    )
    bva = int(sim.mj_model.flex_vertadr[bfid])
    for k in range(int(sim.mj_model.flex_vertnum[bfid])):
      bid = int(sim.mj_model.flex_vertbodyid[bva + k])
      qa = int(sim.mj_model.jnt_qposadr[int(sim.mj_model.body_jntadr[bid])])
      sim.mj_data.qpos[qa + 2] -= 0.60
    sim.forward()
    ts_fail = env.step(action)
    self.assertTrue(bool(torch.as_tensor(ts_fail.last()).reshape(-1)[0]))
    fmetrics = evaluation.get_episode_metrics(env)
    self.assertTrue(fmetrics.failure)
    self.assertFalse(fmetrics.success)
    self.assertEqual(fmetrics.final_progress, 0.0)
    env.close()

    # Unembodied composition via `embodiments=()` and fixture forwarding work.
    bare_cfg = evals_mod.make_eval(
        preset,
        embodiments=(),
        fixture=cfg_mod.FixtureSpec(kind="tapered_m_top"),
        include_cameras=False,
        include_home_key=False,
    )
    bare_env = flat_scene.build_env(bare_cfg)
    self.assertEqual(dict(bare_env.action_spec()), {})
    bare_env.close()

  def test_robot_attach_preserves_flexcomp_home_keyframe(self) -> None:
    env_cfg, scene_info = scene_mod.box_taping_scene(
        "easy", include_cameras=False
    )()
    robot_spec = mujoco.MjSpec.from_string(
        '<mujoco model="dummy_arm"><worldbody>'
        '<body name="base" pos="0 0 0.5">'
        '<inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>'
        '<joint name="j0" type="hinge" axis="0 0 1"/>'
        '<body name="link1" pos="0.1 0 0">'
        '<inertial pos="0 0 0" mass="0.5" diaginertia="0.005 0.005 0.005"/>'
        '<joint name="j1" type="slide" axis="0 0 1"/>'
        '<site name="pinch_site" pos="0.05 0 0"/>'
        "</body></body></worldbody></mujoco>"
    )
    assert isinstance(env_cfg.base_scene, mujoco.MjSpec)
    self.assertIsNotNone(env_cfg.base_scene.frame(scene_mod.FLOOR_SLOT))
    self.assertIsNotNone(env_cfg.base_scene.frame(scene_mod.BENCH_SLOT))
    prefix = scene_utils.attach(
        env_cfg, robot_spec, name="dummy", frame=scene_mod.BENCH_SLOT
    )
    robot = task_mod.BoxTapingRobot(
        name="dummy",
        root_bodies=(f"{prefix}base",),
        grasp_sites=(f"{prefix}pinch_site",),
    )
    env_cfg = task_mod.BoxTapingTask()(env_cfg, scene_info, (robot,))
    env = flat_scene.build_env(env_cfg)
    sim = env.device_layer.sim
    assert sim is not None
    env.reset()

    sa_model, _, _ = scene_mod.compile_standalone(
        scene_info.config, include_home_key=True
    )
    q_home = np.asarray(sa_model.key_qpos[0], dtype=np.float64)
    scene_nq = int(q_home.shape[0])
    self.assertEqual(sim.mj_model.nq, scene_nq + 2)
    np.testing.assert_allclose(sim.mj_data.qpos[:scene_nq], q_home, atol=1e-12)
    # Robot joints sit after all scene flexcomp/gun joints.
    self.assertEqual(
        int(sim.mj_model.joint(f"{prefix}j0").qposadr[0]), scene_nq
    )
    self.assertEqual(
        int(sim.mj_model.joint(f"{prefix}j1").qposadr[0]), scene_nq + 1
    )
    env.close()


if __name__ == "__main__":
  absltest.main()
