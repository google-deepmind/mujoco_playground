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
"""Pure MuJoCo/NumPy runtime scorer for deformable H-tape box sealing.

Milestones:
  0.00: Initial state at reset (or unimproved vs baseline, or box not upright,
        or payload escaped on hard), or any latched unrecoverable failure
        (non-finite state, box plastically crushed for at least
        `crush_debounce_seconds` of consecutive sim time, or box / payload
        dropped off the bench toward the floor; transient crush spikes shorter
        than the debounce, on-bench tipping, and payload pop-out are recoverable
        so they gate completion without latching).
  (0, 0.85]: Partial progress above reset baseline over minor tuck, major
        closure and overlap order, seam, center top straddle and both center
        wraps, each edge top + adhered wall crease, and tape-complete reholsters
        (scaled by 0.25 while box is non-fatally deformed).
  0.88: Full H-tape seal geometry complete, payload retained, and all three guns
        reholstered un-gripped, but robot/gun still contacting or hovering over
        the package or tape not fully unthreaded clear of gun origins.
  0.92: Complete and hands-off but package/gun velocities not yet settled.
  0.95: Sealed, detached, settled; accumulating consecutive dwell time.
  1.00: Maintained for required dwell seconds.
"""

from collections.abc import Sequence
import dataclasses
import itertools
import math
import re
from typing import TypedDict

import mujoco
import numpy as np

_FLEX_OBJ = int(mujoco.mjtObj.mjOBJ_FLEX)
_BODY_OBJ = int(mujoco.mjtObj.mjOBJ_BODY)
_SITE_OBJ = int(mujoco.mjtObj.mjOBJ_SITE)
_GRASP_SITE_SUFFIXES = ("pinch_site", "grasp_site", "attachment_site")


def _find_by_suffix(
    model: mujoco.MjModel, obj_type: int, name: str
) -> tuple[int, str]:
  """Returns `(id, prefix)` for an exact or `/{name}` match, or `(-1, "")`."""
  exact = int(mujoco.mj_name2id(model, obj_type, name))
  if exact >= 0:
    return exact, ""
  count = {
      _FLEX_OBJ: int(model.nflex),
      _BODY_OBJ: int(model.nbody),
      _SITE_OBJ: int(model.nsite),
  }[obj_type]
  suf = f"/{name}"
  for i in range(count):
    cand = mujoco.mj_id2name(model, obj_type, i) or ""
    if cand.endswith(suf):
      return i, cand[: -len(name)]
  return -1, ""


def _resolve(
    model: mujoco.MjModel, obj_type: int, prefix: str, name: str
) -> int:
  for cand in (f"{prefix}{name}", name):
    idx = int(mujoco.mj_name2id(model, obj_type, cand))
    if idx >= 0:
      return idx
  idx, _ = _find_by_suffix(model, obj_type, name)
  return idx


def _descendants(model: mujoco.MjModel, roots: Sequence[int]) -> set[int]:
  res = {int(r) for r in roots if r > 0}
  changed = True
  while changed:
    changed = False
    for bid in range(1, int(model.nbody)):
      if bid not in res and int(model.body_parentid[bid]) in res:
        res.add(bid)
        changed = True
  return res


def _flex_body_ids(model: mujoco.MjModel, fid: int) -> set[int]:
  """Returns positive vertex and node body IDs associated with flex `fid`."""
  va, nv = int(model.flex_vertadr[fid]), int(model.flex_vertnum[fid])
  na, nn = int(model.flex_nodeadr[fid]), int(model.flex_nodenum[fid])
  ids = {int(model.flex_vertbodyid[va + k]) for k in range(nv)}
  ids.update(int(model.flex_nodebodyid[na + k]) for k in range(nn))
  ids.discard(0)
  ids.discard(-1)
  return ids


def _is_dropped(pts: np.ndarray, table_top_z: float) -> bool:
  return bool(
      float(np.mean(pts[:, 2])) < table_top_z - 0.10
      or float(np.min(pts[:, 2])) < table_top_z - 0.25
  )


def _mid_interp(x: float, a: np.ndarray, b: np.ndarray, col: int) -> float:
  return 0.5 * (
      float(np.interp(x, a[:, 0], a[:, col]))
      + float(np.interp(x, b[:, 0], b[:, col]))
  )


@dataclasses.dataclass(frozen=True)
class StripTaskConfig:
  """Per-strip configuration consumed by `BoxTapingScorer`."""

  name: str
  kind: str
  tape_name: str
  tape_nvert: int
  gun_body_name: str
  holster_pos: tuple[float, float, float]
  gun_bodies: tuple[str, ...] = ()
  holster_body: str = ""
  holster_yaw: float = 0.0


@dataclasses.dataclass(frozen=True)
class ScoreThresholds:
  """Geometric and settling thresholds consumed by `BoxTapingScorer`."""

  maj_max_deg: float = 8.0
  maj_min_deg: float = -14.0
  min_abs_deg: float = 14.0
  seam_max_dy_m: float = 0.014
  seam_max_dz_m: float = 0.010
  ctr_cover_required: float = 0.90
  ctr_wrap_min_mm: float = 35.0
  ctr_adh_frac_min: float = 0.70
  edge_cover_required: float = 0.85
  edge_adh_frac_min: float = 0.70
  rms_vel_max: float = 0.03
  max_vel_max: float = 0.08

  def __post_init__(self) -> None:
    for field, val in zip(dataclasses.fields(self), dataclasses.astuple(self)):
      if (
          isinstance(val, bool)
          or not isinstance(val, (int, float))
          or not math.isfinite(float(val))
      ):
        raise ValueError(
            f"Threshold {field.name!r} must be a finite number, got {val!r}."
        )


@dataclasses.dataclass(frozen=True)
class TaskConfig:
  """Task geometry and strip configuration consumed by `BoxTapingScorer`."""

  preset: str
  box_name: str
  strips: tuple[StripTaskConfig, ...]
  table_x_range: tuple[float, float]
  table_y_range: tuple[float, float]
  table_top_z: float
  box_l: float
  box_w: float
  box_h: float
  dz_min: float
  box_nvert: int
  points_local_rest: np.ndarray
  ref_ids: tuple[int, ...]
  bottom_ids: tuple[int, ...]
  wall_ids: tuple[int, ...]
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
  has_filler: bool = False
  payload_name: str | None = None
  box_radius: float = 0.001
  thresholds: ScoreThresholds = dataclasses.field(
      default_factory=ScoreThresholds
  )


class ScoreDebug(TypedDict, total=False):
  """Diagnostic fields emitted alongside `ScoreResult`."""

  raw_progress: float
  ctr_cov: float
  ctr_neg_mm: float
  ctr_neg_adh: float
  ctr_pos_mm: float
  ctr_pos_adh: float
  edge_neg_ok: bool
  edge_pos_ok: bool
  edge_neg_belly_mm: float
  edge_pos_belly_mm: float
  min_order_mm: float
  maj_lo_deg: float
  maj_hi_deg: float
  min_abs_deg: float
  seam_dy_mm: float
  wall_dev_mm: float
  payload_ok: bool
  geom_ok: bool
  reholstered_count: int
  hands_off: bool
  touch_pkg: bool
  unthreaded: bool
  gripper_clear: bool
  settled: bool
  rms_speed: float
  max_speed: float
  gun_speed: float
  dwell_s: float
  crush_s: float
  failure_latched: bool
  reason: str
  reasons: list[str]
  pre_failure_progress: float
  best_progress: float
  cur_progress_ignoring_fail: float


def _empty_debug() -> ScoreDebug:
  return {}


@dataclasses.dataclass(frozen=True)
class ScoreResult:
  """Single-step outcome returned by `BoxTapingScorer.evaluate`."""

  success: bool = False
  progress: float = 0.0
  failure: bool = False
  debug: ScoreDebug = dataclasses.field(default_factory=_empty_debug)


@dataclasses.dataclass(frozen=True)
class _StripBind:
  name: str
  kind: str
  tape_fid: int
  gun_root_bid: int
  gun_bodies: frozenset[int]
  holster_pos: tuple[float, float, float]
  holster_yaw: float


@dataclasses.dataclass(frozen=True)
class _Bindings:
  box_fid: int
  payload_fid: int
  strips: tuple[_StripBind, ...]
  pkg_flex: frozenset[int]
  all_gun_bodies: frozenset[int]
  robot_bodies: frozenset[int]
  grasp_sites: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class _EdgeEval:
  ok: bool
  cov_top: float
  cov_wall: float
  adh_frac: float
  loose_ok: bool
  belly_mm: float
  score: float


_BAD_EDGE = _EdgeEval(False, 0.0, 0.0, 0.0, False, 999.0, 0.0)


@dataclasses.dataclass
class _State:
  failed: bool = False
  fail_reason: str = ""
  dwell_s: float = 0.0
  crush_s: float = 0.0
  settled_steps: int = 0
  last_sim_time: float | None = None
  baseline_prog: float | None = None
  best_progress: float = 0.0
  reset_box: np.ndarray | None = None
  reset_tapes: dict[str, np.ndarray] | None = None


class BoxTapingScorer:
  """Stateful single-world evaluator for H-tape cardboard box sealing."""

  def __init__(
      self,
      task_config: TaskConfig,
      *,
      dwell_seconds: float = 0.8,
      dwell_steps: int | None = None,
      require_hands_off: bool = True,
      robot_contact_max_dist_m: float = 0.001,
      crush_debounce_seconds: float = 0.5,
      robot_body_names: Sequence[str] = (),
      grasp_site_names: Sequence[str] = (),
  ) -> None:
    self._cfg: TaskConfig = task_config
    strips_cfg = self._cfg.strips
    kinds = [s.kind for s in strips_cfg]
    if (
        len(kinds) != 3
        or kinds.count("center") != 1
        or kinds.count("edge") != 2
    ):
      raise ValueError(
          f"Expected exactly 1 center + 2 edge strips, got {kinds}"
      )
    strip_names = [s.name for s in strips_cfg]
    if len(set(strip_names)) != len(strip_names):
      raise ValueError(f"Duplicate strip names in task_config: {strip_names}")

    self._rest = np.asarray(self._cfg.points_local_rest, dtype=np.float64)
    self._ref_ids = list(self._cfg.ref_ids)
    self._ref_local = self._rest[self._ref_ids].copy()
    self._bottom_ids = list(self._cfg.bottom_ids)
    self._wall_ids = list(self._cfg.wall_ids)
    self._wall_xy = self._rest[self._wall_ids, :2].copy()
    self._cand_ids = sorted(set(self._cfg.wall_ids) | set(self._cfg.bottom_ids))
    hl0 = 0.5 * float(self._cfg.box_l)
    self._face_cols: dict[int, list[list[int]]] = {}
    for sgn in (-1, 1):
      fids = [
          vi
          for vi in self._cand_ids
          if sgn * float(self._rest[vi, 0]) >= hl0 - 1e-4
      ]
      rys = sorted({round(float(self._rest[vi, 1]), 6) for vi in fids})
      self._face_cols[sgn] = [
          [vi for vi in fids if abs(float(self._rest[vi, 1]) - ry) < 1e-5]
          for ry in rys
      ]

    self._thr: ScoreThresholds = self._cfg.thresholds

    for fname, fval in (
        ("dwell_seconds", dwell_seconds),
        ("robot_contact_max_dist_m", robot_contact_max_dist_m),
        ("crush_debounce_seconds", crush_debounce_seconds),
    ):
      val = float(fval)
      if not math.isfinite(val) or val < 0.0:
        raise ValueError(
            f"{fname} must be finite and non-negative, got {fval!r}."
        )
    if dwell_steps is not None and int(dwell_steps) < 0:
      raise ValueError(
          f"dwell_steps must be non-negative, got {dwell_steps!r}."
      )
    self._dwell_seconds = float(dwell_seconds)
    self._explicit_dwell_steps = (
        max(1, int(dwell_steps)) if dwell_steps is not None else None
    )
    self._require_hands_off = bool(require_hands_off)
    self._contact_max_dist = float(robot_contact_max_dist_m)
    self._crush_debounce_seconds = float(crush_debounce_seconds)
    self._robot_body_names = tuple(str(n) for n in robot_body_names)
    self._grasp_site_names = tuple(str(n) for n in grasp_site_names)
    self._cached_model: mujoco.MjModel | None = None
    self._bindings: _Bindings | None = None
    self._state = _State()

  def reset(self) -> None:
    """Clears episode latch, dwell, crush debounce, and baseline state."""
    self._state = _State()

  def _ensure_bindings(self, model: mujoco.MjModel) -> _Bindings:
    """Resolves and caches model object IDs for the box, tapes, guns, robot."""
    if self._cached_model is model and self._bindings is not None:
      return self._bindings
    cfg = self._cfg
    bfid, prefix = _find_by_suffix(model, _FLEX_OBJ, cfg.box_name)
    if bfid < 0:
      raise KeyError(f"Box flex {cfg.box_name!r} not found.")
    if int(model.flex_vertnum[bfid]) != cfg.box_nvert:
      raise ValueError("Box flex vert count mismatch vs task_config.")

    pkg = {bfid}
    pfid = -1
    if cfg.payload_name and cfg.has_filler:
      pfid = _resolve(model, _FLEX_OBJ, prefix, cfg.payload_name)
      if pfid < 0:
        raise KeyError(f"Payload flex {cfg.payload_name!r} not found.")
      pkg.add(pfid)

    strips: list[_StripBind] = []
    all_gun: set[int] = set()
    static_names = ["packing_bench"]
    for sp in cfg.strips:
      tfid = _resolve(model, _FLEX_OBJ, prefix, sp.tape_name)
      if tfid < 0:
        raise KeyError(f"Tape flex {sp.tape_name!r} not found.")
      if int(model.flex_vertnum[tfid]) != sp.tape_nvert:
        raise ValueError(f"Tape {sp.tape_name!r} vert count mismatch.")
      pkg.add(tfid)
      groot = _resolve(model, _BODY_OBJ, prefix, sp.gun_body_name)
      if groot <= 0:
        raise KeyError(f"Gun body {sp.gun_body_name!r} not found.")
      groots = [groot]
      for bn in sp.gun_bodies:
        bid = _resolve(model, _BODY_OBJ, prefix, bn)
        if bid > 0:
          groots.append(bid)
      gbs = frozenset(_descendants(model, groots))
      all_gun |= gbs
      if sp.holster_body:
        static_names.append(sp.holster_body)
      strips.append(
          _StripBind(
              name=sp.name,
              kind=sp.kind,
              tape_fid=tfid,
              gun_root_bid=groot,
              gun_bodies=gbs,
              holster_pos=sp.holster_pos,
              holster_yaw=sp.holster_yaw,
          )
      )

    excluded = set(all_gun)
    for static_bn in static_names:
      sb = _resolve(model, _BODY_OBJ, prefix, static_bn)
      if sb > 0:
        excluded |= _descendants(model, (sb,))
    for ff in pkg:
      excluded |= _flex_body_ids(model, ff)
      fname = mujoco.mj_id2name(model, _FLEX_OBJ, ff) or ""
      if fname:
        pat = re.compile(rf"^{re.escape(fname)}_\d+$")
        for bi in range(1, int(model.nbody)):
          bn = mujoco.mj_id2name(model, _BODY_OBJ, bi) or ""
          if pat.match(bn):
            excluded.add(bi)

    roots: list[int] = []
    for bn in self._robot_body_names:
      bid = int(mujoco.mj_name2id(model, _BODY_OBJ, bn))
      if bid <= 0:
        raise KeyError(f"Robot body {bn!r} not found.")
      if bid not in excluded:
        roots.append(bid)
    robot_bodies = frozenset(_descendants(model, roots) - excluded)

    grasp_sites: list[int] = []
    for sn in self._grasp_site_names:
      sid = int(mujoco.mj_name2id(model, _SITE_OBJ, sn))
      if sid < 0:
        raise KeyError(f"Grasp site {sn!r} not found.")
      grasp_sites.append(sid)
    if not grasp_sites and robot_bodies:
      for suffixes in (("pinch_site", "grasp_site"), _GRASP_SITE_SUFFIXES):
        grasp_sites = [
            si
            for si in range(int(model.nsite))
            if int(model.site_bodyid[si]) in robot_bodies
            and (mujoco.mj_id2name(model, _SITE_OBJ, si) or "").endswith(
                suffixes
            )
        ]
        if grasp_sites:
          break

    self._bindings = _Bindings(
        box_fid=bfid,
        payload_fid=pfid,
        strips=tuple(strips),
        pkg_flex=frozenset(pkg),
        all_gun_bodies=frozenset(all_gun),
        robot_bodies=robot_bodies,
        grasp_sites=tuple(sorted(set(grasp_sites))),
    )
    self._cached_model = model
    return self._bindings

  def _verts(
      self, model: mujoco.MjModel, data: mujoco.MjData, fid: int
  ) -> np.ndarray:
    va = int(model.flex_vertadr[fid])
    nv = int(model.flex_vertnum[fid])
    return np.asarray(data.flexvert_xpos[va : va + nv], dtype=np.float64).copy()

  def _fit_frame(
      self, bpts: np.ndarray
  ) -> tuple[np.ndarray, np.ndarray, float]:
    """Fits a rigid SE(3) box frame to the reference bottom and lower walls."""
    a = self._ref_local
    b = bpts[self._ref_ids]
    ca = a.mean(axis=0)
    cb = b.mean(axis=0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    rot = vt.T @ u.T
    if float(np.linalg.det(rot)) < 0.0:
      vt[-1, :] *= -1.0
      rot = vt.T @ u.T
    origin = cb - rot @ ca
    pred = (a @ rot.T) + origin[None, :]
    rms = float(np.sqrt(np.mean(np.sum((pred - b) ** 2, axis=1))))
    return origin, rot, rms

  def _speeds(
      self, model: mujoco.MjModel, data: mujoco.MjData, fids: Sequence[int]
  ) -> tuple[float, float]:
    """Returns `(rms_speed, max_speed)` across unique bodies of `fids`."""
    sq_sum = 0.0
    cnt = 0
    mx = 0.0
    seen: set[int] = set()
    for fid in fids:
      if fid < 0:
        continue
      for bid in _flex_body_ids(model, fid):
        if bid in seen:
          continue
        seen.add(bid)
        dof = int(model.body_dofadr[bid])
        if dof >= 0 and int(model.body_dofnum[bid]) == 3:
          v = data.qvel[dof : dof + 3]
          s2 = float(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
          sq_sum += s2
          cnt += 1
          if s2 > mx * mx:
            mx = math.sqrt(s2)
    return math.sqrt(sq_sum / max(1, cnt)), mx

  def _face_x_yz(
      self, bloc: np.ndarray, yv: np.ndarray, zv: np.ndarray, sign_x: int
  ) -> np.ndarray:
    """Interpolates bowed short-wall `x(y, z)` for `sign_x` in `{-1, +1}`."""
    cols = self._face_cols[sign_x]
    col_x = np.empty((len(cols), len(zv)), dtype=np.float64)
    col_y = np.empty((len(cols), len(zv)), dtype=np.float64)
    for ci, cids in enumerate(cols):
      cp = bloc[cids]
      oz = np.argsort(cp[:, 2])
      col_x[ci] = np.interp(zv, cp[oz, 2], cp[oz, 0])
      col_y[ci] = np.interp(zv, cp[oz, 2], cp[oz, 1])
    out = np.empty(len(zv), dtype=np.float64)
    for qi in range(len(zv)):
      yy = col_y[:, qi]
      od = np.argsort(yy)
      out[qi] = float(np.interp(yv[qi], yy[od], col_x[od, qi]))
    return out

  def _fail(
      self,
      state: _State,
      reason: str,
      *,
      cur_ign: float = 0.0,
      extra: ScoreDebug | None = None,
  ) -> ScoreResult:
    """Latches failure on `state` and returns a zero-progress failure result."""
    if not state.failed:
      state.failed = True
      state.fail_reason = reason
    state.settled_steps = 0
    state.dwell_s = 0.0
    best = float(state.best_progress)
    pre = float(np.clip(min(best, 0.85), 0.0, 0.85))
    dbg: ScoreDebug = {}
    if extra is not None:
      dbg.update(extra)
    dbg["reason"] = state.fail_reason
    dbg["reasons"] = [state.fail_reason]
    dbg["failure_latched"] = True
    dbg["pre_failure_progress"] = pre
    dbg["best_progress"] = best
    dbg["cur_progress_ignoring_fail"] = float(cur_ign)
    return ScoreResult(success=False, progress=0.0, failure=True, debug=dbg)

  def evaluate(
      self,
      model: mujoco.MjModel,
      data: mujoco.MjData,
      *,
      sim_time: float,
      control_dt: float,
      at_episode_start: bool = False,
  ) -> ScoreResult:
    """Evaluates `(model, data)` at `sim_time` and updates stateful latches."""
    now = float(sim_time)
    dt = float(control_dt)
    if not math.isfinite(now) or not math.isfinite(dt) or dt < 0.0:
      raise ValueError(
          "Expected finite sim_time and finite non-negative control_dt, got"
          f" sim_time={sim_time!r}, control_dt={control_dt!r}."
      )
    bind = self._ensure_bindings(model)
    state = self._state
    rewound = state.last_sim_time is not None and (
        now + 1e-6 < state.last_sim_time or (at_episode_start and now <= 1e-7)
    )
    if rewound:
      state = _State()
      self._state = state
    state.last_sim_time = now

    if not (
        np.all(np.isfinite(data.qpos))
        and np.all(np.isfinite(data.qvel))
        and np.all(np.isfinite(data.flexvert_xpos))
    ):
      return self._fail(state, "non_finite_state", cur_ign=0.0)

    new_fail: str | None = None
    cfg = self._cfg
    thr = self._thr
    bpts = self._verts(model, data, bind.box_fid)
    origin, rot, fit_rms = self._fit_frame(bpts)
    bloc = (bpts - origin[None, :]) @ rot
    tpts_w = {
        sb.name: self._verts(model, data, sb.tape_fid) for sb in bind.strips
    }
    tlocs = {nm: (tw - origin[None, :]) @ rot for nm, tw in tpts_w.items()}

    h = cfg.box_h
    hl = 0.5 * cfg.box_l
    hw = 0.5 * cfg.box_w
    dz_min = cfg.dz_min
    tz = cfg.table_top_z
    reasons: list[str] = []

    # Intact and upright checks.
    czs = bloc[list(cfg.top_corner_ids), 2]
    wall_dev = float(
        np.max(np.linalg.norm(bloc[self._wall_ids, :2] - self._wall_xy, axis=1))
    )
    crush_active = bool(
        np.any(czs < h - 0.055) or wall_dev > 0.050 or fit_rms > 0.030
    )
    if crush_active:
      state.crush_s += dt
      if state.crush_s + 1e-9 >= self._crush_debounce_seconds:
        new_fail = new_fail or "box_crushed_unrecoverable"
    else:
      state.crush_s = 0.0
    intact_ok = bool(
        np.all(czs >= h - dz_min - 0.025)
        and np.all(czs <= h + 0.015)
        and wall_dev < 0.025
        and fit_rms < 0.008
    )
    if not intact_ok:
      reasons.append("box_deformed")

    bz_wz = float(rot[2, 2])
    if _is_dropped(bpts, tz):
      new_fail = new_fail or "box_dropped_off_bench"
    x0, x1 = cfg.table_x_range
    y0, y1 = cfg.table_y_range
    nom_oz = tz + cfg.box_radius
    bot_w = bpts[self._bottom_ids]
    upright_ok = bool(
        bz_wz >= 0.978
        and abs(float(origin[2]) - nom_oz) <= 0.010
        and float(np.min(bot_w[:, 0])) >= x0 + 0.005
        and float(np.max(bot_w[:, 0])) <= x1 - 0.005
        and float(np.min(bot_w[:, 1])) >= y0 + 0.005
        and float(np.max(bot_w[:, 1])) <= y1 - 0.005
    )
    if not upright_ok:
      reasons.append("box_not_upright_on_bench")

    # Flap angles, top interpolation, overlap order, and seam.
    def _fangs(
        hinge_ids: tuple[int, ...],
        tip_ids: tuple[int, ...],
        ax: int,
        sgn: float,
    ) -> np.ndarray:
      dd = bloc[list(tip_ids)] - bloc[list(hinge_ids)]
      return np.degrees(np.arctan2(dd[:, 2], sgn * dd[:, ax]))

    maj = np.concatenate([
        _fangs(cfg.maj_pos_hinge, cfg.maj_pos_tip, 1, -1.0),
        _fangs(cfg.maj_neg_hinge, cfg.maj_neg_tip, 1, +1.0),
    ])
    mnr = np.concatenate([
        _fangs(cfg.min_pos_hinge, cfg.min_pos_tip, 0, -1.0),
        _fangs(cfg.min_neg_hinge, cfg.min_neg_tip, 0, +1.0),
    ])
    maj_lo, maj_hi = float(np.min(maj)), float(np.max(maj))
    min_abs = float(np.max(np.abs(mnr)))
    minors_ok = min_abs <= thr.min_abs_deg
    majors_ok = maj_hi <= thr.maj_max_deg and maj_lo >= thr.maj_min_deg
    if not minors_ok:
      reasons.append("minor_flaps_not_tucked")
    if not majors_ok:
      reasons.append("major_flaps_ajar_or_overpressed")

    mph_ids = list(cfg.maj_pos_hinge)
    mpa_ids = list(cfg.maj_pos_all)
    mna_ids = list(cfg.maj_neg_all)
    nx = len(mph_ids)
    nrows = len(mpa_ids) // nx

    def _flap_rows(all_ids: list[int]) -> list[np.ndarray]:
      out: list[np.ndarray] = []
      for ri in range(nrows):
        rp = bloc[all_ids[ri * nx : (ri + 1) * nx]]
        out.append(rp[np.argsort(rp[:, 0])])
      return out

    pos_rows = _flap_rows(mpa_ids)
    neg_rows = _flap_rows(mna_ids)
    tpp_s, tpn_s = pos_rows[-1], neg_rows[-1]
    hpp_s, hpn_s = pos_rows[0], neg_rows[0]

    def _interp_flap_z(
        rows: list[np.ndarray], qx: np.ndarray, qy: np.ndarray
    ) -> np.ndarray:
      rys = np.stack([np.interp(qx, r[:, 0], r[:, 1]) for r in rows], axis=0)
      rzs = np.stack([np.interp(qx, r[:, 0], r[:, 2]) for r in rows], axis=0)
      out = np.empty(len(qx), dtype=np.float64)
      for qi in range(len(qx)):
        od = np.argsort(rys[:, qi])
        out[qi] = float(np.interp(qy[qi], rys[od, qi], rzs[od, qi]))
      return out

    def _top_z(qx: np.ndarray, qy: np.ndarray) -> np.ndarray:
      smid = 0.5 * (
          np.interp(qx, tpp_s[:, 0], tpp_s[:, 1])
          + np.interp(qx, tpn_s[:, 0], tpn_s[:, 1])
      )
      return np.where(
          qy >= smid,
          _interp_flap_z(pos_rows, qx, qy),
          _interp_flap_z(neg_rows, qx, qy),
      )

    max_flap_z = float(np.max(bloc[mpa_ids + mna_ids, 2]))
    top_ceil = max(h, max_flap_z)

    # Payload retention.
    payload_ok = True
    payload_outside_carton = False
    if bind.payload_fid >= 0:
      pw = self._verts(model, data, bind.payload_fid)
      ploc = (pw - origin[None, :]) @ rot
      pc = ploc.mean(axis=0)
      if _is_dropped(pw, tz):
        new_fail = new_fail or "payload_dropped_off_bench"
      payload_outside_carton = bool(
          abs(float(pc[0])) > hl + 0.08
          or abs(float(pc[1])) > hw + 0.08
          or float(pc[2]) > h + 0.12
      )
      wall_pts = bloc[self._wall_ids]
      bx_lim, by_lim = (
          min(
              he + 0.028,
              max(he + 0.012, float(np.max(np.abs(wall_pts[:, ax]))) + 0.003),
          )
          for ax, he in ((0, hl), (1, hw))
      )
      payload_ok = bool(
          np.all(np.abs(ploc[:, 0]) <= bx_lim)
          and np.all(np.abs(ploc[:, 1]) <= by_lim)
          and float(ploc[:, 2].min()) >= -0.004
          and float(ploc[:, 2].max()) <= min(h + 0.028, max_flap_z + 0.003)
      )
      if payload_ok and maj_hi <= 25.0:
        hi_mk = ploc[:, 2] > h - 0.03
        if np.any(hi_mk):
          ptz = _top_z(ploc[hi_mk, 0], ploc[hi_mk, 1])
          if bool(np.any(ploc[hi_mk, 2] > ptz + 0.002)):
            payload_ok = False
      if not payload_ok:
        reasons.append("payload_outside_or_protruding")

    mhset = set(cfg.min_pos_hinge + cfg.min_neg_hinge)
    min_mg = float("inf")
    qm: dict[tuple[int, int], list[float]] = {
        (0, 0): [],
        (0, 1): [],
        (1, 0): [],
        (1, 1): [],
    }
    for vi in cfg.min_pos_all + cfg.min_neg_all:
      if vi in mhset:
        continue
      vx, vy, vz = float(bloc[vi, 0]), float(bloc[vi, 1]), float(bloc[vi, 2])
      for qyi, rows, use in (
          (1, pos_rows, vy >= -0.01),
          (0, neg_rows, vy <= 0.01),
      ):
        if not use:
          continue
        mz = float(_interp_flap_z(rows, np.array([vx]), np.array([vy]))[0])
        mg = mz - vz
        qm[(1 if vx >= 0 else 0, qyi)].append(mg)
        min_mg = min(min_mg, mg)
    order_ok = bool(
        min_mg > -0.0005
        and all(vals and float(np.mean(vals)) > 0.0005 for vals in qm.values())
    )
    if not order_ok:
      reasons.append("wrong_flap_overlap_order")

    tpp = bloc[list(cfg.maj_pos_tip)]
    tpn = bloc[list(cfg.maj_neg_tip)]
    sg = tpp[:, 1] - tpn[:, 1]
    max_dy = float(np.max(np.abs(sg)))
    seam_ok = bool(
        max_dy <= thr.seam_max_dy_m
        and float(np.max(np.abs(tpp[:, 2] - tpn[:, 2]))) <= thr.seam_max_dz_m
        and float(np.min(sg)) >= -0.002
    )
    if not seam_ok:
      reasons.append("seam_misaligned_or_gapped")

    x_nt = float(np.mean(bloc[list(cfg.min_neg_hinge), 0]))
    x_ft = float(np.mean(bloc[list(cfg.min_pos_hinge), 0]))

    # Center U-wrap.
    ctr_sb = next(sb for sb in bind.strips if sb.kind == "center")
    cloc = tlocs[ctr_sb.name]
    cdz = cloc[:, 2] - _top_z(cloc[:, 0], cloc[:, 1])
    cadh = (
        (cloc[:, 0] >= x_nt - 0.002)
        & (cloc[:, 0] <= x_ft + 0.002)
        & (np.abs(cloc[:, 1]) <= hw)
        & (cdz >= -0.0012)
        & (cdz <= 0.0042)
    )
    slo, shi = (x_nt, x_ft) if x_ft > x_nt + 0.05 else (-hl, hl)
    edges_x = np.linspace(slo, shi, 11)
    gbins = np.zeros(10, dtype=bool)
    for bi in range(10):
      xc = 0.5 * (edges_x[bi] + edges_x[bi + 1])
      rl = float(np.interp(xc, tpn_s[:, 0], tpn_s[:, 1])) - 0.006
      rh = float(np.interp(xc, tpp_s[:, 0], tpp_s[:, 1])) + 0.006
      mk = cadh & (cloc[:, 0] >= edges_x[bi]) & (cloc[:, 0] <= edges_x[bi + 1])
      if (
          np.any(mk)
          and float(cloc[mk, 1].min()) <= rl
          and float(cloc[mk, 1].max()) >= rh
      ):
        gbins[bi] = True
    ctr_cov = float(np.mean(gbins))
    bw = (shi - slo) / 10.0
    if np.any(gbins):
      gi = np.where(gbins)[0]
      end_gap = max(int(gi[0]), 9 - int(gi[-1])) * bw
    else:
      end_gap = cfg.box_l
    ctr_cover_ok = ctr_cov >= thr.ctr_cover_required and end_gap <= 0.022
    if not ctr_cover_ok:
      reasons.append("center_top_incomplete_or_not_straddling")

    def _ctr_end(sign_x: int) -> tuple[np.ndarray, np.ndarray, float, float]:
      xf = self._face_x_yz(bloc, cloc[:, 1], cloc[:, 2], sign_x)
      outward = sign_x * (cloc[:, 0] - xf)
      xend = x_ft if sign_x > 0 else x_nt
      sy = _mid_interp(xend, tpp_s, tpn_s, 1)
      sz = _mid_interp(xend, tpp_s, tpn_s, 2)
      href = _mid_interp(xend, hpp_s, hpn_s, 2)
      zhi = max(href, sz) + 0.005
      dy = np.abs(cloc[:, 1] - sy)
      on = (
          (np.abs(outward) <= 0.0045)
          & (dy <= 0.042)
          & (cloc[:, 2] <= zhi)
          & (cloc[:, 2] >= 0.0)
      )
      sl = (
          (outward >= -0.008)
          & (outward <= 0.014)
          & (dy <= 0.042)
          & (cloc[:, 2] <= zhi)
          & (cloc[:, 2] >= 0.0)
      )
      dep = (
          max(0.0, float(href - np.min(cloc[on, 2])) * 1e3)
          if np.any(on)
          else 0.0
      )
      bel = sl & (~cadh) & (cloc[:, 2] < min(href, sz) - 0.008)
      af = float(np.mean(on[bel])) if np.any(bel) else 0.0
      return on, sl, dep, af

    on_n, sl_n, cn_mm, cn_adh = _ctr_end(-1)
    on_p, sl_p, cp_mm, cp_adh = _ctr_end(+1)
    cacc = cadh | on_n | sl_n | on_p | sl_p
    cloose_ok = bool(
        np.all(cacc) and float(np.max(cloc[:, 2])) <= top_ceil + 0.04
    )
    if not cloose_ok:
      reasons.append("center_tape_loose_or_unsevered")
    wraps_ok = bool(
        cn_mm >= thr.ctr_wrap_min_mm
        and cn_adh >= thr.ctr_adh_frac_min
        and cp_mm >= thr.ctr_wrap_min_mm
        and cp_adh >= thr.ctr_adh_frac_min
    )
    if not wraps_ok:
      reasons.append("center_end_wrap_not_tamped")
    ctr_ok = ctr_cover_ok and cloose_ok and wraps_ok

    # Edge L-crease corner seals (unordered assignment).
    def _eval_edge(eloc: np.ndarray, sign_x: int) -> _EdgeEval:
      edz = eloc[:, 2] - _top_z(eloc[:, 0], eloc[:, 1])
      xf = self._face_x_yz(bloc, eloc[:, 1], eloc[:, 2], sign_x)
      outward = sign_x * (eloc[:, 0] - xf)
      mhp = bloc[list(cfg.min_pos_hinge if sign_x > 0 else cfg.min_neg_hinge)]
      mod = np.argsort(mhp[:, 1])
      z_lip = np.interp(eloc[:, 1], mhp[mod, 1], mhp[mod, 2])
      x_top_e = self._face_x_yz(bloc, eloc[:, 1], z_lip, sign_x)
      inward = sign_x * (x_top_e - eloc[:, 0])
      xend = x_ft if sign_x > 0 else x_nt
      ylo_e = float(np.interp(xend, hpn_s[:, 0], hpn_s[:, 1]))
      yhi_e = float(np.interp(xend, hpp_s[:, 0], hpp_s[:, 1]))
      if yhi_e <= ylo_e + 0.05:
        ylo_e, yhi_e = -hw, hw
      in_y = (eloc[:, 1] >= ylo_e - 0.002) & (eloc[:, 1] <= yhi_e + 0.002)
      z_lo_wall = z_lip - 0.042
      e_top = (
          in_y
          & (inward >= -0.004)
          & (inward <= 0.036)
          & (edz >= -0.0012)
          & (edz <= 0.0058)
      )
      e_wall = (
          in_y
          & (outward >= -0.005)
          & (outward <= 0.0065)
          & (eloc[:, 2] <= top_ceil + 0.006)
          & (eloc[:, 2] >= z_lo_wall)
      )
      corn_out = np.where(eloc[:, 2] >= z_lip - 0.002, 0.017, 0.014)
      e_corn = (
          in_y
          & (outward >= -0.010)
          & (outward <= corn_out)
          & (eloc[:, 2] <= top_ceil + 0.010)
          & (eloc[:, 2] >= z_lo_wall)
      )
      near_y_end = (
          (eloc[:, 1] <= ylo_e + 0.012) & (eloc[:, 1] >= ylo_e - 0.038)
      ) | ((eloc[:, 1] >= yhi_e - 0.012) & (eloc[:, 1] <= yhi_e + 0.038))
      e_end = (
          near_y_end
          & (inward <= 0.036)
          & (outward <= 0.022)
          & (eloc[:, 2] <= top_ceil + 0.012)
          & (eloc[:, 2] >= z_lo_wall - 0.005)
      )
      loose = bool(
          np.all(e_top | e_wall | e_corn | e_end)
          and float(np.max(eloc[:, 2])) <= top_ceil + 0.04
      )
      ye = np.linspace(ylo_e, yhi_e, 11)
      gt = gw = 0
      for bi in range(10):
        mk = (eloc[:, 1] >= ye[bi]) & (eloc[:, 1] <= ye[bi + 1])
        if np.any(mk & e_top & (inward >= 0.005)):
          gt += 1
        if np.any(mk & e_wall & (eloc[:, 2] <= z_lip - 0.004)):
          gw += 1
      ct_, cw_ = gt / 10.0, gw / 10.0
      bel = (
          in_y
          & (~e_top)
          & (outward >= -0.010)
          & (outward <= 0.025)
          & (eloc[:, 2] < z_lip - 0.003)
          & (eloc[:, 2] >= z_lo_wall - 0.005)
      )
      af = float(np.mean(e_wall[bel])) if np.any(bel) else 0.0
      belly = float(np.max(outward[bel])) * 1e3 if np.any(bel) else 999.0
      ok = bool(
          ct_ >= thr.edge_cover_required
          and cw_ >= thr.edge_cover_required
          and loose
          and af >= thr.edge_adh_frac_min
      )
      sc = (
          (10.0 if ok else 0.0)
          + ct_
          + cw_ * max(af, 0.1)
          + (0.2 if loose else 0.0)
      )
      return _EdgeEval(ok, ct_, cw_, af, loose, belly, sc)

    edge_sbs = [sb for sb in bind.strips if sb.kind == "edge"]
    if len(edge_sbs) == 2:
      a_n = _eval_edge(tlocs[edge_sbs[0].name], -1)
      a_p = _eval_edge(tlocs[edge_sbs[0].name], +1)
      b_n = _eval_edge(tlocs[edge_sbs[1].name], -1)
      b_p = _eval_edge(tlocs[edge_sbs[1].name], +1)
      if a_n.score + b_p.score >= b_n.score + a_p.score:
        edge_neg, edge_pos = a_n, b_p
      else:
        edge_neg, edge_pos = b_n, a_p
    else:
      edge_neg = edge_pos = _BAD_EDGE
    edges_ok = bool(edge_neg.ok and edge_pos.ok)
    if not edges_ok:
      if min(edge_neg.cov_top, edge_pos.cov_top) < thr.edge_cover_required:
        reasons.append("edge_top_seal_incomplete")
      if (
          min(edge_neg.cov_wall, edge_pos.cov_wall) < thr.edge_cover_required
          or min(edge_neg.adh_frac, edge_pos.adh_frac) < thr.edge_adh_frac_min
      ):
        reasons.append("edge_wall_crease_incomplete_or_unbuffed")
      if not (edge_neg.loose_ok and edge_pos.loose_ok):
        reasons.append("edge_tape_loose_or_unsevered")

    # Contact scan and 3-gun permutation reholster check.
    moving = bind.robot_bodies | bind.all_gun_bodies
    touch_pkg = False
    gripped_bids: set[int] = set()
    ncon = int(data.ncon)
    if ncon > 0:
      c_dist = np.asarray(data.contact.dist[:ncon], dtype=np.float64)
      c_geom = np.asarray(data.contact.geom[:ncon])
      c_flex = np.asarray(data.contact.flex[:ncon])
      gbid = model.geom_bodyid
      for ci_raw in np.flatnonzero(c_dist <= self._contact_max_dist):
        ci = int(ci_raw)
        g0, g1 = int(c_geom[ci, 0]), int(c_geom[ci, 1])
        b0 = int(gbid[g0]) if g0 >= 0 else -1
        b1 = int(gbid[g1]) if g1 >= 0 else -1
        if not touch_pkg:
          f0, f1 = int(c_flex[ci, 0]), int(c_flex[ci, 1])
          if (f0 in bind.pkg_flex and b1 in moving) or (
              f1 in bind.pkg_flex and b0 in moving
          ):
            touch_pkg = True
        if b0 in bind.all_gun_bodies and b1 in bind.robot_bodies:
          gripped_bids.add(b0)
        elif b1 in bind.all_gun_bodies and b0 in bind.robot_bodies:
          gripped_bids.add(b1)

    ns = len(bind.strips)
    fit_mat = np.zeros((ns, ns), dtype=bool)
    for gi_idx, sbg in enumerate(bind.strips):
      if sbg.gun_bodies & gripped_bids:
        continue
      rw = np.asarray(data.xpos[sbg.gun_root_bid], dtype=np.float64)
      grm = np.asarray(data.xmat[sbg.gun_root_bid], dtype=np.float64).reshape(
          3, 3
      )
      for hi, sbh in enumerate(bind.strips):
        dh = rw - np.asarray(sbh.holster_pos, dtype=np.float64)
        xdot = float(grm[0, 0]) * math.cos(sbh.holster_yaw) + float(
            grm[1, 0]
        ) * math.sin(sbh.holster_yaw)
        if (
            float(np.linalg.norm(dh[:2])) < 0.012
            and abs(float(dh[2])) < 0.008
            and float(grm[2, 2]) > 0.95
            and xdot > 0.95
        ):
          fit_mat[gi_idx, hi] = True
    best_reh = max(
        (
            sum(int(fit_mat[gi_idx, perm[gi_idx]]) for gi_idx in range(ns))
            for perm in itertools.permutations(range(ns))
        ),
        default=0,
    )
    reholster_ok = ns > 0 and best_reh == ns
    if not reholster_ok:
      reasons.append("gun_not_reholstered_and_released")

    geom_ok = bool(
        intact_ok
        and upright_ok
        and payload_ok
        and minors_ok
        and majors_ok
        and order_ok
        and seam_ok
        and ctr_ok
        and edges_ok
        and reholster_ok
    )

    min_sc = 1.0 - min(1.0, max(0.0, min_abs - thr.min_abs_deg) / 80.0)
    maj_sc = 1.0 - min(1.0, max(0.0, maj_hi - thr.maj_max_deg) / 90.0)
    wmin = max(thr.ctr_wrap_min_mm, 1e-6)
    caf = max(thr.ctr_adh_frac_min, 1e-6)
    cn_sc = min(1.0, cn_mm / wmin) * min(1.0, cn_adh / caf)
    cp_sc = min(1.0, cp_mm / wmin) * min(1.0, cp_adh / caf)
    ecr = max(thr.edge_cover_required, 1e-6)
    eaf = max(thr.edge_adh_frac_min, 1e-6)
    terms = [
        min_sc,
        maj_sc,
        1.0
        if (order_ok and minors_ok and maj_hi <= 15.0 and payload_ok)
        else 0.0,
        1.0 if seam_ok else 0.0,
        min(1.0, ctr_cov / max(thr.ctr_cover_required, 1e-6)),
        0.5 * (cn_sc + cp_sc),
        float(np.mean(cacc)),
        min(1.0, edge_neg.cov_top / ecr),
        min(1.0, edge_neg.cov_wall / ecr) * min(1.0, edge_neg.adh_frac / eaf),
        min(1.0, edge_pos.cov_top / ecr),
        min(1.0, edge_pos.cov_wall / ecr) * min(1.0, edge_pos.adh_frac / eaf),
        (best_reh / max(1, ns)) if (ctr_ok and edges_ok) else 0.0,
    ]
    raw_prog = float(np.mean(terms))
    if state.baseline_prog is None:
      state.baseline_prog = raw_prog
      state.reset_box = bpts.copy()
      state.reset_tapes = {nm: tw.copy() for nm, tw in tpts_w.items()}

    # Hands-off and unthreaded checks.
    unthreaded = True
    for sb in bind.strips:
      tl = tlocs[sb.name]
      tw = tpts_w[sb.name]
      if not bool(
          np.all(np.abs(tl[:, 0]) <= hl + 0.04)
          and np.all(np.abs(tl[:, 1]) <= hw + 0.04)
          and float(np.max(tl[:, 2])) <= top_ceil + 0.04
      ):
        unthreaded = False
      grw = np.asarray(data.xpos[sb.gun_root_bid], dtype=np.float64)
      if float(np.min(np.linalg.norm(tw - grw[None, :], axis=1))) <= 0.040:
        unthreaded = False
    gripper_clear = True
    for sid in bind.grasp_sites:
      sp_ = (np.asarray(data.site_xpos[sid], dtype=np.float64) - origin) @ rot
      if (
          abs(float(sp_[0])) < hl + 0.04
          and abs(float(sp_[1])) < hw + 0.04
          and -0.02 < float(sp_[2]) < top_ceil + 0.04
      ):
        gripper_clear = False
        break
    hands_off = unthreaded and (
        (not self._require_hands_off) or (not touch_pkg and gripper_clear)
    )

    rms_sp, max_sp = self._speeds(model, data, sorted(bind.pkg_flex))
    gun_sp = 0.0
    for sb in bind.strips:
      gd = int(model.body_dofadr[sb.gun_root_bid])
      if gd >= 0 and int(model.body_dofnum[sb.gun_root_bid]) == 6:
        gun_sp = max(
            gun_sp,
            float(np.linalg.norm(data.qvel[gd : gd + 3])),
            0.05 * float(np.linalg.norm(data.qvel[gd + 3 : gd + 6])),
        )
    max_sp = max(max_sp, gun_sp)
    settled = rms_sp <= thr.rms_vel_max and max_sp <= thr.max_vel_max

    debug: ScoreDebug = {
        "raw_progress": raw_prog,
        "ctr_cov": ctr_cov,
        "ctr_neg_mm": cn_mm,
        "ctr_neg_adh": cn_adh,
        "ctr_pos_mm": cp_mm,
        "ctr_pos_adh": cp_adh,
        "edge_neg_ok": edge_neg.ok,
        "edge_pos_ok": edge_pos.ok,
        "edge_neg_belly_mm": edge_neg.belly_mm,
        "edge_pos_belly_mm": edge_pos.belly_mm,
        "min_order_mm": min_mg * 1e3 if math.isfinite(min_mg) else -999.0,
        "maj_lo_deg": maj_lo,
        "maj_hi_deg": maj_hi,
        "min_abs_deg": min_abs,
        "seam_dy_mm": max_dy * 1e3,
        "wall_dev_mm": wall_dev * 1e3,
        "payload_ok": payload_ok,
        "geom_ok": geom_ok,
        "reholstered_count": best_reh,
        "hands_off": hands_off,
        "touch_pkg": touch_pkg,
        "unthreaded": unthreaded,
        "gripper_clear": gripper_clear,
        "settled": settled,
        "rms_speed": rms_sp,
        "max_speed": max_sp,
        "gun_speed": gun_sp,
        "dwell_s": 0.0,
        "crush_s": float(state.crush_s),
        "failure_latched": False,
        "reasons": reasons[:8],
    }

    base_p = float(state.baseline_prog)
    payload_bad_closed = payload_outside_carton or (
        (not payload_ok) and maj_hi < 25.0
    )

    def _shaped_progress(*, require_moved: bool) -> float:
      if (not upright_ok) or payload_bad_closed or raw_prog <= base_p + 1e-4:
        return 0.0
      if require_moved:
        moved = False
        if state.reset_box is not None and state.reset_tapes is not None:
          moved = float(
              np.max(np.linalg.norm(bpts - state.reset_box, axis=1))
          ) >= 0.005 or any(
              float(np.max(np.linalg.norm(tw - state.reset_tapes[nm], axis=1)))
              >= 0.005
              for nm, tw in tpts_w.items()
          )
        if not moved:
          return 0.0
      val = 0.85 * min(1.0, (raw_prog - base_p) / max(1e-6, 1.0 - base_p))
      return val * 0.25 if not intact_ok else val

    def _stage(
        prog: float,
        reason: str,
        *,
        reset_dwell: bool = True,
        override_reasons: bool = True,
    ) -> ScoreResult:
      if reset_dwell:
        state.settled_steps = 0
        state.dwell_s = 0.0
      state.best_progress = max(state.best_progress, prog)
      debug["reason"] = reason
      if override_reasons:
        debug["reasons"] = [reason]
      return ScoreResult(
          success=False, progress=prog, failure=False, debug=debug
      )

    if state.failed or new_fail is not None:
      cur_ign = (
          (0.88 if not hands_off else (0.92 if not settled else 0.95))
          if geom_ok
          else _shaped_progress(require_moved=False)
      )
      return self._fail(
          state,
          new_fail or state.fail_reason,
          cur_ign=float(np.clip(cur_ign, 0.0, 0.95)),
          extra=debug,
      )

    if not geom_ok:
      return _stage(
          float(np.clip(_shaped_progress(require_moved=True), 0.0, 0.85)),
          reasons[0] if reasons else "incomplete",
          override_reasons=False,
      )
    if not hands_off:
      return _stage(0.88, "not_hands_off_or_not_severed")
    if not settled:
      return _stage(0.92, "still_settling")

    state.settled_steps += 1
    state.dwell_s += dt
    debug["dwell_s"] = float(state.dwell_s)
    dwell_met = (
        state.settled_steps >= self._explicit_dwell_steps
        if self._explicit_dwell_steps is not None
        else (state.dwell_s + 1e-9 >= self._dwell_seconds)
    )
    if not dwell_met:
      return _stage(0.95, "waiting_dwell", reset_dwell=False)
    state.best_progress = 1.0
    debug["reason"] = "success"
    return ScoreResult(success=True, progress=1.0, failure=False, debug=debug)
