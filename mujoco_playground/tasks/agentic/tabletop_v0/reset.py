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

"""Resetter for the agentic tasks: home pose + scattered objects."""

from collections.abc import Sequence
import dataclasses
from typing import Any

from mujoco_playground.tasks.agentic.tabletop_v0 import embodiment as embodiment_lib
from mujoco_playground.tasks.manipulation.pick_cube import reset as pick_reset
from reaf.simulation.torch import environment
from reaf.simulation.torch import noise
import torch


@dataclasses.dataclass(frozen=True)
class RingNeighbor:
  """An object placed at a fixed angular sector around a clutter target."""

  name: str
  angle_rad: float
  min_dist: float
  max_dist: float


@dataclasses.dataclass(frozen=True)
class ClutterRing:
  """Places `neighbors` tightly around `target`."""

  target: str
  neighbors: tuple[RingNeighbor, ...]


@dataclasses.dataclass(frozen=True)
class InitialStack:
  """Places `objects` in a vertical stack (bottom to top)."""

  objects: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class BarrierSplit:
  """Places `wall` along the table center with `side_a` and `side_b` across it."""

  wall: str
  side_a: str
  side_b: str


@dataclasses.dataclass(frozen=True)
class ContainedItem:
  """An object spawned inside a container at `spawn_z`."""

  obj: str
  container: str
  spawn_z: float


@dataclasses.dataclass(frozen=True)
class StartContained:
  """Spawns objects inside their starting containers."""

  items: tuple[ContainedItem, ...]


@dataclasses.dataclass(frozen=True)
class AngledSpawn:
  """Spawns `obj` rotated within `±[min_yaw_rad, max_yaw_rad]` with approach room."""

  obj: str
  min_yaw_rad: float
  max_yaw_rad: float
  approach_clearance: float


Layout = (
    ClutterRing | InitialStack | BarrierSplit | StartContained | AngledSpawn
)


class ScatterObjectsResetter(environment.EnvironmentReset):
  """Resets the arm to the home pose and scatters objects without overlap.

  Objects are scattered in the embodiment's spawn rectangle, further limited
  to a disc around its base axis that a top-down grasp can reach.

  Args:
    objects: (device name, rest height z, randomize yaw, footprint radius) per
      free object. Two objects are kept at least the sum of their radii plus
      `margin` apart in XY.
    robot: Embodiment name (see `embodiment.EMBODIMENTS`).
    margin: Extra XY clearance between footprints (m).
    layout: Optional structured spawn layout applied alongside free scatter.
  """

  def __init__(
      self,
      objects: Sequence[tuple[str, float, bool, float]],
      robot: str = "so101",
      margin: float = 0.02,
      layout: Layout | None = None,
  ):
    self._objects = tuple(objects)
    self._emb = embodiment_lib.get(robot)
    self._margin = margin
    self._layout = layout

  def _set_pose(
      self,
      name: str,
      env_mask: torch.Tensor,
      xy: torch.Tensor,
      z: float,
      yaw: torch.Tensor,
  ) -> None:
    """Writes a body's position, yaw quaternion, and zero velocity."""
    n, device = xy.shape[0], xy.device
    zeros = torch.zeros((n, 1), device=device)
    pos = torch.cat([xy, torch.full((n, 1), z, device=device)], -1)
    quat = torch.cat([torch.cos(yaw / 2), zeros, zeros, torch.sin(yaw / 2)], -1)
    dev = self._env.device_layer.get_device(name)
    dev.set_pos(env_mask, pos)
    dev.set_quat(env_mask, quat)
    dev.set_vel(env_mask, torch.zeros((n, 6), device=device))

  def _place_clutter(
      self,
      layout: ClutterRing,
      env_mask: torch.Tensor,
      by_name: dict[str, tuple[str, float, bool, float]],
      placed_xy: dict[str, torch.Tensor],
      placed_yaw: dict[str, torch.Tensor],
  ) -> None:
    c_xy = placed_xy[layout.target]
    c_yaw = placed_yaw[layout.target]
    n, device = c_xy.shape[0], c_xy.device
    for nb in layout.neighbors:
      _, rest_z, _, _ = by_name[nb.name]
      ang = (
          c_yaw
          + nb.angle_rad
          + noise.sample_uniform((n, 1), device, low=-0.08, high=0.08)
      )
      dist = noise.sample_uniform(
          (n, 1), device, low=nb.min_dist, high=nb.max_dist
      )
      b_xy = c_xy + torch.cat(
          [dist * torch.cos(ang), dist * torch.sin(ang)], -1
      )
      b_yaw = ang + noise.sample_uniform((n, 1), device, low=-0.12, high=0.12)
      self._set_pose(nb.name, env_mask, b_xy, rest_z, b_yaw)

  def _place_stack(
      self,
      layout: InitialStack,
      env_mask: torch.Tensor,
      by_name: dict[str, tuple[str, float, bool, float]],
      placed_xy: dict[str, torch.Tensor],
      placed_yaw: dict[str, torch.Tensor],
  ) -> None:
    base_name = layout.objects[0]
    base_xy = placed_xy[base_name]
    base_yaw = placed_yaw[base_name]
    z_top = 2.0 * by_name[base_name][1]
    for name in layout.objects[1:]:
      _, rest_z, _, _ = by_name[name]
      self._set_pose(name, env_mask, base_xy, z_top + rest_z, base_yaw)
      z_top += 2.0 * rest_z

  def _place_barrier(
      self,
      layout: BarrierSplit,
      env_mask: torch.Tensor,
      by_name: dict[str, tuple[str, float, bool, float]],
      n: int,
      device: torch.device,
  ) -> None:
    emb = self._emb
    zeros = torch.zeros((n, 1), device=device)
    cx = float(0.5 * (emb.spawn_x[0] + emb.spawn_x[1]))
    wx = torch.full((n, 1), cx, device=device) + noise.sample_uniform(
        (n, 1), device, low=-0.01, high=0.01
    )
    self._set_pose(
        layout.wall,
        env_mask,
        torch.cat([wx, zeros], -1),
        by_name[layout.wall][1],
        zeros,
    )
    side = torch.where(
        noise.sample_uniform((n, 1), device, low=-1.0, high=1.0) >= 0.0,
        torch.ones((n, 1), device=device),
        -torch.ones((n, 1), device=device),
    )
    x_lo = emb.spawn_x[0] + 0.015
    x_hi = min(emb.spawn_x[1] - 0.015, emb.base_xy[0] + emb.max_reach - 0.06)
    for name, sgn, y_lo, y_hi in (
        (layout.side_a, side, 0.082, 0.115),
        (layout.side_b, -side, 0.090, 0.110),
    ):
      _, rest_z, random_yaw, _ = by_name[name]
      ox = noise.sample_uniform((n, 1), device, low=x_lo, high=x_hi)
      oy = sgn * noise.sample_uniform((n, 1), device, low=y_lo, high=y_hi)
      yaw = (
          noise.sample_uniform((n, 1), device, low=-torch.pi, high=torch.pi)
          if random_yaw
          else zeros
      )
      self._set_pose(name, env_mask, torch.cat([ox, oy], -1), rest_z, yaw)

  def _place_contained(
      self,
      layout: StartContained,
      env_mask: torch.Tensor,
      placed_xy: dict[str, torch.Tensor],
  ) -> None:
    for item in layout.items:
      c_xy = placed_xy[item.container]
      yaw = noise.sample_uniform(
          (c_xy.shape[0], 1), c_xy.device, low=-torch.pi, high=torch.pi
      )
      self._set_pose(item.obj, env_mask, c_xy, item.spawn_z, yaw)

  def on_reset(self, config: Any, env_mask: torch.Tensor) -> None:
    del config
    n, xpu_device = self._env.nworld, self._env.xpu_device
    sim = self._env.device_layer.sim
    emb = self._emb
    prefix = embodiment_lib.ATTACHMENT_PREFIX
    mj_model = sim.mj_model
    qpos_ids = torch.tensor(
        [int(mj_model.joint(f"{prefix}{j}").qposadr[0]) for j in emb.mj_joints],
        dtype=torch.long,
        device=xpu_device,
    )
    dof_ids = torch.tensor(
        [int(mj_model.joint(f"{prefix}{j}").dofadr[0]) for j in emb.mj_joints],
        dtype=torch.long,
        device=xpu_device,
    )
    act_ids = torch.tensor(
        [int(mj_model.actuator(f"{prefix}{j}").id) for j in emb.joints],
        dtype=torch.long,
        device=xpu_device,
    )
    mj_home = torch.tensor(
        emb.follower_to_mj_qpos(emb.home_qpos),
        dtype=sim.data.qpos.dtype,
        device=xpu_device,
    )
    mask_q = env_mask.unsqueeze(-1).expand(n, len(qpos_ids))
    sim.data.qpos[:, qpos_ids] = torch.where(
        mask_q, mj_home.unsqueeze(0).expand(n, -1), sim.data.qpos[:, qpos_ids]
    )
    sim.data.qvel[:, dof_ids] = torch.where(
        mask_q,
        torch.zeros(
            (n, len(dof_ids)), dtype=sim.data.qvel.dtype, device=xpu_device
        ),
        sim.data.qvel[:, dof_ids],
    )
    follower = self._env.device_layer.get_device("follower")
    prev_ctrl = sim.data.ctrl[:, act_ids].clone()
    follower.set_substep_commands(
        sim,
        {
            k: torch.full(
                (n,), float(v), dtype=torch.float32, device=xpu_device
            )
            for k, v in zip(emb.goal_position_keys, emb.home_qpos)
        },
    )
    if not env_mask.all():
      mask_a = env_mask.unsqueeze(-1).expand(n, len(act_ids))
      sim.data.ctrl[:, act_ids] = torch.where(
          mask_a, sim.data.ctrl[:, act_ids], prev_ctrl
      )

    by_name = {o[0]: o for o in self._objects}
    deferred: set[str] = set()
    cluster_radius: dict[str, float] = {}
    angled: dict[str, AngledSpawn] = {}
    layout = self._layout
    if isinstance(layout, ClutterRing):
      deferred = {nb.name for nb in layout.neighbors}
      cluster_radius[layout.target] = max(
          nb.max_dist + by_name[nb.name][3] for nb in layout.neighbors
      )
    elif isinstance(layout, InitialStack) and len(layout.objects) > 1:
      deferred = set(layout.objects[1:])
    elif isinstance(layout, BarrierSplit):
      deferred = {layout.wall, layout.side_a, layout.side_b}
    elif isinstance(layout, StartContained):
      deferred = {item.obj for item in layout.items}
    elif isinstance(layout, AngledSpawn):
      angled[layout.obj] = layout

    placed: list[tuple[torch.Tensor, float]] = []
    placed_xy: dict[str, torch.Tensor] = {}
    placed_yaw: dict[str, torch.Tensor] = {}
    free_objs = [o for o in self._objects if o[0] not in deferred]
    # Largest footprint first so smaller objects fit around it.
    for name, rest_z, random_yaw, radius in sorted(
        free_objs, key=lambda o: -cluster_radius.get(o[0], o[3])
    ):
      eff_radius = cluster_radius.get(name, radius)
      if name in angled:
        ang_cfg = angled[name]
        x_lo = max(
            emb.spawn_x[0], emb.workspace_min[0] + ang_cfg.approach_clearance
        )
        x_hi = max(x_lo + 0.01, emb.spawn_x[1])
        xy = self._sample_xy(
            n,
            xpu_device,
            placed,
            eff_radius,
            x_bounds=(x_lo, x_hi),
            y_bounds=(emb.spawn_y[0] + 0.02, emb.spawn_y[1] - 0.02),
        )
        sign = torch.where(
            noise.sample_uniform((n, 1), xpu_device, low=-1.0, high=1.0) >= 0.0,
            torch.ones((n, 1), device=xpu_device),
            -torch.ones((n, 1), device=xpu_device),
        )
        yaw = sign * noise.sample_uniform(
            (n, 1),
            xpu_device,
            low=ang_cfg.min_yaw_rad,
            high=ang_cfg.max_yaw_rad,
        )
      else:
        xy = self._sample_xy(n, xpu_device, placed, eff_radius)
        yaw = (
            noise.sample_uniform(
                (n, 1), xpu_device, low=-torch.pi, high=torch.pi
            )
            if random_yaw
            else torch.zeros((n, 1), device=xpu_device)
        )
      self._set_pose(name, env_mask, xy, rest_z, yaw)
      placed.append((xy, eff_radius))
      placed_xy[name] = xy
      placed_yaw[name] = yaw

    if isinstance(layout, ClutterRing):
      self._place_clutter(layout, env_mask, by_name, placed_xy, placed_yaw)
    elif isinstance(layout, InitialStack) and len(layout.objects) > 1:
      self._place_stack(layout, env_mask, by_name, placed_xy, placed_yaw)
    elif isinstance(layout, BarrierSplit):
      self._place_barrier(layout, env_mask, by_name, n, xpu_device)
    elif isinstance(layout, StartContained):
      self._place_contained(layout, env_mask, placed_xy)

    pick_reset.clamp_qpos_to_limits(sim.model, sim.data, env_mask)

  def _sample_xy(
      self,
      n: int,
      device: torch.device,
      placed: Sequence[tuple[torch.Tensor, float]],
      radius: float,
      x_bounds: tuple[float, float] | None = None,
      y_bounds: tuple[float, float] | None = None,
  ) -> torch.Tensor:
    """Rejection-samples XY positions whose footprint clears `placed`."""
    xy = _sample_xy(n, device, self._emb, x_bounds=x_bounds, y_bounds=y_bounds)
    for _ in range(100):
      bad = torch.zeros(n, dtype=torch.bool, device=device)
      for other, other_radius in placed:
        min_dist = radius + other_radius + self._margin
        bad |= torch.linalg.norm(xy - other, dim=-1) < min_dist
      if not bad.any():
        break
      xy[bad] = _sample_xy(
          int(bad.sum().item()),
          device,
          self._emb,
          x_bounds=x_bounds,
          y_bounds=y_bounds,
      )
    return xy


def _sample_xy(
    n: int,
    device: torch.device,
    emb: embodiment_lib.Embodiment,
    x_bounds: tuple[float, float] | None = None,
    y_bounds: tuple[float, float] | None = None,
) -> torch.Tensor:
  """Samples XY in the spawn rectangle, within `max_reach` of the base."""
  sx = emb.spawn_x if x_bounds is None else x_bounds
  sy = emb.spawn_y if y_bounds is None else y_bounds
  low = torch.tensor([sx[0], sy[0]], device=device)
  high = torch.tensor([sx[1], sy[1]], device=device)
  base = torch.tensor(emb.base_xy, device=device)
  xy = noise.sample_uniform((n, 2), device, low=low, high=high)
  for _ in range(100):
    far = torch.linalg.norm(xy - base, dim=-1) > emb.max_reach
    if not far.any():
      break
    k = int(far.sum().item())
    xy[far] = noise.sample_uniform((k, 2), device, low=low, high=high)
  return xy
