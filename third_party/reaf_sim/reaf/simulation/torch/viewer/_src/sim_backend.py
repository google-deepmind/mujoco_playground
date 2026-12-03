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

"""Simulation-side backend for reaf-sim Studio Viewer."""

from collections.abc import Sequence
import functools
import math
from typing import Any
from typing import Generic

import dm_env
from gdm_robotics.interfaces import environment as gdmr_env
from gdm_robotics.interfaces import policy as gdmr_policy
from gdm_robotics.interfaces import types as gdmr_types
import mujoco
from mujoco.studio import batch_fields
from mujoco.studio import messages
import mujoco_warp as mjw
import numpy as np
from reaf.simulation.torch import simulator as simulator_module
from reaf.simulation.torch import torch_wrapper
from reaf.simulation.torch import types
from reaf.simulation.viewer import sim_plugin
import torch
import tree


@functools.cache
def _streamable_model_fields() -> tuple[str, ...]:
  """Returns sorted batched `mjw.Model` fields supported by the Studio viewer."""
  batched = torch_wrapper.get_batch_mj_fields(torch_wrapper.MjObjType.MJ_MODEL)
  return tuple(sorted(batch_fields.SUPPORTED_MODEL_FIELDS & batched))


class TorchSimBackend(Generic[gdmr_types.PolicyDataType]):
  """Torch backend bridging Simulator to SimPlugin."""

  def __init__(
      self,
      environment: gdmr_env.Environment,
      policy: gdmr_policy.Policy[gdmr_types.PolicyDataType],
      simulator: simulator_module.Simulator,
      xpu_device: str,
      world_id: int,
      *,
      loggers: Sequence[Any] = (),
  ) -> None:
    self._environment = environment
    self._policy = policy
    self._policy_state = self._policy.initial_state()
    self._simulator = simulator
    self._xpu_device = xpu_device
    self._world_id = world_id
    self._loggers = list(loggers)
    self._timestep: dm_env.TimeStep | None = None

  def reward_spec(self) -> Any:
    """Returns the single-world reward spec for self._world_id."""
    return tree.map_structure(
        lambda s: dm_env.specs.Array(
            shape=s.shape[1:], dtype=s.dtype, name=s.name
        ),
        self._environment.reward_spec(),
    )

  def _to_world_timestep(
      self, batch_timestep: dm_env.TimeStep
  ) -> dm_env.TimeStep:
    """Extracts a single-world dm_env.TimeStep for self._world_id."""

    def to_world(x: torch.Tensor | np.ndarray) -> np.ndarray:
      x = torch.as_tensor(x)
      return (x[self._world_id] if x.ndim else x).detach().cpu().numpy()

    def to_world_obs(x: object) -> object:
      if not isinstance(x, (torch.Tensor, np.ndarray)):
        return x
      # Preserve the leading batch dim (1) so ReafViewerPlugin distinguishes
      # 4D+ camera images and 3D spatial maps from unbatched 1D vectors.
      if x.ndim > 0 and x.shape[0] == self._simulator.nworld:
        x = x[self._world_id : self._world_id + 1]
      return (
          x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x.copy()
      )

    reward = (
        None
        if batch_timestep.reward is None
        else tree.map_structure(to_world, batch_timestep.reward)
    )
    discount = (
        None
        if batch_timestep.discount is None
        else tree.map_structure(to_world, batch_timestep.discount)
    )
    observation = (
        None
        if batch_timestep.observation is None
        else tree.map_structure(to_world_obs, batch_timestep.observation)
    )
    return dm_env.TimeStep(
        step_type=dm_env.StepType(
            int(batch_timestep.step_type[self._world_id])
        ),
        reward=reward,
        discount=discount,
        observation=observation,
    )

  def reset(self) -> dm_env.TimeStep:
    """Resets the REAF environment and writes/resets episodic loggers."""
    # Episode ended - write loggers if resetting from a previous episode.
    if self._timestep is not None and self._loggers:
      for logger in self._loggers:
        logger.write()
    self._timestep = self._environment.reset()
    if self._loggers:
      for logger in self._loggers:
        logger.reset(self._timestep)
    return self._to_world_timestep(self._timestep)

  def step(self) -> dm_env.TimeStep:
    """Steps the policy and environment and records to episodic loggers."""
    assert self._timestep is not None
    with torch.no_grad():
      if self._timestep.step_type[self._world_id] == dm_env.StepType.FIRST:
        self._policy_state = self._policy.initial_state()
      (action, policy_extra), self._policy_state = self._policy.step(
          self._timestep, self._policy_state
      )
      self._timestep = self._environment.step(action)
    for logger in self._loggers:
      logger.record_action_and_next_timestep(
          action, self._timestep, policy_extra
      )
    return self._to_world_timestep(self._timestep)

  def sync_to_viewer(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Copies the state of `self._world_id` from the simulation into (model, data).

    Also syncs domain-randomized model fields and runs mj_forward so that
    derived quantities (xpos, xquat, ...) are up to date.

    Args:
      model: Destination MuJoCo model.
      data: Destination MuJoCo data.
    """
    sim = self._simulator
    world_id = self._world_id
    if sim.impl == types.Impl.CPP:
      # CPP impl: copy state using mj_getState/mj_setState.
      mjt_state = (
          int(mujoco.mjtState.mjSTATE_PHYSICS)
          | int(mujoco.mjtState.mjSTATE_MOCAP_POS)
          | int(mujoco.mjtState.mjSTATE_MOCAP_QUAT)
      )
      state = np.empty(mujoco.mj_stateSize(model, mjt_state))
      mujoco.mj_getState(
          model,
          sim.data.obj,  # pyrefly: ignore[bad-argument-type]
          state,
          mjt_state,  # pyrefly: ignore[bad-argument-type]
      )
      mujoco.mj_setState(model, data, state, mjt_state)
    else:
      # WARP impl: use mjw.get_data_into to copy from GPU.
      mjw.get_data_into(
          data,
          model,
          sim.data.obj,  # pyrefly: ignore[bad-argument-type]
          world_id=world_id,
      )

    # Sync domain-randomized and set_const-derived model fields.
    _sync_batched_model_fields(model, sim, world_id)

    # Run mj_forward to stabilize xfrc_applied computation of applyPerturbForce.
    mujoco.mj_forward(model, data)

  # WorldsBackend methods for streaming multiple worlds to Studio.

  def _normalize_world_ids(self, ids: np.ndarray) -> np.ndarray:
    """Filters `ids` to a 1D int64 array of valid world indices."""
    arr = np.asarray(ids, dtype=np.int64).reshape(-1)
    return arr[(arr >= 0) & (arr < self._simulator.nworld)]

  @property
  def nworld(self) -> int:
    return self._simulator.nworld

  @property
  def world_id(self) -> int:
    return self._world_id

  @property
  def timestep(self) -> dm_env.TimeStep | None:
    """The latest single-world timestep for `world_id`, or None before reset."""
    return (
        None
        if self._timestep is None
        else self._to_world_timestep(self._timestep)
    )

  def set_world_id(self, world_id: int) -> None:
    """Mirrors `world_id` into (model, data) from the next sync on."""
    new_id = min(max(int(world_id), 0), self.nworld - 1)
    # Clear any active perturbation force on the previous world.
    if new_id != self._world_id and self._simulator.impl != types.Impl.CPP:
      self._simulator.data.xfrc_applied[self._world_id].zero_()
    self._world_id = new_id

  def has_world_reset(self, ids: np.ndarray) -> bool:
    """Returns whether any world in `ids` is at step FIRST."""
    if self._timestep is None:
      return False
    step_type = torch.as_tensor(self._timestep.step_type)
    if step_type.ndim == 0:
      return int(step_type) == int(dm_env.StepType.FIRST)
    world_ids = self._normalize_world_ids(ids)
    if len(world_ids) == 0:
      return False
    idx = torch.as_tensor(world_ids, dtype=torch.long, device=step_type.device)
    return bool(torch.any(step_type[idx] == int(dm_env.StepType.FIRST)))

  def sync_worlds(
      self, model: mujoco.MjModel, ids: np.ndarray
  ) -> tuple[np.ndarray, int]:
    """Returns the pose state rows of worlds `ids`.

    Rows are `mj_getState` rows for `BATCH_STATE_SIG` (qpos, mocap_pos,
    mocap_quat): what the viewer needs to pose a world and nothing else, in
    one batched device-to-host copy.

    Args:
      model: The CPU model, for the state layout.
      ids: World indices to return.

    Returns:
      A `(len(ids), mj_stateSize(model, state_sig))` float64 array and the
      mjtState signature of its rows.
    """
    sim = self._simulator
    state_sig = messages.BATCH_STATE_SIG
    world_ids = self._normalize_world_ids(ids)
    count = len(world_ids)
    if count == 0:
      return np.empty((0, mujoco.mj_stateSize(model, state_sig))), state_sig

    # CPP backend holds a single world; read its pose via mj_getState.
    if sim.impl == types.Impl.CPP:
      state = np.empty((1, mujoco.mj_stateSize(model, state_sig)))
      mujoco.mj_getState(
          model,
          sim.data.obj,  # pyrefly: ignore[bad-argument-type]
          state[0],
          state_sig,  # pyrefly: ignore[bad-argument-type]
      )
      return state, state_sig

    # Warp backend: gather qpos and mocap poses in one device-to-host transfer.
    parts = []
    idx: torch.Tensor | None = None
    if model.nq > 0:
      qpos = torch.as_tensor(sim.data.qpos)
      idx = torch.as_tensor(world_ids, dtype=torch.long, device=qpos.device)
      parts.append(qpos[idx].reshape(count, -1))
    if model.nmocap > 0:
      mocap_pos = torch.as_tensor(sim.data.mocap_pos)
      if idx is None:
        idx = torch.as_tensor(
            world_ids, dtype=torch.long, device=mocap_pos.device
        )
      parts.append(mocap_pos[idx].reshape(count, -1))
      parts.append(torch.as_tensor(sim.data.mocap_quat)[idx].reshape(count, -1))
    if not parts:
      return np.empty((count, 0), dtype=np.float64), state_sig
    states = torch.cat(parts, dim=1).detach().cpu().numpy()
    return np.ascontiguousarray(states, dtype=np.float64), state_sig

  def world_model_fields(
      self, model: mujoco.MjModel, ids: np.ndarray
  ) -> dict[str, np.ndarray]:
    """Returns the per-world model fields of worlds `ids`.

    Only fields the viewer draws (`batch_fields.SUPPORTED_MODEL_FIELDS`) that
    carry a per-world leading dimension in the simulator's model and differ
    from the base model are returned, cast to the CPU model's dtype.

    Args:
      model: The CPU model, for field shapes and dtypes.
      ids: World indices to return.

    Returns:
      Field name to `(len(ids), *field_shape)` array.
    """
    sim = self._simulator
    world_ids = self._normalize_world_ids(ids)
    count = len(world_ids)
    if sim.impl == types.Impl.CPP or count == 0:
      return {}

    base_model = sim.mj_model  # What the viewer's `model` was compiled from.
    warp_model = sim.warp_model  # The mjw.Model under `sim.model`.
    idx: torch.Tensor | None = None
    fields: dict[str, np.ndarray] = {}
    for name in _streamable_model_fields():
      template = getattr(model, name)
      if template.size == 0:
        continue
      # Inspect mjw.Model directly: TorchWrapper.__getattr__ lazily tiles
      # untouched (1, ...) arrays to nworld and invalidates CUDA graph captures.
      if getattr(warp_model, name).shape[:1] != (sim.nworld,):
        continue  # Not per world: the same in every world.

      # Slice requested worlds, flattening matrix fields such as cam_mat0.
      tensor = torch.as_tensor(getattr(sim.model, name))
      if idx is None or idx.device != tensor.device:
        idx = torch.as_tensor(world_ids, dtype=torch.long, device=tensor.device)
      if tuple(tensor.shape[1:]) == template.shape:
        sliced = tensor[idx]
      elif math.prod(tensor.shape[1:]) == template.size:
        sliced = tensor[idx].reshape(count, *template.shape)
      else:
        continue

      # Omit fields that match the base model across every requested world.
      raw_arr = sliced.detach().cpu().numpy()
      base = getattr(base_model, name).astype(raw_arr.dtype, copy=False)
      if np.array_equal(raw_arr, np.broadcast_to(base, raw_arr.shape)):
        continue
      fields[name] = np.ascontiguousarray(raw_arr, dtype=template.dtype)
    return fields

  def apply_perturbation(self, xfrc_applied_cpu: np.ndarray) -> None:
    """Applies perturbation forces from viewer MjData to the Torch simulator."""
    xfrc_applied = torch.as_tensor(xfrc_applied_cpu, device=self._xpu_device)
    self._simulator.data.xfrc_applied[self._world_id].copy_(xfrc_applied)

  def apply_mocap(self, mocap_pos: np.ndarray, mocap_quat: np.ndarray) -> None:
    """Applies mocap poses from viewer MjData to the Torch simulator."""
    data = self._simulator.data
    data.mocap_pos[self._world_id].copy_(
        torch.as_tensor(mocap_pos, device=self._xpu_device)
    )
    data.mocap_quat[self._world_id].copy_(
        torch.as_tensor(mocap_quat, device=self._xpu_device)
    )

  def set_instruction(self, instruction: str) -> None:
    """Forwards a text instruction to the environment if supported."""
    sim_plugin.set_env_instruction(self._environment, instruction)


def _sync_batched_model_fields(
    model: mujoco.MjModel,
    sim: simulator_module.Simulator,
    world_id: int,
) -> None:
  """Copies batched model fields for `world_id` from `sim` into `model`."""
  warp_model = sim.warp_model if sim.impl == types.Impl.WARP else None
  targets = (
      (torch_wrapper.MjObjType.MJ_MODEL, model, sim.model, warp_model),
      (
          torch_wrapper.MjObjType.MJ_OPTION,
          model.opt,
          sim.model.opt,
          warp_model.opt if warp_model is not None else None,
      ),
  )
  synced_model_fields: list[str] = []
  for obj_type, dst_obj, src_obj, warp_obj in targets:
    for name in torch_wrapper.get_batch_mj_fields(obj_type):
      dst = getattr(dst_obj, name)
      if isinstance(dst, np.ndarray) and dst.size == 0:
        continue
      if warp_obj is not None:
        # mjw.put_model leaves untouched batched fields at leading dim 1 until
        # TorchWrapper lazily tiles them to nworld; skip untiled fields when
        # nworld > 1 so viewer sync does not tile them or invalidate CUDA graphs.
        leading_dim = getattr(warp_obj, name).shape[0]
        if sim.nworld > 1 and leading_dim == 1:
          continue
        if leading_dim != sim.nworld:
          raise ValueError(
              f'Expected {name} leading dim in (1, {sim.nworld}), got'
              f' {leading_dim}.'
          )
      val = getattr(src_obj, name)[world_id].detach().cpu().numpy()
      if isinstance(dst, np.ndarray):
        dst[:] = val.reshape(dst.shape)
      else:
        setattr(dst_obj, name, val.item())
      if obj_type == torch_wrapper.MjObjType.MJ_MODEL:
        synced_model_fields.append(name)

  # Refit geom bounding spheres when geom sizes or assets were updated without
  # a simulator set_const(), and clear sameframe shortcuts so mj_forward applies
  # updated local frames unconditionally.
  batch_fields.update_geom_rbound(model, synced_model_fields)
  sameframe_none = int(mujoco.mjtSameFrame.mjSAMEFRAME_NONE)
  model.body_sameframe[:] = sameframe_none
  model.body_simple[:] = 0
  model.geom_sameframe[:] = sameframe_none
  model.site_sameframe[:] = sameframe_none
