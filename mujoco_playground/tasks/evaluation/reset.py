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

"""Generic scene and robot resetters for evaluation environments."""

from collections.abc import Callable
from collections.abc import Sequence
import functools

import numpy as np
from reaf.simulation.torch import environment
import torch

# Every `mjModel.key_*` state array copied by `mj_resetDataKeyframe`.
KEYFRAME_MODEL_FIELDS = frozenset({
    "key_time",
    "key_qpos",
    "key_qvel",
    "key_act",
    "key_mpos",
    "key_mquat",
    "key_ctrl",
    "key_plastic",
})

_MaskedWriter = Callable[[torch.Tensor, torch.Tensor], None]


def _round_robin_indices(
    env_mask: torch.Tensor, next_episode: torch.Tensor, count: int
) -> tuple[torch.Tensor, torch.Tensor]:
  """Assigns sequential round-robin pose indices to masked worlds."""
  mask = env_mask.to(device=next_episode.device, dtype=torch.bool)
  mask_long = mask.to(dtype=torch.long)
  offsets = (torch.cumsum(mask_long, dim=0) - 1).clamp_min(0)
  choice = torch.remainder(next_episode + offsets, count)
  next_episode.add_(mask_long.sum())
  return mask, choice


def _write_masked(
    dst: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor,
    row_idx: torch.Tensor,
) -> None:
  """Writes selected rows from `values` into `dst` on masked worlds."""
  selected = values.index_select(0, row_idx)
  if dst.ndim == 1:
    dst[:] = torch.where(mask, selected, dst)
    return
  mask_nd = mask.view(-1, *([1] * (dst.ndim - 1)))
  dst[:] = torch.where(mask_nd, selected, dst)


def _write_bound(
    setter: Callable[..., None],
    attr: str,
    values: torch.Tensor,
    mask: torch.Tensor,
    row_idx: torch.Tensor,
) -> None:
  """Writes selected rows from `values` via a bound `TorchWrapper` accessor."""
  setter(attr, values.index_select(0, row_idx), env_mask=mask)


class KeyframeResetter(environment.EnvironmentReset):
  """Resets model state from `<key>` keyframes in round-robin order.

  Copies all `mj_resetDataKeyframe` fields (`time`, `qpos`, `qvel`, `act`,
  `mocap_pos`, `mocap_quat`, `ctrl`, `plastic`). Register before robot
  resetters such as `HomeResetter`. No-op when `model.nkey == 0`.
  """

  def __init__(self) -> None:
    self._num_keys = 0
    self._writers: list[_MaskedWriter] = []
    self._next_episode = torch.zeros((), dtype=torch.long)

  def _add(self, dst: torch.Tensor, arr: np.ndarray, device: str) -> None:
    tensor = torch.tensor(arr, dtype=dst.dtype, device=device)
    self._writers.append(functools.partial(_write_masked, dst, tensor))

  def on_startup(self) -> None:
    if self._env is None or self._env.device_layer.sim is None:
      return
    sim = self._env.device_layer.sim
    model = sim.mj_model
    data = sim.data
    device = self._xpu_device or "cpu"
    self._writers = []
    self._num_keys = model.nkey
    self._next_episode = torch.zeros((), dtype=torch.long, device=device)
    if model.nkey == 0:
      return

    self._add(data.time, model.key_time, device)
    if model.nq > 0:
      self._add(data.qpos, model.key_qpos, device)
    if model.nv > 0:
      self._add(data.qvel, model.key_qvel, device)
    if model.na > 0:
      self._add(data.act, model.key_act, device)
    if model.nmocap > 0:
      self._add(
          data.mocap_pos,
          model.key_mpos.reshape(model.nkey, model.nmocap, 3),
          device,
      )
      self._add(
          data.mocap_quat,
          model.key_mquat.reshape(model.nkey, model.nmocap, 4),
          device,
      )
    if model.nu > 0:
      self._add(data.ctrl, model.key_ctrl, device)
    if model.nplastic > 0:
      self._add(data.plastic, model.key_plastic, device)

  def on_reset(self, config: object, env_mask: torch.Tensor) -> None:
    del config  # Unused.
    if not self._writers:
      return
    mask, choice = _round_robin_indices(
        env_mask, self._next_episode, self._num_keys
    )
    for write in self._writers:
      write(mask, choice)


class HomeResetter(environment.EnvironmentReset):
  """Resets named joints and actuators directly on MuJoCo sim data."""

  def __init__(
      self,
      *,
      joint_names: Sequence[str],
      qpos_poses: Sequence[Sequence[float]],
      actuator_names: Sequence[str] = (),
      ctrl_poses: Sequence[Sequence[float]] = (),
      act_poses: Sequence[Sequence[float]] | None = None,
  ) -> None:
    """Initializes the resetter.

    Args:
      joint_names: Joint names in `MjSpec` whose `qpos` is set and `qvel` is
        zeroed. Supports hinge, slide, ball, and free joints.
      qpos_poses: Non-empty sequence of `(total_nq,)` poses to cycle across
        episodes in round-robin order.
      actuator_names: Optional actuator names in `MjSpec` whose `ctrl` (and
        `act`, if stateful) are reset.
      ctrl_poses: Sequence of `(total_nu,)` targets matching `qpos_poses`.
        Required when `actuator_names` is non-empty.
      act_poses: Optional sequence of `(total_na,)` activation states matching
        `qpos_poses`. When omitted, activations for `actuator_names` are zeroed.
    """
    if not qpos_poses:
      raise ValueError("`qpos_poses` must be non-empty.")
    if actuator_names and len(ctrl_poses) != len(qpos_poses):
      raise ValueError(
          "`ctrl_poses` must have the same length as `qpos_poses`."
      )
    if act_poses is not None and len(act_poses) != len(qpos_poses):
      raise ValueError("`act_poses` must have the same length as `qpos_poses`.")
    self._joint_names = tuple(joint_names)
    self._actuator_names = tuple(actuator_names)
    self._raw_qpos_poses = qpos_poses
    self._raw_ctrl_poses = ctrl_poses
    self._raw_act_poses = act_poses
    self._num_poses = len(qpos_poses)
    self._writers: list[_MaskedWriter] = []
    self._next_episode = torch.zeros((), dtype=torch.long)

  def on_startup(self) -> None:
    if self._env is None or self._env.device_layer.sim is None:
      return
    sim = self._env.device_layer.sim
    spec = sim.mj_spec
    data = sim.data
    device = self._xpu_device or "cpu"
    self._writers = []
    self._next_episode = torch.zeros((), dtype=torch.long, device=device)

    if self._joint_names:
      joints = sim.data.bind(
          sim.model, [spec.joint(n) for n in self._joint_names]
      )
      qpos = torch.tensor(
          self._raw_qpos_poses, dtype=data.qpos.dtype, device=device
      )
      qvel_zeros = torch.zeros(
          (self._num_poses, joints.dof_id.numel()),
          dtype=data.qvel.dtype,
          device=device,
      )
      self._writers.append(
          functools.partial(_write_bound, joints.set, "qpos", qpos)
      )
      self._writers.append(
          functools.partial(_write_bound, joints.set, "qvel", qvel_zeros)
      )

    if self._actuator_names:
      actuators = sim.data.bind(
          sim.model, [spec.actuator(n) for n in self._actuator_names]
      )
      ctrl = torch.tensor(
          self._raw_ctrl_poses, dtype=data.ctrl.dtype, device=device
      )
      self._writers.append(
          functools.partial(_write_bound, actuators.set, "ctrl", ctrl)
      )
      if actuators.act_id.numel() > 0:
        act = (
            self._raw_act_poses
            if self._raw_act_poses is not None
            else np.zeros((self._num_poses, actuators.act_id.numel()))
        )
        self._writers.append(
            functools.partial(
                _write_bound,
                actuators.set,
                "act",
                torch.tensor(act, dtype=data.act.dtype, device=device),
            )
        )

  def on_reset(self, config: object, env_mask: torch.Tensor) -> None:
    del config  # Unused.
    if not self._writers:
      return
    mask, choice = _round_robin_indices(
        env_mask, self._next_episode, self._num_poses
    )
    for write in self._writers:
      write(mask, choice)
