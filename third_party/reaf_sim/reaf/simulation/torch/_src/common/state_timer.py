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

"""Generic TaskLayer feature producer tracking boolean state durations."""

from collections.abc import Mapping
from typing import override

from dm_env import specs
import numpy as np
from reaf.simulation.torch._src.core import feature_producer
import torch


class StateTimer(feature_producer.FeatureProducer):
  """Tracks active/inactive durations and edge transitions of a thresholded signal.

  Consumes a single feature `input_key` with expected layout
  `(nworld, num_channels[, history[, dim]])` and reduces it to a boolean
  `(nworld, num_channels)` active state each control step (`value > threshold`,
  optionally taking the L2 norm over the last axis and/or `amax` over a substep
  history axis).

  Emits 7 `(nworld, num_channels)` `float32` features under `{name}/...`:

  - `active`: `1.0` when currently above `threshold`, else `0.0`.
  - `current_active_time`: consecutive seconds in the active state.
  - `current_inactive_time`: consecutive seconds in the inactive state.
  - `last_active_time`: duration of the previous active phase, latched on exit.
  - `last_inactive_time`: duration of the previous inactive phase, latched on
    entry.
  - `entered`: `1.0` on the single control step of a `0 -> 1` transition
    (equivalent to `first_contact` in Isaac Lab / `mjlab`), else `0.0`.
  - `exited`: `1.0` on the single control step of a `1 -> 0` transition
    (equivalent to `first_air` in Isaac Lab / `mjlab`), else `0.0`.
  """

  def __init__(
      self,
      *,
      name: str = "state_timer",
      input_key: str,
      num_channels: int = 1,
      threshold: float = 0.5,
      reduce_norm: bool = False,
      reduce_history: bool = False,
      control_timestep: float,
      nworld: int = 1,
      xpu_device: str = "cpu",
  ) -> None:
    """Initializes StateTimer with fixed-address `(nworld, num_channels)` buffers.

    When enabled, reductions always run in this order before thresholding:
    1. `reduce_norm`: L2 norm over the last axis (`dim=-1`).
    2. `reduce_history`: `amax` over the remaining last axis (`dim=-1`).
    3. Compare `> threshold` against expected shape `(nworld, num_channels)`.

    For other reduction orders or custom logic, preprocess the signal in a
    `SubstepMeasurementsProcessor` or upstream `FeatureProducer` and leave both
    flags `False`.

    Args:
      name: Component name prefix for emitted feature keys (`{name}/...`).
      input_key: Feature key to monitor.
      num_channels: Number of independent timers tracked per world (the `N` in
        `(nworld, N)`, e.g. `2` for biped feet, `1` for a scalar goal flag).
      threshold: Scalar threshold above which a channel is considered active.
      reduce_norm: If True, run step 1 (L2 norm over the last axis).
      reduce_history: If True, run step 2 (`amax` over the remaining last axis,
        after `reduce_norm` if both are True).
      control_timestep: Control step duration in seconds added to timers on each
        `on_step()` call.
      nworld: Number of parallel worlds.
      xpu_device: PyTorch device string for timer buffers.
    """
    if num_channels <= 0:
      raise ValueError(f"num_channels must be > 0, got {num_channels}.")
    if control_timestep <= 0.0:
      raise ValueError(f"control_timestep must be > 0, got {control_timestep}.")
    self._name = name
    self._input_key = input_key
    self._num_channels = num_channels
    self._threshold = threshold
    self._reduce_norm = reduce_norm
    self._reduce_history = reduce_history
    self._control_timestep = control_timestep

    device = torch.device(xpu_device)
    shape = (nworld, num_channels)
    self._zero = torch.zeros((), dtype=torch.float32, device=device)
    self._active = torch.zeros(shape, dtype=torch.float32, device=device)
    self._current_active_time = torch.zeros(
        shape, dtype=torch.float32, device=device
    )
    self._current_inactive_time = torch.zeros(
        shape, dtype=torch.float32, device=device
    )
    self._last_active_time = torch.zeros(
        shape, dtype=torch.float32, device=device
    )
    self._last_inactive_time = torch.zeros(
        shape, dtype=torch.float32, device=device
    )
    self._entered = torch.zeros(shape, dtype=torch.float32, device=device)
    self._exited = torch.zeros(shape, dtype=torch.float32, device=device)
    self._all_env_mask = torch.ones((nworld,), dtype=torch.bool, device=device)

  @property
  @override
  def name(self) -> str:
    return self._name

  @override
  def required_features_keys(self) -> set[str]:
    return {self._input_key}

  @override
  def produced_features_spec(self) -> Mapping[str, specs.Array]:
    return {
        f"{self._name}/{suffix}": specs.Array(
            shape=(self._num_channels,), dtype=np.float32
        )
        for suffix in (
            "active",
            "current_active_time",
            "current_inactive_time",
            "last_active_time",
            "last_inactive_time",
            "entered",
            "exited",
        )
    }

  def _detect_active(
      self, required_features: Mapping[str, torch.Tensor]
  ) -> torch.Tensor:
    """Reduces `input_key` (`(nworld, N, H[, D])`) to `(nworld, N)` bool."""
    x = required_features[self._input_key].to(
        device=self._active.device, dtype=torch.float32
    )
    if self._reduce_norm:
      x = torch.linalg.norm(x, dim=-1)
    elif x.ndim == (4 if self._reduce_history else 3) and x.shape[-1] == 1:
      x = x.squeeze(-1)
    if self._reduce_history:
      x = x.amax(dim=-1)
    if x.ndim == 1:
      x = x.unsqueeze(-1)
    if x.shape != self._active.shape:
      raise ValueError(
          f"{self._name}: input {self._input_key!r} reduced to shape"
          f" {tuple(x.shape)}, expected {tuple(self._active.shape)}."
      )
    return x > self._threshold

  def _resolve_mask(self, env_mask: torch.Tensor | None) -> torch.Tensor:
    mask = (
        self._all_env_mask
        if env_mask is None
        else env_mask.to(device=self._active.device)
    )
    return mask.unsqueeze(-1)

  @override
  def reset(self, env_mask: torch.Tensor | None = None) -> None:
    mask = self._resolve_mask(env_mask)
    for buf in (
        self._active,
        self._current_active_time,
        self._current_inactive_time,
        self._last_active_time,
        self._last_inactive_time,
        self._entered,
        self._exited,
    ):
      buf.masked_fill_(mask, 0.0)

  @override
  def on_begin_stepping(
      self,
      required_features: Mapping[str, torch.Tensor],
      env_mask: torch.Tensor | None = None,
  ) -> None:
    active = self._detect_active(required_features).float()
    mask = self._resolve_mask(env_mask)
    torch.where(mask, active, self._active, out=self._active)
    self._current_active_time.masked_fill_(mask, 0.0)
    self._current_inactive_time.masked_fill_(mask, 0.0)
    self._last_active_time.masked_fill_(mask, 0.0)
    self._last_inactive_time.masked_fill_(mask, 0.0)
    self._entered.masked_fill_(mask, 0.0)
    self._exited.masked_fill_(mask, 0.0)

  @override
  def on_step(self, required_features: Mapping[str, torch.Tensor]) -> None:
    dt = self._control_timestep
    active = self._detect_active(required_features)
    entered = active & (self._current_inactive_time > 0.0)
    exited = ~active & (self._current_active_time > 0.0)

    torch.where(
        entered,
        self._current_inactive_time + dt,
        self._last_inactive_time,
        out=self._last_inactive_time,
    )
    torch.where(
        exited,
        self._current_active_time + dt,
        self._last_active_time,
        out=self._last_active_time,
    )
    torch.where(
        active,
        self._current_active_time + dt,
        self._zero,
        out=self._current_active_time,
    )
    torch.where(
        active,
        self._zero,
        self._current_inactive_time + dt,
        out=self._current_inactive_time,
    )
    self._active.copy_(active.float())
    self._entered.copy_(entered.float())
    self._exited.copy_(exited.float())

  @override
  def produce_features(
      self, required_features: Mapping[str, torch.Tensor]
  ) -> Mapping[str, torch.Tensor]:
    """Returns read-only views aliasing internal step buffers; clone to retain."""
    del required_features
    return {
        f"{self._name}/active": self._active,
        f"{self._name}/current_active_time": self._current_active_time,
        f"{self._name}/current_inactive_time": self._current_inactive_time,
        f"{self._name}/last_active_time": self._last_active_time,
        f"{self._name}/last_inactive_time": self._last_inactive_time,
        f"{self._name}/entered": self._entered,
        f"{self._name}/exited": self._exited,
    }
