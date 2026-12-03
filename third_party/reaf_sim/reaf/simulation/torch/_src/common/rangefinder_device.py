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

"""Rangefinder device measuring ray data from site(s) or a camera."""

from collections.abc import Mapping
from collections.abc import Sequence
import math
from typing import Literal
from typing import override

from dm_env import specs
import mujoco
import numpy as np
from reaf.simulation.torch._src.core import device
from reaf.simulation.torch._src.core import simulator as simulator_module
import torch

_RAY_FIELDS: Mapping[str, tuple[int, int]] = {
    "dist": (int(mujoco.mjtRayDataField.mjRAYDATA_DIST), 1),
    "dir": (int(mujoco.mjtRayDataField.mjRAYDATA_DIR), 3),
    "origin": (int(mujoco.mjtRayDataField.mjRAYDATA_ORIGIN), 3),
    "point": (int(mujoco.mjtRayDataField.mjRAYDATA_POINT), 3),
    "normal": (int(mujoco.mjtRayDataField.mjRAYDATA_NORMAL), 3),
    "depth": (int(mujoco.mjtRayDataField.mjRAYDATA_DEPTH), 1),
}


class RangefinderDevice(device.Device):
  """Attaches or binds MuJoCo rangefinder sensor(s) to site(s) or a camera.

  Mirrors MuJoCo's ``<sensor>/<rangefinder>`` XML and ``MjsSensor`` API.
  Exposes ``f"{name}/{field}"`` for each enabled ``mjtRayDataField`` with shape
  ``(nworld, nrays)`` for scalar fields (``dist``, ``depth``) and
  ``(nworld, nrays, 3)`` for vector fields (``dir``, ``origin``, ``point``,
  ``normal``).
  """

  def __init__(
      self,
      *,
      name: str = "",
      site: str | Sequence[str] | None = None,
      camera: str | None = None,
      data: str | Sequence[str | mujoco.mjtRayDataField] | None = None,
      cutoff: float | None = None,
      noise: float | None = None,
      nsample: int | None = None,
      interp: Literal["zoh", "linear", "cubic"] | int | None = None,
      delay: float | None = None,
      interval: float | tuple[float, float] | None = None,
      user: Sequence[float] | None = None,
  ) -> None:
    """Initializes the rangefinder device."""
    sites = (site,) if isinstance(site, str) else tuple(site or ())
    if (site is not None) == (camera is not None) or (
        camera is None and not sites
    ):
      raise ValueError(f"{name}: specify exactly one of 'site' or 'camera'.")
    targets = (camera,) if camera is not None else sites
    if any(not t for t in targets):
      raise ValueError(f"{name}: 'site' and 'camera' names must be non-empty.")
    if len(set(targets)) != len(targets):
      raise ValueError(f"{name}: duplicate entries in 'site': {list(targets)}.")

    dataspec: int | None = None
    if data is not None:
      tokens = data.split() if isinstance(data, str) else list(data)
      if not tokens:
        raise ValueError(f"{name}: 'data' must be non-empty.")
      dataspec = 0
      for tok in tokens:
        if isinstance(tok, mujoco.mjtRayDataField):
          dataspec |= 1 << int(tok)
        elif isinstance(tok, str) and tok in _RAY_FIELDS:
          dataspec |= 1 << _RAY_FIELDS[tok][0]
        else:
          raise ValueError(f"{name}: unknown 'data' field {tok!r}.")

    if cutoff is not None and (not math.isfinite(cutoff) or cutoff < 0.0):
      raise ValueError(f"{name}: 'cutoff' must be non-negative, got {cutoff}.")

    sensor_attrs: dict[str, float | int | list[float]] = {}
    for attr, val in (
        ("cutoff", cutoff),
        ("noise", noise),
        ("nsample", nsample),
        ("delay", delay),
    ):
      if val is not None:
        sensor_attrs[attr] = val

    if interp is not None:
      interp_map = {"zoh": 0, "linear": 1, "cubic": 2}
      if isinstance(interp, str) and interp in interp_map:
        sensor_attrs["interp"] = interp_map[interp]
      elif (
          isinstance(interp, int)
          and not isinstance(interp, bool)
          and interp in (0, 1, 2)
      ):
        sensor_attrs["interp"] = interp
      else:
        raise ValueError(f"{name}: invalid 'interp' value {interp!r}.")

    if interval is not None:
      if isinstance(interval, (int, float)) and not isinstance(interval, bool):
        sensor_attrs["interval"] = [float(interval), 0.0]
      elif isinstance(interval, Sequence) and len(interval) == 2:
        sensor_attrs["interval"] = [float(interval[0]), float(interval[1])]
      else:
        raise ValueError(
            f"{name}: 'interval' must be a float or 2-tuple, got {interval!r}."
        )

    if user is not None:
      sensor_attrs["userdata"] = [float(v) for v in user]

    self._name = name
    self._objtype = (
        mujoco.mjtObj.mjOBJ_CAMERA
        if camera is not None
        else mujoco.mjtObj.mjOBJ_SITE
    )
    self._targets = targets
    self._dataspec = dataspec
    self._sensor_attrs = sensor_attrs

    # Populated in configure_spec() / initialize().
    self._sensor_names: tuple[str, ...] = ()
    self._fields: tuple[tuple[str, int | slice, int], ...] = ()
    self._stride = 0
    self._nray = 0
    self._sensor_indices: slice | torch.Tensor = slice(0, 0)

  @property
  @override
  def name(self) -> str:
    return self._name

  @override
  def configure_spec(self, spec: mujoco.MjSpec) -> mujoco.MjSpec:
    spec = super().configure_spec(spec)
    # Reuse existing matching rangefinder sensors instead of duplicating rays.
    existing = {
        s.objname: s
        for s in spec.sensors
        if s.type == mujoco.mjtSensor.mjSENS_RANGEFINDER
        and s.objtype == self._objtype
    }
    sensor_names: list[str] = []
    for objname in self._targets:
      default_name = f"{self._name}_{objname}_rangefinder"
      sensor = existing.get(objname)
      if sensor is None:
        dataspec = (
            self._dataspec
            if self._dataspec is not None
            else 1 << _RAY_FIELDS["depth"][0]
        )
        sensor = spec.add_sensor(
            name=default_name,
            type=mujoco.mjtSensor.mjSENS_RANGEFINDER,
            objtype=self._objtype,
            objname=objname,
            intprm=[dataspec, 0, 0],
        )
      else:
        if not sensor.name:
          sensor.name = default_name
        if self._dataspec is not None:
          sensor.intprm[0] = self._dataspec

      for attr, val in self._sensor_attrs.items():
        setattr(sensor, attr, val)
      sensor_names.append(sensor.name)

    self._sensor_names = tuple(sensor_names)
    return spec

  @override
  def initialize(self, simulator: simulator_module.Simulator) -> None:
    if not self._sensor_names:
      raise ValueError(
          f"{self._name}: call configure_spec() before initialize()."
      )
    mjm = simulator.mj_model
    sensor_ids = [int(mjm.sensor(name).id) for name in self._sensor_names]

    dataspecs = {int(mjm.sensor_intprm[sid, 0]) for sid in sensor_ids}
    if len(dataspecs) != 1:
      raise ValueError(
          f"{self._name}: bound rangefinder sensors must share the same 'data'"
          f" fields, got bitmasks {sorted(dataspecs)}."
      )
    dataspec = next(iter(dataspecs))

    # Precompute measurement keys and per-ray slices in canonical field order.
    fields: list[tuple[str, int | slice, int]] = []
    offset = 0
    for field_name, (bit, dim) in _RAY_FIELDS.items():
      if dataspec & (1 << bit):
        idx = offset if dim == 1 else slice(offset, offset + dim)
        fields.append((f"{self._name}/{field_name}", idx, dim))
        offset += dim
    self._fields = tuple(fields)
    self._stride = offset

    adrs = [int(mjm.sensor_adr[sid]) for sid in sensor_ids]
    dims = [int(mjm.sensor_dim[sid]) for sid in sensor_ids]
    self._nray = sum(dims) // self._stride

    # Use a zero-copy slice when contiguous; otherwise precompute gather IDs.
    if all(adrs[i + 1] == adrs[i] + dims[i] for i in range(len(adrs) - 1)):
      self._sensor_indices = slice(adrs[0], adrs[-1] + dims[-1])
    else:
      indices: list[int] = []
      for adr, dim in zip(adrs, dims):
        indices.extend(range(adr, adr + dim))
      self._sensor_indices = torch.tensor(
          indices, dtype=torch.long, device=simulator.data.sensordata.device
      )

  @override
  def reset(
      self,
      simulator: simulator_module.Simulator,
      env_mask: torch.Tensor | None = None,
  ) -> None:
    del simulator, env_mask

  @override
  def substep_measurements_spec(self) -> Mapping[str, specs.Array]:
    return {
        key: specs.Array(
            shape=(self._nray,) if dim == 1 else (self._nray, dim),
            dtype=np.float32,
        )
        for key, _, dim in self._fields
    }

  @override
  def get_measurements(
      self, simulator: simulator_module.Simulator
  ) -> Mapping[str, torch.Tensor]:
    raw = simulator.data.sensordata[:, self._sensor_indices]
    shaped = raw.view(raw.shape[0], self._nray, self._stride)
    return {key: shaped[:, :, idx] for key, idx, _ in self._fields}
