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

"""Read-only Device exposing batched body kinematics and mass."""

from collections.abc import Mapping
from collections.abc import Sequence
from typing import Literal
from typing import override

from dm_env import specs
import mujoco
import numpy as np
from reaf.simulation.torch._src.common import math as reaf_math
from reaf.simulation.torch._src.core import device as device_module
from reaf.simulation.torch._src.core import mujoco_types
from reaf.simulation.torch._src.core import simulator as simulator_module
import torch

BodyStateMeasurement = Literal[
    "pos_w",
    "quat_w",
    "lin_vel_w",
    "ang_vel_w",
    "lin_vel_b",
    "ang_vel_b",
    "projected_gravity_b",
    "mass",
]

_MEASUREMENT_DIMS: dict[str, int] = {
    "pos_w": 3,
    "quat_w": 4,
    "lin_vel_w": 3,
    "ang_vel_w": 3,
    "lin_vel_b": 3,
    "ang_vel_b": 3,
    "projected_gravity_b": 3,
    "mass": 1,
}

_VEL_SENSORS = (
    ("lin_vel", "lin_vel_w", "lin_vel_b", mujoco.mjtSensor.mjSENS_FRAMELINVEL),
    ("ang_vel", "ang_vel_w", "ang_vel_b", mujoco.mjtSensor.mjSENS_FRAMEANGVEL),
)


class BodyStateDevice(device_module.Device):
  """Read-only privileged device exposing world (`_w`) and body (`_b`) state.

  `bodies` accepts exact body names or full-name regexes resolved in model
  order. All measurements are simulation-only ground truth at each body's frame
  origin (`mjOBJ_XBODY`, not CoM) with shape `(n_bodies, dim)`: `pos_w` (3),
  `quat_w` (4, `wxyz`), `lin_vel_w`/`ang_vel_w` (3, via MuJoCo
  `FRAMELINVEL`/`FRAMEANGVEL` sensors), `lin_vel_b`/`ang_vel_b` (3),
  `projected_gravity_b` (3, fixed unit `[0, 0, -1]` ignoring `opt.gravity`),
  and `mass` (1).
  """

  def __init__(
      self,
      *,
      name: str = "",
      bodies: str | Sequence[str],
      measurements: Sequence[BodyStateMeasurement] = (
          "pos_w",
          "quat_w",
          "lin_vel_w",
          "ang_vel_w",
      ),
  ) -> None:
    invalid = [m for m in measurements if m not in _MEASUREMENT_DIMS]
    if invalid:
      raise ValueError(
          f"Unknown BodyStateDevice measurement(s): {invalid}. "
          f"Supported: {sorted(_MEASUREMENT_DIMS)}."
      )
    self._name = name
    self._bodies: str | tuple[str, ...] = (
        bodies if isinstance(bodies, str) else tuple(bodies)
    )
    self._measurements: tuple[BodyStateMeasurement, ...] = tuple(measurements)
    self._vel_sensors = tuple(
        s
        for s in _VEL_SENSORS
        if s[1] in self._measurements or s[2] in self._measurements
    )

    self._body_names: tuple[str, ...] = ()
    self._body_ids: torch.Tensor | None = None
    self._sensor_slices: dict[str, slice] = {}
    self._gravity_w: torch.Tensor | None = None

  @property
  @override
  def name(self) -> str:
    return self._name

  @override
  def configure_spec(self, spec: mujoco.MjSpec) -> mujoco.MjSpec:
    spec = super().configure_spec(spec)
    self._body_names = tuple(
        mujoco_types.resolve_names(spec, mujoco.mjtObj.mjOBJ_BODY, self._bodies)
    )
    for prefix, _, _, sensor_type in self._vel_sensors:
      for body in self._body_names:
        spec.add_sensor(
            name=f"{self._name}/{prefix}/{body}",
            type=sensor_type,
            objtype=mujoco.mjtObj.mjOBJ_XBODY,
            objname=body,
        )
    return spec

  @override
  def initialize(self, simulator: simulator_module.Simulator) -> None:
    if not self._body_names:
      raise RuntimeError(
          f"BodyStateDevice {self._name!r}: configure_spec() must be called"
          " before initialize()."
      )
    mj_model = simulator.mj_model
    xpu_device = simulator.xpu_device
    self._body_ids = torch.tensor(
        [int(mj_model.body(n).id) for n in self._body_names],
        dtype=torch.long,
        device=xpu_device,
    )
    self._sensor_slices = {}
    for prefix, _, _, _ in self._vel_sensors:
      adrs = [
          int(mj_model.sensor(f"{self._name}/{prefix}/{body}").adr[0])
          for body in self._body_names
      ]
      start = adrs[0]
      assert adrs == [start + 3 * i for i in range(len(adrs))]
      self._sensor_slices[prefix] = slice(start, start + 3 * len(adrs))
    self._gravity_w = torch.tensor(
        [0.0, 0.0, -1.0], dtype=torch.float32, device=xpu_device
    ).expand(simulator.nworld, len(self._body_names), 3)
    if "mass" in self._measurements:
      _ = simulator.model.body_mass  # Trigger tiling before graph capture.

  @override
  def reset(
      self,
      simulator: simulator_module.Simulator,
      env_mask: torch.Tensor | None = None,
  ) -> None:
    del simulator, env_mask

  @override
  def substep_measurements_spec(self) -> Mapping[str, specs.Array]:
    n_bodies = len(self._body_names)
    return {
        f"{self._name}/{m}": specs.Array(
            shape=(n_bodies, _MEASUREMENT_DIMS[m]), dtype=np.float32
        )
        for m in self._measurements
    }

  @override
  def get_measurements(
      self,
      simulator: simulator_module.Simulator,
  ) -> Mapping[str, torch.Tensor]:
    assert self._body_ids is not None and self._gravity_w is not None
    data = simulator.data
    out: dict[str, torch.Tensor] = {}

    if "pos_w" in self._measurements:
      out[f"{self._name}/pos_w"] = data.xpos[:, self._body_ids].float()

    quat_w = data.xquat[:, self._body_ids].float()
    if "quat_w" in self._measurements:
      out[f"{self._name}/quat_w"] = quat_w

    for prefix, world_key, body_key, _ in self._vel_sensors:
      vel_w = (
          data.sensordata[:, self._sensor_slices[prefix]]
          .reshape(-1, len(self._body_names), 3)
          .float()
      )
      if world_key in self._measurements:
        out[f"{self._name}/{world_key}"] = vel_w
      if body_key in self._measurements:
        out[f"{self._name}/{body_key}"] = reaf_math.quat_rotate_inverse(
            quat_w, vel_w
        )

    if "projected_gravity_b" in self._measurements:
      out[f"{self._name}/projected_gravity_b"] = reaf_math.quat_rotate_inverse(
          quat_w, self._gravity_w
      )

    if "mass" in self._measurements:
      out[f"{self._name}/mass"] = (
          simulator.model.body_mass[:, self._body_ids].float().unsqueeze(-1)
      )

    return out
