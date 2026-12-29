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

"""Read-only Device exposing local-frame MuJoCo IMU sensors on a site."""

from collections.abc import Mapping
from collections.abc import Sequence
from typing import Literal
from typing import override

from dm_env import specs
import mujoco
import numpy as np
from reaf.simulation.torch._src.core import device as device_module
from reaf.simulation.torch._src.core import simulator as simulator_module
import torch

ImuMeasurement = Literal["ang_vel", "projected_gravity", "lin_acc", "lin_vel"]

_SITE_SENSORS: dict[str, mujoco.mjtSensor] = {
    "ang_vel": mujoco.mjtSensor.mjSENS_GYRO,
    "lin_acc": mujoco.mjtSensor.mjSENS_ACCELEROMETER,
    "lin_vel": mujoco.mjtSensor.mjSENS_VELOCIMETER,
}

_VALID_MEASUREMENTS: frozenset[str] = frozenset(
    (*_SITE_SENSORS, "projected_gravity")
)


class ImuDevice(device_module.Device):
  """Read-only device exposing local-frame IMU sensors on a MuJoCo site.

  Unlike `BodyStateDevice` (which reads privileged multi-body kinematics),
  `ImuDevice` attaches local-frame sensors to a single IMU site in
  `configure_spec()` and exposes `(3,)` measurements: `ang_vel` (`gyro`),
  `lin_acc` (`accelerometer`), `projected_gravity` (negated world `+Z`
  `framezaxis` in site frame), and `lin_vel` (`velocimeter`; requires a state
  estimator on hardware).
  """

  def __init__(
      self,
      *,
      name: str = "",
      site: str,
      measurements: Sequence[ImuMeasurement] = (
          "ang_vel",
          "projected_gravity",
      ),
      privileged_measurements: Sequence[str] = (),
  ) -> None:
    super().__init__(privileged_measurements=privileged_measurements)
    if not measurements:
      raise ValueError("ImuDevice requires at least one measurement.")
    invalid = [m for m in measurements if m not in _VALID_MEASUREMENTS]
    if invalid:
      raise ValueError(
          f"Unknown ImuDevice measurement(s): {invalid}. "
          f"Supported: {sorted(_VALID_MEASUREMENTS)}."
      )
    self._name = name
    self._site = site
    self._measurements: tuple[ImuMeasurement, ...] = tuple(
        dict.fromkeys(measurements)
    )
    self._configured = False
    self._sensor_slices: dict[str, slice] = {}

  @property
  @override
  def name(self) -> str:
    return self._name

  @override
  def configure_spec(self, spec: mujoco.MjSpec) -> mujoco.MjSpec:
    spec = super().configure_spec(spec)
    for m in self._measurements:
      sensor_name = f"{self._name}/{m}"
      if m == "projected_gravity":
        spec.add_sensor(
            name=sensor_name,
            type=mujoco.mjtSensor.mjSENS_FRAMEZAXIS,
            objtype=mujoco.mjtObj.mjOBJ_BODY,
            objname="world",
            reftype=mujoco.mjtObj.mjOBJ_SITE,
            refname=self._site,
        )
      else:
        spec.add_sensor(
            name=sensor_name,
            type=_SITE_SENSORS[m],
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname=self._site,
        )
    self._configured = True
    return spec

  @override
  def initialize(self, simulator: simulator_module.Simulator) -> None:
    if not self._configured:
      raise RuntimeError(
          f"ImuDevice {self._name!r}: configure_spec() must be called before"
          " initialize()."
      )
    mj_model = simulator.mj_model
    self._sensor_slices = {}
    for m in self._measurements:
      adr = int(mj_model.sensor(f"{self._name}/{m}").adr[0])
      self._sensor_slices[m] = slice(adr, adr + 3)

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
        f"{self._name}/{m}": specs.Array(shape=(3,), dtype=np.float32)
        for m in self._measurements
    }

  @override
  def get_measurements(
      self,
      simulator: simulator_module.Simulator,
  ) -> Mapping[str, torch.Tensor]:
    assert self._sensor_slices, "initialize() must be called first."
    sensordata = simulator.data.sensordata
    out: dict[str, torch.Tensor] = {}
    for m, s in self._sensor_slices.items():
      val = sensordata[:, s].float()
      # FRAMEZAXIS measures world +Z (upvector); negate for gravity (-Z).
      out[f"{self._name}/{m}"] = -val if m == "projected_gravity" else val
    return out
