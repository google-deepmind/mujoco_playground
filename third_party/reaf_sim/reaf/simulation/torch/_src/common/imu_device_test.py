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

"""Tests for ImuDevice."""

from absl.testing import absltest
from absl.testing import parameterized
import mujoco
from reaf.simulation.torch._src.common import imu_device
from reaf.simulation.torch._src.core import simulator as simulator_module
from reaf.simulation.torch._src.core import types
import torch


def _make_imu_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="torso", pos=(0.0, 0.0, 1.0))
  body.add_freejoint(name="root")
  body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.1, 0.1, 0.1), mass=1.0)
  body.add_site(name="imu_site")
  return spec


class ImuDeviceTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("cpp", types.Impl.CPP, 1),
      ("warp", types.Impl.WARP, 3),
  )
  def test_site_sensors(self, impl: types.Impl, nworld: int) -> None:
    spec = _make_imu_spec()
    dev = imu_device.ImuDevice(
        name="imu",
        site="imu_site",
        measurements=("ang_vel", "projected_gravity", "lin_vel", "lin_acc"),
    )
    spec = dev.configure_spec(spec)
    sim = simulator_module.Simulator(
        mj_spec=spec, nworld=nworld, xpu_device="cpu", impl=impl
    )
    dev.initialize(sim)

    # Pitch +90 deg about +Y: world -Z -> site +X, world +X -> site +Z.
    sim.data.qpos[:, 3:7] = torch.tensor(
        [0.70710678, 0.0, 0.70710678, 0.0], dtype=sim.data.qpos.dtype
    )
    sim.data.qvel[:, 0:3] = torch.tensor(
        [1.0, 0.0, 0.0], dtype=sim.data.qvel.dtype
    )
    sim.data.qvel[:, 3:6] = torch.tensor(
        [0.1, -0.2, 0.3], dtype=sim.data.qvel.dtype
    )
    # Counteract gravity on 1 kg body -> 0 world accel -> proper accel = +9.81 Z
    # in world, which is -9.81 X in the pitched site frame.
    sim.data.xfrc_applied[:, 1, 2] = 9.81
    sim.forward()

    m = dev.get_measurements(sim)
    self.assertEqual(m["imu/ang_vel"].shape, (nworld, 3))
    torch.testing.assert_close(
        m["imu/ang_vel"][-1],
        torch.tensor([0.1, -0.2, 0.3]),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(
        m["imu/projected_gravity"][-1],
        torch.tensor([1.0, 0.0, 0.0]),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(
        m["imu/lin_vel"][-1],
        torch.tensor([0.0, 0.0, 1.0]),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(
        m["imu/lin_acc"][-1],
        torch.tensor([-9.81, 0.0, 0.0]),
        atol=1e-4,
        rtol=0,
    )

  def test_validation_errors(self) -> None:
    with self.assertRaisesRegex(ValueError, "at least one measurement"):
      imu_device.ImuDevice(name="empty", site="imu_site", measurements=())
    with self.assertRaisesRegex(ValueError, "Unknown ImuDevice"):
      imu_device.ImuDevice(
          name="bad",
          site="imu_site",
          measurements=("bogus",),  # pyrefly: ignore[bad-argument-type]
      )


if __name__ == "__main__":
  absltest.main()
