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

"""Tests for BodyStateDevice."""

from absl.testing import absltest
from absl.testing import parameterized
import mujoco
from reaf.simulation.torch._src.common import body_state_device
from reaf.simulation.torch._src.core import simulator as simulator_module
from reaf.simulation.torch._src.core import types
import torch


def _make_two_body_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  b1 = spec.worldbody.add_body(name="torso", pos=(0.0, 0.0, 1.0))
  b1.add_freejoint(name="root")
  # Non-zero geom pos so CoM != body origin (mjOBJ_XBODY vs mjOBJ_BODY).
  b1.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=(0.2, 0.0, 0.0),
      size=(0.1, 0.1, 0.1),
      mass=2.5,
  )
  b2 = b1.add_body(name="foot", pos=(0.0, 0.0, -0.5))
  b2.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(0.05, 0, 0), mass=0.5)
  return spec


class BodyStateDeviceTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("cpp", types.Impl.CPP, 1),
      ("warp", types.Impl.WARP, 5),
  )
  def test_world_and_body_frame_kinematics_and_mass(
      self, impl: types.Impl, nworld: int
  ) -> None:
    spec = _make_two_body_spec()
    dev = body_state_device.BodyStateDevice(
        name="bodies",
        bodies="torso|foot",
        measurements=(
            "pos_w",
            "quat_w",
            "lin_vel_w",
            "ang_vel_w",
            "lin_vel_b",
            "ang_vel_b",
            "projected_gravity_b",
            "mass",
        ),
    )
    spec = dev.configure_spec(spec)
    sim = simulator_module.Simulator(
        mj_spec=spec, nworld=nworld, xpu_device="cpu", impl=impl
    )
    dev.initialize(sim)

    # Pitch root +90 deg about +Y: body +X -> world -Z, body +Z -> world +X.
    quat = torch.tensor([0.70710678, 0.0, 0.70710678, 0.0])
    sim.data.qpos[:, 3:7] = quat.to(sim.data.qpos.dtype)
    sim.data.qvel[:, 0:3] = torch.tensor(
        [1.0, 0.0, 0.0], dtype=sim.data.qvel.dtype
    )
    # Body-frame omega = [0, 2, 3] -> world-frame omega = [3, 2, 0], with +Y
    # component perpendicular to foot world offset r = (-0.5, 0, 0):
    # v_foot_w = [1, 0, 0] + [3, 2, 0] x [-0.5, 0, 0] = [1, 0, 1].
    sim.data.qvel[:, 3:6] = torch.tensor(
        [0.0, 2.0, 3.0], dtype=sim.data.qvel.dtype
    )
    sim.forward()

    m = dev.get_measurements(sim)
    self.assertEqual(m["bodies/mass"].shape, (nworld, 2, 1))
    torch.testing.assert_close(
        m["bodies/pos_w"][0, 0],
        torch.tensor([0.0, 0.0, 1.0]),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(
        m["bodies/pos_w"][0, 1],
        torch.tensor([-0.5, 0.0, 1.0]),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(
        m["bodies/quat_w"][0, 0], quat, atol=1e-5, rtol=0
    )
    torch.testing.assert_close(
        m["bodies/lin_vel_w"][0, 0],
        torch.tensor([1.0, 0.0, 0.0]),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(
        m["bodies/lin_vel_b"][0, 0],
        torch.tensor([0.0, 0.0, 1.0]),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(
        m["bodies/lin_vel_w"][0, 1],
        torch.tensor([1.0, 0.0, 1.0]),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(
        m["bodies/lin_vel_b"][0, 1],
        torch.tensor([-1.0, 0.0, 1.0]),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(
        m["bodies/ang_vel_w"][0, 0],
        torch.tensor([3.0, 2.0, 0.0]),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(
        m["bodies/ang_vel_b"][0, 0],
        torch.tensor([0.0, 2.0, 3.0]),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(
        m["bodies/ang_vel_w"][0, 1],
        torch.tensor([3.0, 2.0, 0.0]),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(
        m["bodies/ang_vel_b"][0, 1],
        torch.tensor([0.0, 2.0, 3.0]),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(
        m["bodies/projected_gravity_b"][0, 0],
        torch.tensor([1.0, 0.0, 0.0]),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(
        m["bodies/mass"][-1, :, 0],
        torch.tensor([2.5, 0.5]),
        atol=1e-5,
        rtol=0,
    )

    if impl == types.Impl.WARP:
      torso_id = sim.mj_model.body("torso").id
      sim.model.body_mass[2, torso_id] = 4.0
      m_updated = dev.get_measurements(sim)
      torch.testing.assert_close(
          m_updated["bodies/mass"][2, 0, 0],
          torch.tensor(4.0),
          atol=1e-5,
          rtol=0,
      )
      torch.testing.assert_close(
          m_updated["bodies/mass"][0, 0, 0],
          torch.tensor(2.5),
          atol=1e-5,
          rtol=0,
      )

  def test_invalid_measurement_raises(self) -> None:
    with self.assertRaisesRegex(ValueError, "Unknown BodyStateDevice"):
      body_state_device.BodyStateDevice(
          bodies="torso", measurements=("bogus",)  # pyrefly: ignore[bad-argument-type]
      )


if __name__ == "__main__":
  absltest.main()
