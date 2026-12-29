# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for ContactSensorDevice."""

from absl.testing import absltest
from absl.testing import parameterized
import mujoco
from reaf.simulation.torch._src.common import contact_sensor_device
from reaf.simulation.torch._src.common.contact_sensor_device import ContactField
from reaf.simulation.torch._src.core import simulator as simulator_module
from reaf.simulation.torch._src.core import types
import torch

_DEVICE = "cpu"


def _make_contact_scene_spec(
    left_pos=(-0.2, 0, 0.5),
    right_pos=(0.2, 0, 0.5),
) -> mujoco.MjSpec:
  """Create a spec with multiple bodies that can contact."""
  spec = mujoco.MjSpec()

  # Floor
  spec.worldbody.add_geom(
      name="floor",
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      size=(1, 1, 0.1),
      pos=(0, 0, 0),
  )

  # Left box
  left_body = spec.worldbody.add_body(name="left_box", pos=left_pos)
  left_body.add_freejoint(name="left_joint")
  left_body.add_geom(
      name="left_geom",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(0.1, 0.1, 0.1),
      mass=1.0,
  )

  # Right box
  right_body = spec.worldbody.add_body(name="right_box", pos=right_pos)
  right_body.add_freejoint(name="right_joint")
  right_body.add_geom(
      name="right_geom",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(0.1, 0.1, 0.1),
      mass=1.0,
  )

  return spec


class ContactSensorDeviceTest(parameterized.TestCase):

  def test_configure_spec_single_body(self):
    spec = _make_contact_scene_spec()

    dev = contact_sensor_device.ContactSensorDevice(
        name="contact", fields=("found",)
    )
    dev.configure_spec(
        spec,
        objtype="body",
        objname="left_box",
        reftype="geom",
        refname="floor",
    )

    mj_model = spec.compile()
    self.assertEqual(mj_model.nsensor, 1)

  def test_configure_spec_pattern_matching(self):
    spec = _make_contact_scene_spec()

    dev = contact_sensor_device.ContactSensorDevice(
        name="foot", fields=("found", "force")
    )
    dev.configure_spec(
        spec,
        objtype="body",
        objname=("left_box", "right_box"),
        reftype="geom",
        refname="floor",
    )

    mj_model = spec.compile()
    self.assertEqual(mj_model.nsensor, 2)

  def test_configure_spec_regex_pattern(self):
    spec = _make_contact_scene_spec()

    dev = contact_sensor_device.ContactSensorDevice(
        name="box", fields=("found",)
    )
    dev.configure_spec(
        spec,
        objtype="body",
        objname=".*_box",  # Regex matching both boxes
    )

    mj_model = spec.compile()
    self.assertEqual(mj_model.nsensor, 2)

  @parameterized.parameters(
      dict(
          left_pos=(-0.2, 0, 0.5),
          right_pos=(0.2, 0, 0.5),
          fields=("found", "force"),
          expected_dims=4,
          expected_left_found=False,
          expected_right_found=False,
      ),
      dict(
          left_pos=(-0.2, 0, 0.1),
          right_pos=(0.2, 0, 5.0),
          fields=("found",),
          expected_dims=1,
          expected_left_found=True,
          expected_right_found=False,
      ),
  )
  def test_contact_measurements(
      self,
      left_pos: tuple[float, float, float],
      right_pos: tuple[float, float, float],
      fields: tuple[ContactField, ...],
      expected_dims: int,
      expected_left_found: bool,
      expected_right_found: bool,
  ):
    spec = _make_contact_scene_spec(left_pos=left_pos, right_pos=right_pos)

    dev = contact_sensor_device.ContactSensorDevice(
        name="contact",
        fields=fields,
    )
    dev.configure_spec(
        spec,
        objtype="body",
        objname=("left_box", "right_box"),
        reftype="geom",
        refname="floor",
    )

    nworld = 2

    sim = simulator_module.Simulator(
        mj_spec=spec,
        nworld=nworld,
        impl=types.Impl.WARP,
    )

    # Already instantiated above.
    dev.initialize(sim)

    # Check measurements spec.
    meas_spec = dev.substep_measurements_spec()
    self.assertIn("contact/data", meas_spec)
    self.assertEqual(meas_spec["contact/data"].shape, (2, expected_dims))

    # Check measurement values.
    measurements = dev.get_measurements(sim)
    contact_data = measurements["contact/data"]
    self.assertEqual(contact_data.shape, (nworld, 2, expected_dims))

    left_found = torch.all(contact_data[:, 0, 0] > 0.0).item()
    right_found = torch.all(contact_data[:, 1, 0] > 0.0).item()
    self.assertEqual(left_found, expected_left_found)
    self.assertEqual(right_found, expected_right_found)

  def test_negative_history_length_raises(self):
    with self.assertRaisesRegex(ValueError, "history_length must be >= 0"):
      contact_sensor_device.ContactSensorDevice(
          name="contact", fields=("found",), history_length=-1
      )

  def _make_sim_and_device(
      self, fields: tuple[ContactField, ...], history_length: int
  ) -> tuple[
      simulator_module.Simulator, contact_sensor_device.ContactSensorDevice
  ]:
    spec = _make_contact_scene_spec(left_pos=(-0.2, 0, 0.1))
    dev = contact_sensor_device.ContactSensorDevice(
        name="contact", fields=fields, history_length=history_length
    )
    dev.configure_spec(
        spec,
        objtype="body",
        objname=("left_box", "right_box"),
        reftype="geom",
        refname="floor",
    )
    sim = simulator_module.Simulator(
        mj_spec=spec,
        nworld=2,
        impl=types.Impl.WARP,
    )
    dev.initialize(sim)
    return sim, dev

  def test_per_field_measurements(self):
    # Out of MuJoCo bit order on purpose: data is stacked as (found, force).
    sim, dev = self._make_sim_and_device(("force", "found"), history_length=0)

    meas_spec = dev.substep_measurements_spec()
    self.assertEqual(meas_spec["contact/data"].shape, (2, 4))
    self.assertEqual(meas_spec["contact/found"].shape, (2, 1))
    self.assertEqual(meas_spec["contact/force"].shape, (2, 3))
    self.assertNotIn("contact/found_history", meas_spec)

    # Without history, the hooks have nothing to record.
    dev.on_begin_stepping(sim)
    dev.on_substep(sim)
    m = dev.get_measurements(sim)
    self.assertEqual(set(m), set(meas_spec))
    torch.testing.assert_close(m["contact/found"], m["contact/data"][..., :1])
    torch.testing.assert_close(m["contact/force"], m["contact/data"][..., 1:])
    # Left box rests on the floor, right box does not.
    self.assertTrue(torch.all(m["contact/found"][:, 0] > 0).item())
    self.assertTrue(torch.all(m["contact/found"][:, 1] == 0).item())

  def test_per_field_history(self):
    sim, dev = self._make_sim_and_device(("found", "force"), history_length=3)

    meas_spec = dev.substep_measurements_spec()
    self.assertEqual(meas_spec["contact/found_history"].shape, (2, 3, 1))
    self.assertEqual(meas_spec["contact/force_history"].shape, (2, 3, 3))

    dev.on_substep(sim)
    m = dev.get_measurements(sim)
    first = {k: m[f"contact/{k}"].clone() for k in ("found", "force")}
    for k in ("found", "force"):
      history = m[f"contact/{k}_history"]
      self.assertEqual(
          history.shape, (2, *meas_spec[f"contact/{k}_history"].shape)
      )
      torch.testing.assert_close(history[:, :, 0], first[k])
      torch.testing.assert_close(
          history[:, :, 1:], torch.zeros_like(history[:, :, 1:])
      )

    sim.step()
    dev.on_substep(sim)
    m = dev.get_measurements(sim)
    for k in ("found", "force"):
      history = m[f"contact/{k}_history"]
      torch.testing.assert_close(history[:, :, 0], m[f"contact/{k}"])
      torch.testing.assert_close(history[:, :, 1], first[k])

    env_mask = torch.tensor([True, False], device=sim.xpu_device)
    dev.reset(sim, env_mask=env_mask)
    dev.on_begin_stepping(sim, env_mask)
    m = dev.get_measurements(sim)
    force_history = m["contact/force_history"]
    # Reset world: every slot holds the reset reading; other world: kept.
    for slot in range(3):
      torch.testing.assert_close(
          force_history[0, :, slot], m["contact/force"][0]
      )
    torch.testing.assert_close(force_history[1, :, 1], first["force"][1])

  def test_on_begin_stepping_without_mask_fills_all_worlds(self):
    sim, dev = self._make_sim_and_device(("found", "force"), history_length=3)
    for _ in range(2):
      sim.step()
      dev.on_substep(sim)

    dev.reset(sim)
    dev.on_begin_stepping(sim)
    m = dev.get_measurements(sim)
    for k in ("found", "force"):
      history = m[f"contact/{k}_history"]
      for slot in range(3):
        torch.testing.assert_close(history[:, :, slot], m[f"contact/{k}"])

  def test_get_measurements_does_not_advance_history(self):
    sim, dev = self._make_sim_and_device(("found", "force"), history_length=3)
    for _ in range(3):
      sim.step()
      dev.on_substep(sim)
    before = dev.get_measurements(sim)["contact/force_history"].clone()

    # Reading any number of times does not roll the history.
    for _ in range(3):
      after = dev.get_measurements(sim)["contact/force_history"]
      torch.testing.assert_close(after, before)

    # Only on_substep() advances it.
    sim.step()
    dev.on_substep(sim)
    m = dev.get_measurements(sim)
    torch.testing.assert_close(
        m["contact/force_history"][:, :, 1:], before[:, :, :-1]
    )

  def test_multi_target_regex_refname_reduction(self) -> None:
    xml = """
    <mujoco>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1"/>
        <geom name="pad_a" type="box" pos="-0.3 0 0.05" size="0.15 0.3 0.05"/>
        <geom name="pad_b" type="box" pos="0.3 0 0.05" size="0.15 0.3 0.05"/>
        <body name="left_box" pos="-0.3 -0.15 0.19">
          <freejoint/>
          <geom name="left_geom" type="box" size="0.1 0.1 0.1" mass="1"/>
        </body>
        <body name="right_box" pos="0.3 -0.15 0.19">
          <freejoint/>
          <geom name="right_geom" type="box" size="0.1 0.1 0.1" mass="1"/>
        </body>
        <body name="bridge_box" pos="0 0.15 0.19">
          <freejoint/>
          <geom name="bridge_geom" type="box" size="0.25 0.05 0.1" mass="1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    spec = mujoco.MjSpec.from_string(xml)
    boxes = ("left_box", "right_box", "bridge_box")
    pad_sensor = contact_sensor_device.ContactSensorDevice(
        name="pads",
        fields=("found", "force"),
    )
    pad_sensor.configure_spec(
        spec,
        objtype="body",
        objname=boxes,
        reftype="geom",
        refname="pad_.*",
        reduce="netforce",
    )
    pad_a_sensor = contact_sensor_device.ContactSensorDevice(
        name="pad_a",
        fields=("found", "force"),
    )
    pad_a_sensor.configure_spec(
        spec,
        objtype="body",
        objname=boxes,
        reftype="geom",
        refname="pad_a",
        reduce="netforce",
    )
    pad_b_sensor = contact_sensor_device.ContactSensorDevice(
        name="pad_b",
        fields=("found", "force"),
    )
    pad_b_sensor.configure_spec(
        spec,
        objtype="body",
        objname=boxes,
        reftype="geom",
        refname="pad_b",
        reduce="netforce",
    )
    floor_sensor = contact_sensor_device.ContactSensorDevice(
        name="floor_only",
        fields=("found",),
    )
    floor_sensor.configure_spec(
        spec,
        objtype="body",
        objname=boxes,
        reftype="geom",
        refname=("floor",),
    )

    sim = simulator_module.Simulator(
        mj_spec=spec, nworld=1, xpu_device="cpu", impl=types.Impl.CPP
    )
    for dev in (pad_sensor, pad_a_sensor, pad_b_sensor, floor_sensor):
      dev.initialize(sim)
    sim.forward()

    self.assertEqual(
        pad_sensor.substep_measurements_spec()["pads/found"].shape, (3, 1)
    )
    m_pads = pad_sensor.get_measurements(sim)
    m_pad_a = pad_a_sensor.get_measurements(sim)
    m_pad_b = pad_b_sensor.get_measurements(sim)
    m_floor = floor_sensor.get_measurements(sim)

    # bridge_box touches both pads; multi-ref matches sum of per-pad sensors.
    self.assertGreater(float(m_pad_a["pad_a/found"][0, 2, 0]), 0.0)
    self.assertGreater(float(m_pad_b["pad_b/found"][0, 2, 0]), 0.0)
    torch.testing.assert_close(
        m_pads["pads/found"],
        m_pad_a["pad_a/found"] + m_pad_b["pad_b/found"],
    )
    torch.testing.assert_close(
        m_pads["pads/force"],
        m_pad_a["pad_a/force"] + m_pad_b["pad_b/force"],
    )
    for i in range(3):
      self.assertGreater(float(m_pads["pads/found"][0, i, 0]), 0.0)
      self.assertGreater(float(m_pads["pads/force"][0, i].norm()), 0.5)
      self.assertEqual(float(m_floor["floor_only/found"][0, i, 0]), 0.0)

  def test_reduce_multi_ref_data_masks_inactive_dist(self) -> None:
    # (nworld=1, n_sensors=3, n_refs=2, dims=[found, dist]):
    # sensor 0: ref 0 active (dist=+0.02), ref 1 inactive (dist=0.0).
    # sensor 1: both refs active (found=2, dist=+0.03 and found=1, dist=-0.01).
    # sensor 2: both refs inactive (dist=0.0).
    raw = torch.tensor([[
        [[1.0, 0.02], [0.0, 0.0]],
        [[2.0, 0.03], [1.0, -0.01]],
        [[0.0, 0.0], [0.0, 0.0]],
    ]])
    reduced = contact_sensor_device._reduce_multi_ref_data(
        raw, {"found": slice(0, 1), "dist": slice(1, 2)}
    )
    torch.testing.assert_close(
        reduced, torch.tensor([[[1.0, 0.02], [3.0, -0.01], [0.0, 0.0]]])
    )

  def test_multi_target_refname_validation_errors(self) -> None:
    with self.assertRaisesRegex(ValueError, "requires 'found'"):
      contact_sensor_device._validate_multi_ref_config(("dist",), "mindist")
    with self.assertRaisesRegex(ValueError, "requires reduce='mindist'"):
      contact_sensor_device._validate_multi_ref_config(
          ("found", "dist"), "netforce"
      )
    for field in ("pos", "normal", "tangent", "torque"):
      with self.assertRaisesRegex(ValueError, "non-additive fields"):
        contact_sensor_device._validate_multi_ref_config(
            ("found", field), "netforce"
        )
    with self.assertRaisesRegex(ValueError, "requires reduce='netforce'"):
      contact_sensor_device._validate_multi_ref_config(
          ("found", "force"), "none"
      )

    xml = """
    <mujoco>
      <worldbody>
        <body name="box"><geom type="box" size="0.1 0.1 0.1"/></body>
        <body name="parent">
          <geom type="box" size="0.1 0.1 0.1"/>
          <body name="child">
            <geom type="box" size="0.05 0.05 0.05"/>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    spec = mujoco.MjSpec.from_string(xml)
    dev = contact_sensor_device.ContactSensorDevice(
        name="overlap", fields=("found",)
    )
    with self.assertRaisesRegex(ValueError, "overlapping bodies"):
      dev.configure_spec(
          spec,
          objtype="body",
          objname="box",
          reftype="xbody",
          refname=("parent", "child"),
      )


if __name__ == "__main__":
  absltest.main()
