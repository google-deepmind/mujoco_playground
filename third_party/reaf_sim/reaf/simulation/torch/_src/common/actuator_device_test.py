# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for ActuatorDevice runtime behavior."""

from absl.testing import absltest
from absl.testing import parameterized
import mujoco
import numpy as np
from reaf.simulation.torch._src.common import actuator_device
from reaf.simulation.torch._src.core import simulator as simulator_module
from reaf.simulation.torch._src.core import types
import torch

MINIMAL_XML = """
<mujoco>
  <worldbody>
    <body name="robot">
      <joint name="robot/j1" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
      <geom type="capsule" size="0.05" fromto="0 0 0 0 0 0.3"/>
    </body>
  </worldbody>
  <actuator>
    <position name="robot/j1" joint="robot/j1" kp="100" kv="10" forcerange="-30 30"/>
  </actuator>
</mujoco>
"""

MIXED_XML = """
<mujoco>
  <worldbody>
    <body name="robot">
      <joint name="robot/j1" type="hinge" axis="0 0 1" range="-1 1"/>
      <geom type="capsule" size="0.05" fromto="0 0 0 0 0 0.3"/>
      <body pos="0 0 0.3">
        <joint name="robot/j2" type="hinge" axis="0 0 1"/>
        <geom type="capsule" size="0.05" fromto="0 0 0 0 0 0.3"/>
        <site name="robot/s1" pos="0 0 0.3"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <fixed name="robot/t1">
      <joint joint="robot/j1" coef="1"/>
      <joint joint="robot/j2" coef="-1"/>
    </fixed>
  </tendon>
  <actuator>
    <position name="robot/j1" joint="robot/j1" kp="100" kv="10" forcerange="-30 30"/>
    <position name="robot/t1" tendon="robot/t1" kp="100" kv="10" forcerange="-30 30"/>
    <motor name="robot/s1" site="robot/s1" gear="1 0 0 0 0 0"/>
  </actuator>
</mujoco>
"""

DIFF_NAMES_XML = """
<mujoco>
  <worldbody>
    <body name="robot">
      <joint name="robot/my_joint" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
      <geom type="capsule" size="0.05" fromto="0 0 0 0 0 0.3"/>
    </body>
  </worldbody>
  <actuator>
    <position name="robot/my_actuator" joint="robot/my_joint" kp="100"/>
  </actuator>
</mujoco>
"""


class RuntimeTest(parameterized.TestCase):
  """Tests for ActuatorDevice runtime behavior."""

  def _make_sim_with_actuator(
      self,
      xml: str,
      impl: types.Impl,
      targets: list[str],
      measurements: list[str] | None = None,
      nworld: int = 1,
  ) -> tuple[actuator_device.ActuatorDevice, simulator_module.Simulator]:
    """Builds and initializes an ActuatorDevice and Simulator from XML."""
    xpu_device = (
        "cpu"
        if impl == types.Impl.CPP or not torch.cuda.is_available()
        else "cuda:0"
    )
    spec = mujoco.MjSpec.from_string(xml)
    dev = actuator_device.ActuatorDevice(
        name="dc",
        xpu_device=xpu_device,
        targets=targets,
        measurements=measurements or ["actuator_force"],
    )
    sim = simulator_module.Simulator(
        mj_spec=spec, nworld=nworld, impl=impl, xpu_device=xpu_device
    )
    dev.initialize(sim)
    return dev, sim

  def test_measurements_match_mj_data(self):
    """Measurements from entity match raw mj_data values."""
    spec = mujoco.MjSpec.from_string(MINIMAL_XML)
    mj_model = spec.compile()
    mj_data = mujoco.MjData(mj_model)

    mj_data.qpos[0] = 0.5
    mj_data.qvel[0] = 1.0
    mj_data.ctrl[0] = 0.3
    mujoco.mj_forward(mj_model, mj_data)

    dev = actuator_device.ActuatorDevice(
        name="robot",
        xpu_device="cpu",
        targets=["robot/j1"],
        measurements=["joint_pos", "joint_vel", "actuator_force"],
    )

    sim = simulator_module.Simulator(mj_spec=spec, impl=types.Impl.CPP)
    sim.data.obj.qpos[:] = mj_data.qpos[:]
    sim.data.obj.qvel[:] = mj_data.qvel[:]
    sim.data.obj.actuator_force[:] = mj_data.actuator_force[:]
    dev.initialize(sim)
    m = dev.get_measurements(sim)

    np.testing.assert_allclose(
        m["robot/joint_pos"].numpy(), mj_data.qpos[None, :], rtol=1e-5
    )
    np.testing.assert_allclose(
        m["robot/joint_vel"].numpy(), mj_data.qvel[None, :], rtol=1e-5
    )
    np.testing.assert_allclose(
        m["robot/actuator_force"].numpy(),
        mj_data.actuator_force[None, :],
        rtol=1e-5,
    )

  def test_set_substep_commands(self):
    """set_substep_commands writes to data.ctrl correctly."""
    spec = mujoco.MjSpec.from_string(MINIMAL_XML)
    dev = actuator_device.ActuatorDevice(
        name="robot",
        xpu_device="cpu",
        targets=["robot/j1"],
    )
    sim = simulator_module.Simulator(
        mj_spec=spec, nworld=1, impl=types.Impl.CPP
    )
    dev.initialize(sim)

    commands = {"robot/ctrl": torch.tensor([[0.5]])}
    dev.set_substep_commands(sim, commands)

    np.testing.assert_allclose(sim.data.ctrl.numpy(), [[0.5]])

  def test_tendon_measurements(self):
    """Tendon measurements use correct indices."""
    spec = mujoco.MjSpec.from_string(MIXED_XML)
    mj_model = spec.compile()
    mj_data = mujoco.MjData(mj_model)
    mj_data.qpos[0] = 0.5
    mj_data.qpos[1] = 0.2
    mujoco.mj_forward(mj_model, mj_data)

    dev = actuator_device.ActuatorDevice(
        name="robot",
        xpu_device="cpu",
        targets=["robot/t1"],
        measurements=["tendon_length", "tendon_velocity"],
    )
    sim = simulator_module.Simulator(mj_spec=spec, impl=types.Impl.CPP)
    sim.data.obj.qpos[:] = mj_data.qpos[:]
    sim.forward()
    dev.initialize(sim)

    m = dev.get_measurements(sim)

    np.testing.assert_allclose(
        m["robot/tendon_length"].numpy()[0, 0], mj_data.ten_length[0], rtol=1e-5
    )
    np.testing.assert_allclose(
        m["robot/tendon_velocity"].numpy()[0, 0],
        mj_data.ten_velocity[0],
        rtol=1e-5,
    )

  def _check_actuator_span(
      self, impl: types.Impl, actuator_xml: str, ctrl_vals: list[float]
  ) -> None:
    """Verifies ctrl input and force output mapping across an actuator span."""
    num_ctrl = len(ctrl_vals)
    nworld = 1 if impl == types.Impl.CPP else 2
    xml = f"""
    <mujoco>
      <worldbody>
        <body>
          <joint name="j0" type="hinge"/>
          <geom size="0.1"/>
        </body>
        <body>
          <joint name="j1" type="hinge"/>
          <geom size="0.1"/>
        </body>
      </worldbody>
      <actuator>
        <motor name="j0" joint="j0"/>
        {actuator_xml}
      </actuator>
    </mujoco>
    """
    dev, sim = self._make_sim_with_actuator(
        xml,
        impl,
        ["j1"],
        measurements=["ctrl", "home_ctrl", "actuator_force"],
        nworld=nworld,
    )
    xpu_device = sim.data.ctrl.device

    # Verify command and measurement specs match resolved control/output spans.
    self.assertEqual(dev.substep_commands_spec()["dc/ctrl"].shape, (num_ctrl,))
    self.assertEqual(
        dev.substep_measurements_spec()["dc/ctrl"].shape, (num_ctrl,)
    )
    self.assertEqual(
        dev.substep_measurements_spec()["dc/home_ctrl"].shape, (num_ctrl,)
    )
    self.assertEqual(
        dev.substep_measurements_spec()["dc/actuator_force"].shape, (1,)
    )

    # Verify set_substep_commands writes to ctrl_adr=1..1+num_ctrl only.
    ctrl = torch.tensor(
        [ctrl_vals] * nworld, dtype=torch.float32, device=xpu_device
    )
    dev.set_substep_commands(sim, {"dc/ctrl": ctrl})
    sim.data.qvel[:, 1] = 1.0
    sim.step()
    sim.forward()

    # Verify get_measurements reads mapped ctrl and force slices.
    m = dev.get_measurements(sim)
    np.testing.assert_allclose(m["dc/ctrl"].cpu().numpy(), ctrl.cpu().numpy())
    np.testing.assert_allclose(
        sim.data.ctrl[:, 1 : 1 + num_ctrl].cpu().numpy(), ctrl.cpu().numpy()
    )
    np.testing.assert_allclose(
        m["dc/actuator_force"].cpu().numpy(),
        sim.data.actuator_force[:, [1]].cpu().numpy(),
    )
    self.assertTrue(m["dc/actuator_force"].ne(0.0).all())
    self.assertTrue((sim.data.ctrl[:, 0] == 0.0).all())

    # Verify set_ctrl updates the mapped ctrl span and reset_act resets act.
    dev.set_ctrl(None, dev.home_ctrl)
    dev.reset_act(None, dev.home_ctrl)
    self.assertTrue((sim.data.ctrl[:, 1 : 1 + num_ctrl] == 0.0).all())
    if sim.mj_model.na > 0:
      self.assertTrue((sim.data.act == 0.0).all())
    if nworld > 1 and num_ctrl > 0:
      mask = torch.tensor([True, False], device=xpu_device)
      dev.set_ctrl(mask, ctrl)
      dev.reset_act(mask, ctrl)
      np.testing.assert_allclose(
          sim.data.ctrl[0, 1 : 1 + num_ctrl].cpu().numpy(), ctrl_vals
      )
      self.assertTrue((sim.data.ctrl[1, 1 : 1 + num_ctrl] == 0.0).all())
      if (
          sim.mj_model.na > 0
          and sim.mj_model.actuator_dyntype[1] == mujoco.mjtDyn.mjDYN_PID
          and sim.mj_model.actuator_dynprm[1, 1] > 0.0
      ):
        np.testing.assert_allclose(
            sim.data.act[0, 0].cpu().numpy(), ctrl_vals[0]
        )
        self.assertTrue((sim.data.act[0, 1:] == 0.0).all())
        self.assertTrue((sim.data.act[1] == 0.0).all())

  @parameterized.product(
      impl=[types.Impl.CPP, types.Impl.WARP],
      case=[
          # Zero-input passive mode (ctrlnum=0).
          ('input="none" damping="0.1"', []),
          # Single-input voltage mode (ctrlnum=1).
          ("", [12.0]),
          # Multi-input position + velocity mode (ctrlnum=2).
          ('controller="10 0 5 0 0 0" input="pos vel"', [1.0, 0.2]),
      ],
  )
  def test_dcmotor(self, impl: types.Impl, case: tuple[str, list[float]]):
    """ActuatorDevice maps ctrl inputs and force outputs across dcmotor spans."""
    attrs, ctrl_vals = case
    self._check_actuator_span(
        impl,
        '<dcmotor name="j1" joint="j1" motorconst="0.05" resistance="2.0"'
        f" {attrs}/>",
        ctrl_vals,
    )

  @parameterized.product(
      impl=[types.Impl.CPP, types.Impl.WARP],
      case=[
          ('input="pos" kp="10"', [0.5]),
          ('kp="10" kv="2"', [0.5, 0.2]),
          (
              'input="pos vel ff" kp="10" kv="2" ki="1" imax="0.5" slewmax="5"',
              [0.5, 0.2, 1.5],
          ),
      ],
  )
  def test_pid(self, impl: types.Impl, case: tuple[str, list[float]]):
    """ActuatorDevice maps ctrl inputs and force outputs across pid spans."""
    attrs, ctrl_vals = case
    self._check_actuator_span(
        impl, f'<pid name="j1" joint="j1" {attrs}/>', ctrl_vals
    )

  def test_dcmotor_multi_output_offset(self):
    """ActuatorDevice after a 3-output <orientation> actuator maps out_adr."""
    xml = """
    <mujoco>
      <worldbody>
        <body>
          <joint name="ball" type="ball"/>
          <geom size="0.1"/>
        </body>
        <body>
          <joint name="hinge" type="hinge"/>
          <geom size="0.1"/>
        </body>
      </worldbody>
      <actuator>
        <orientation name="so3" joint="ball" kp="1"/>
        <dcmotor name="dc" joint="hinge" motorconst="0.05" resistance="2.0"/>
      </actuator>
    </mujoco>
    """
    dev, sim = self._make_sim_with_actuator(xml, types.Impl.CPP, ["dc"])

    # Actuator id is 1, but output address is 3 (<orientation> has 3 outputs).
    self.assertEqual(sim.mj_model.actuator_outadr[1], 3)
    dev.set_substep_commands(sim, {"dc/ctrl": torch.tensor([[12.0]])})
    sim.forward()
    m = dev.get_measurements(sim)
    self.assertNotEqual(float(m["dc/actuator_force"][0, 0]), 0.0)
    np.testing.assert_allclose(
        m["dc/actuator_force"].numpy(),
        sim.data.actuator_force[:, [3]].numpy(),
    )

    # Mismatched custom home_ctrl shape raises ValueError in initialize().
    bad_dev = actuator_device.ActuatorDevice(
        name="dc", xpu_device="cpu", targets=["dc"], home_ctrl=[0.0, 0.0]
    )
    with self.assertRaises(ValueError):
      bad_dev.initialize(sim)

  def test_different_actuator_joint_names(self):
    """ActuatorDevice resolves joint indices when actuator and joint names differ."""
    dev, sim = self._make_sim_with_actuator(
        DIFF_NAMES_XML,
        types.Impl.CPP,
        ["robot/my_actuator"],
        measurements=["joint_pos"],
    )
    sim.data.qpos[:, 0] = 0.7
    m = dev.get_measurements(sim)
    np.testing.assert_allclose(m["dc/joint_pos"].numpy(), [[0.7]], rtol=1e-5)

  def test_mixed_transmissions(self):
    """ActuatorDevice supports joint, tendon, and site actuators together."""
    measurements = [
        "joint_pos",
        "joint_vel",
        "joint_range",
        "tendon_length",
        "tendon_velocity",
        "actuator_force",
        "ctrl",
        "home_ctrl",
    ]
    dev, sim = self._make_sim_with_actuator(
        MIXED_XML,
        types.Impl.CPP,
        ["robot/j1", "robot/t1", "robot/s1"],
        measurements=measurements,
    )
    dev.set_substep_commands(sim, {"dc/ctrl": torch.tensor([[0.4, 0.2, 1.5]])})
    sim.forward()

    specs_dict = dev.substep_measurements_spec()
    m = dev.get_measurements(sim)
    self.assertEqual(specs_dict["dc/joint_pos"].shape, (1,))
    self.assertEqual(specs_dict["dc/joint_vel"].shape, (1,))
    self.assertEqual(specs_dict["dc/joint_range"].shape, (1, 2))
    self.assertEqual(specs_dict["dc/tendon_length"].shape, (1,))
    self.assertEqual(specs_dict["dc/tendon_velocity"].shape, (1,))
    self.assertEqual(specs_dict["dc/actuator_force"].shape, (3,))
    self.assertEqual(specs_dict["dc/ctrl"].shape, (3,))
    for key, spec in specs_dict.items():
      self.assertEqual(tuple(m[key].shape[-len(spec.shape) :]), spec.shape)

  @parameterized.parameters(types.Impl.CPP, types.Impl.WARP)
  def test_joint_range_single_joint_and_zero_sync(self, impl: types.Impl):
    nworld = 1 if impl == types.Impl.CPP else 2
    dev, sim = self._make_sim_with_actuator(
        MINIMAL_XML,
        impl,
        ["robot/j1"],
        measurements=["joint_range"],
        nworld=nworld,
    )
    sim.forward()
    recaptures = []
    if impl == types.Impl.WARP:
      sim.model.register_graph_capture_callback(lambda: recaptures.append(1))
    if impl == types.Impl.WARP and torch.cuda.is_available():
      prev_mode = torch.cuda.get_sync_debug_mode()
      self.addCleanup(torch.cuda.set_sync_debug_mode, prev_mode)
      torch.cuda.set_sync_debug_mode("error")
      m = dev.get_measurements(sim)
      torch.cuda.set_sync_debug_mode(prev_mode)
    else:
      m = dev.get_measurements(sim)
    self.assertEmpty(recaptures)
    self.assertEqual(m["dc/joint_range"].shape, (nworld, 1, 2))
    np.testing.assert_allclose(
        m["dc/joint_range"].cpu().numpy(),
        [[np.deg2rad([-3.14, 3.14])]] * nworld,
        rtol=1e-6,
    )

  @parameterized.parameters(types.Impl.CPP, types.Impl.WARP)
  def test_reset_act_resets_stateful_act(self, impl: types.Impl):
    """reset_act sets clamped slew/filter setpoints and zeros internal act."""
    nworld = 1 if impl == types.Impl.CPP else 2
    xml = """
    <mujoco>
      <worldbody>
        <body>
          <joint name="j0" type="hinge"/>
          <geom size="0.1"/>
        </body>
        <body>
          <joint name="j1" type="hinge"/>
          <geom size="0.1"/>
        </body>
        <body>
          <joint name="j2" type="hinge"/>
          <geom size="0.1"/>
        </body>
      </worldbody>
      <actuator>
        <pid name="pid" joint="j0" input="pos vel" kp="10" kv="2" ki="3"
             slewmax="5" posrange="-0.4 0.4"/>
        <dcmotor name="dc" joint="j1" motorconst="0.5" resistance="1.0"
                 inductance="0.01" controller="10 0 2 5" input="pos"
                 ctrlrange="-0.6 0.6"/>
        <general name="filt" joint="j2" dyntype="filterexact" dynprm="0.05"
                 ctrllimited="true" ctrlrange="-1.0 1.0"
                 actlimited="true" actrange="-0.3 0.3"/>
      </actuator>
    </mujoco>
    """
    dev, sim = self._make_sim_with_actuator(
        xml, impl, ["pid", "dc", "filt"], nworld=nworld
    )
    xpu_device = sim.data.ctrl.device

    # Pre-fill act with stale non-zero values; set_ctrl must leave act intact.
    sim.data.act[:] = 9.0
    # Control vector: [pid_pos=0.8, pid_vel=0.1, dc_pos=-0.9, filt=0.7].
    target = torch.tensor(
        [0.8, 0.1, -0.9, 0.7], dtype=torch.float32, device=xpu_device
    )
    mask = torch.tensor([True, False], device=xpu_device)
    target_masked = torch.tensor(
        [[-0.2, 0.0, 0.25, -0.5], [0.0, 0.0, 0.0, 0.0]],
        dtype=torch.float32,
        device=xpu_device,
    )
    # Expected act: [pid_slew=0.4, pid_int=0, dc_slew=-0.6, dc_curr=0, filt=0.3]
    expected = np.array([0.4, 0.0, -0.6, 0.0, 0.3], dtype=np.float32)

    dev.set_ctrl(None, target)
    np.testing.assert_allclose(sim.data.act.cpu().numpy(), 9.0)

    prev_mode = None
    if xpu_device.type == "cuda":
      prev_mode = torch.cuda.get_sync_debug_mode()
      self.addCleanup(torch.cuda.set_sync_debug_mode, prev_mode)
      torch.cuda.set_sync_debug_mode("error")

    dev.reset_act(None, target)

    if nworld > 1:
      sim.data.act[0] = 5.0
      dev.reset_act(mask, target_masked)

    if prev_mode is not None:
      torch.cuda.set_sync_debug_mode(prev_mode)

    if nworld == 1:
      np.testing.assert_allclose(
          sim.data.act[0].cpu().numpy(), expected, atol=1e-6
      )
    else:
      expected_masked = np.array([-0.2, 0.0, 0.25, 0.0, -0.3], dtype=np.float32)
      np.testing.assert_allclose(
          sim.data.act[0].cpu().numpy(), expected_masked, atol=1e-6
      )
      np.testing.assert_allclose(
          sim.data.act[1].cpu().numpy(), expected, atol=1e-6
      )

  @parameterized.parameters(types.Impl.CPP, types.Impl.WARP)
  def test_muscle_activations_and_actuator_kinematics(self, impl: types.Impl):
    """ActuatorDevice exposes act, actuator_length, actuator_velocity, and set_act."""
    nworld = 1 if impl == types.Impl.CPP else 2
    xml = """
    <mujoco>
      <worldbody>
        <body>
          <joint name="j0" type="hinge"/>
          <geom size="0.1"/>
        </body>
        <body>
          <joint name="j1" type="hinge" range="-1 1"/>
          <geom size="0.1"/>
        </body>
        <body>
          <joint name="j2" type="hinge" range="-1 1"/>
          <geom size="0.1"/>
        </body>
      </worldbody>
      <actuator>
        <muscle name="unused_muscle" joint="j0" lengthrange="0 1"/>
        <motor name="m1" joint="j1"/>
        <muscle name="mus2" joint="j2"/>
      </actuator>
    </mujoco>
    """
    dev, sim = self._make_sim_with_actuator(
        xml,
        impl,
        ["m1", "mus2"],
        measurements=[
            "act",
            "actuator_length",
            "actuator_velocity",
            "actuator_force",
        ],
        nworld=nworld,
    )
    xpu_device = sim.data.act.device

    specs_dict = dev.substep_measurements_spec()
    self.assertEqual(specs_dict["dc/act"].shape, (1,))
    self.assertEqual(specs_dict["dc/actuator_length"].shape, (2,))
    self.assertEqual(specs_dict["dc/actuator_velocity"].shape, (2,))
    self.assertEqual(specs_dict["dc/actuator_force"].shape, (2,))

    sim.data.qpos[:, 1] = 0.25
    sim.data.qpos[:, 2] = -0.35
    sim.data.qvel[:, 1] = 0.4
    sim.data.qvel[:, 2] = -0.6
    dev.set_act(None, torch.full((nworld, 1), 0.75, device=xpu_device))
    sim.forward()

    m = dev.get_measurements(sim)
    np.testing.assert_allclose(m["dc/act"].cpu().numpy(), [[0.75]] * nworld)
    self.assertTrue((sim.data.act[:, 0] == 0.0).all())
    np.testing.assert_allclose(
        m["dc/actuator_length"].cpu().numpy(),
        sim.data.actuator_length[:, [1, 2]].cpu().numpy(),
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        m["dc/actuator_velocity"].cpu().numpy(),
        sim.data.actuator_velocity[:, [1, 2]].cpu().numpy(),
        rtol=1e-5,
    )

    if nworld > 1:
      mask = torch.tensor([True, False], device=xpu_device)
      dev.set_act(mask, torch.tensor([[0.2], [0.9]], device=xpu_device))
      np.testing.assert_allclose(
          dev.get_measurements(sim)["dc/act"].cpu().numpy(),
          [[0.2], [0.75]],
          rtol=1e-5,
      )

  def test_joint_acc_measurement(self) -> None:
    xml = """
    <mujoco>
      <worldbody>
        <body>
          <joint name="j0" type="hinge" axis="0 1 0"/>
          <geom size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <motor name="m0" joint="j0"/>
      </actuator>
    </mujoco>
    """
    dev, sim = self._make_sim_with_actuator(
        xml, types.Impl.CPP, ["m0"], measurements=["joint_acc"], nworld=1
    )
    self.assertEqual(
        dev.substep_measurements_spec()["dc/joint_acc"].shape, (1,)
    )
    sim.data.ctrl[0, 0] = 2.0
    sim.forward()
    m = dev.get_measurements(sim)
    torch.testing.assert_close(m["dc/joint_acc"], sim.data.qacc[:, :1])

  @parameterized.parameters(types.Impl.CPP, types.Impl.WARP)
  def test_ball_joint_qpos_and_qvel_spans(self, impl: types.Impl):
    """Joint actuators on ball joints expose all 4 qpos and 3 qvel elements."""
    nworld = 1 if impl == types.Impl.CPP else 2
    xml = """
    <mujoco>
      <worldbody>
        <body>
          <joint name="shoulder" type="ball"/>
          <geom size="0.1"/>
          <body pos="0 0 -0.2">
            <joint name="elbow" type="hinge" axis="0 1 0"/>
            <geom size="0.1"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <motor name="shoulder_act" joint="shoulder" gear="1 0 0"/>
        <motor name="elbow_act" joint="elbow"/>
      </actuator>
    </mujoco>
    """
    dev, sim = self._make_sim_with_actuator(
        xml,
        impl,
        ["shoulder_act", "elbow_act"],
        measurements=["joint_pos", "joint_vel"],
        nworld=nworld,
    )
    specs_dict = dev.substep_measurements_spec()
    self.assertEqual(specs_dict["dc/joint_pos"].shape, (5,))
    self.assertEqual(specs_dict["dc/joint_vel"].shape, (4,))

    qpos = torch.tensor(
        [[0.0, 1.0, 0.0, 0.0, 0.4]] * nworld,
        dtype=torch.float32,
        device=sim.data.qpos.device,
    )
    qvel = torch.tensor(
        [[0.1, 0.2, 0.3, -0.5]] * nworld,
        dtype=torch.float32,
        device=sim.data.qvel.device,
    )
    sim.data.qpos[:] = qpos
    sim.data.qvel[:] = qvel
    m = dev.get_measurements(sim)
    np.testing.assert_allclose(
        m["dc/joint_pos"].cpu().numpy(), qpos.cpu().numpy(), rtol=1e-5
    )
    np.testing.assert_allclose(
        m["dc/joint_vel"].cpu().numpy(), qvel.cpu().numpy(), rtol=1e-5
    )


if __name__ == "__main__":
  absltest.main()
