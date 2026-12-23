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
"""Tests for the Simulator class."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import mujoco
from reaf.simulation.torch._src.core import simulator
from reaf.simulation.torch._src.core import torch_wrapper
from reaf.simulation.torch._src.core import types
import torch

_TEST_XML = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <body name="body1" pos="0 0 1">
      <joint name="joint1" type="slide" axis="0 0 1"/>
      <geom name="geom1" type="sphere" size="0.1"/>
      <camera name="cam1" mode="track"/>
    </body>
  </worldbody>
</mujoco>
"""


class SimulatorTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("cpp", types.Impl.CPP, "cpu", 1),
      ("warp_cpu", types.Impl.WARP, "cpu", 2),
      ("warp_gpu", types.Impl.WARP, "cuda:0", 2),
  )
  def test_simulator_step_and_forward(self, impl, xpu_device, nworld):
    if not torch.cuda.is_available() and xpu_device.startswith("cuda"):
      self.skipTest("CUDA not available")
    spec = mujoco.MjSpec.from_string(_TEST_XML)
    sim = simulator.Simulator(
        mj_spec=spec,
        nworld=nworld,
        xpu_device=xpu_device,
        impl=impl,
    )

    self.assertIsNotNone(sim.model)
    self.assertIsNotNone(sim.data)
    self.assertEqual(sim.impl, impl)

    # Initial forward kinematics
    sim.forward()

    # Step physics
    initial_qpos = sim.data.qpos.clone()
    sim.step()
    # Object falling under gravity
    self.assertFalse(torch.allclose(sim.data.qpos, initial_qpos))

    # Reset
    sim.reset()
    self.assertTrue(
        torch.allclose(sim.data.qpos, torch.zeros_like(sim.data.qpos))
    )
    if impl == types.Impl.WARP:
      self.assertEqual(
          set(sim._graph_captures.keys()), {"step", "forward", "reset_data"}
      )

  @parameterized.named_parameters(
      ("cpp", types.Impl.CPP, "cpu", 1),
      ("warp_cpu", types.Impl.WARP, "cpu", 2),
      ("warp_gpu", types.Impl.WARP, "cuda:0", 2),
  )
  def test_simulator_partial_reset(self, impl, xpu_device, nworld):
    """Tests partial reset for a subset of environments."""
    if not torch.cuda.is_available() and xpu_device.startswith("cuda"):
      self.skipTest("CUDA not available")
    spec = mujoco.MjSpec.from_string(_TEST_XML)
    sim = simulator.Simulator(
        mj_spec=spec,
        nworld=nworld,
        xpu_device=xpu_device,
        impl=impl,
    )

    # Initial forward kinematics
    sim.forward()
    initial_qpos = sim.data.qpos.clone()

    # Step physics
    sim.step()
    stepped_qpos = sim.data.qpos.clone()
    self.assertFalse(torch.allclose(stepped_qpos, initial_qpos))

    # Reset a subset of environments (env 0)
    reset_env_mask = torch.zeros(nworld, dtype=torch.bool, device=xpu_device)
    reset_env_mask[0] = True
    sim.reset(env_mask=reset_env_mask)

    # Check that reset environment has its qpos reset
    self.assertTrue(
        torch.allclose(
            sim.data.qpos[reset_env_mask], initial_qpos[reset_env_mask]
        )
    )

    if nworld > 1:
      # Check that non-reset environments are not reset
      non_reset_env_mask = ~reset_env_mask
      self.assertTrue(
          torch.allclose(
              sim.data.qpos[non_reset_env_mask],
              stepped_qpos[non_reset_env_mask],
          )
      )
      self.assertFalse(
          torch.allclose(
              sim.data.qpos[non_reset_env_mask],
              initial_qpos[non_reset_env_mask],
          )
      )

      # Reset the remaining environments and verify all are reset
      sim.reset(env_mask=non_reset_env_mask)
      self.assertTrue(torch.allclose(sim.data.qpos, initial_qpos))

  def test_nvmax_non_warp_raises_error(self):
    spec = mujoco.MjSpec.from_string(_TEST_XML)
    with self.assertRaises(ValueError):
      simulator.Simulator(
          mj_spec=spec,
          nworld=1,
          xpu_device="cpu",
          impl=types.Impl.CPP,
          nvmax=10,
      )

  @parameterized.named_parameters(
      ("cpp", types.Impl.CPP, "cpu", 1),
      ("warp_cpu", types.Impl.WARP, "cpu", 2),
      ("warp_gpu", types.Impl.WARP, "cuda:0", 2),
  )
  def test_set_const_runs_tracked_level(self, impl, xpu_device, nworld):
    """set_const() runs the level tracked by model writes and flushes it."""
    if not torch.cuda.is_available() and xpu_device.startswith("cuda"):
      self.skipTest("CUDA not available")
    spec = mujoco.MjSpec.from_string(_TEST_XML)
    sim = simulator.Simulator(
        mj_spec=spec, nworld=nworld, xpu_device=xpu_device, impl=impl
    )
    body_id = sim.mj_model.body("body1").id

    # Nothing written: no-op.
    self.assertEqual(sim.set_const(), torch_wrapper.SetConstLevel.NONE)

    # body_mass requires FULL; body_subtreemass is derived from it.
    sim.model.body_mass[:, body_id] = 5.0
    self.assertEqual(sim.set_const(), torch_wrapper.SetConstLevel.FULL)
    torch.testing.assert_close(
        sim.model.body_subtreemass[:, body_id],
        torch.full_like(sim.model.body_subtreemass[:, body_id], 5.0),
    )
    self.assertEqual(
        sim.model.pending_set_const, torch_wrapper.SetConstLevel.NONE
    )
    self.assertEqual(sim.set_const(), torch_wrapper.SetConstLevel.NONE)

    sim.model.body_mass[:, body_id] = 3.0
    self.assertEqual(sim.set_const(), torch_wrapper.SetConstLevel.FULL)
    torch.testing.assert_close(
        sim.model.body_subtreemass[:, body_id],
        torch.full_like(sim.model.body_subtreemass[:, body_id], 3.0),
    )

    # Non-NONE levels dispatch to mjw.set_const with groups and restore=False.
    cases = [
        ("geom_margin", torch_wrapper.SetConstLevel.FIXED),
        ("cam_pos", torch_wrapper.SetConstLevel.KIN0),
        ("dof_armature", torch_wrapper.SetConstLevel.INERT0),
        ("body_mass", torch_wrapper.SetConstLevel.FULL),
    ]
    for field, level in cases:
      with self.subTest(level=level):
        getattr(sim.model, field)[:] = 0.25
        self.assertEqual(sim.set_const(), level)
        getattr(sim.model, field)[:] = 0.5
        if impl == types.Impl.CPP:
          with mock.patch.object(simulator.mujoco, "mj_setConst") as fn:
            self.assertEqual(sim.set_const(), level)
          fn.assert_called_once_with(sim.mj_model, sim.mj_data)
        else:
          with mock.patch.object(simulator.wp, "capture_launch") as fn:
            self.assertEqual(sim.set_const(), level)
          fn.assert_called_once_with(sim._set_const_graph_captures[level])

  @parameterized.named_parameters(
      ("cpp", types.Impl.CPP, "cpu", 1),
      ("warp_cpu", types.Impl.WARP, "cpu", 2),
      ("warp_gpu", types.Impl.WARP, "cuda:0", 2),
  )
  def test_set_const_preserves_state(self, impl, xpu_device, nworld):
    """set_const() preserves integration state across backends."""
    if not torch.cuda.is_available() and xpu_device.startswith("cuda"):
      self.skipTest("CUDA not available")
    spec = mujoco.MjSpec.from_string(_TEST_XML)
    sim = simulator.Simulator(
        mj_spec=spec, nworld=nworld, xpu_device=xpu_device, impl=impl
    )
    body_id = sim.mj_model.body("body1").id
    sig = int(mujoco.mjtState.mjSTATE_INTEGRATION)
    size = mujoco.mj_stateSize(sim.mj_model, sig)

    def get_state():
      if impl == types.Impl.CPP:
        state = torch.zeros(size, dtype=torch.float64)
        mujoco.mj_getState(sim.mj_model, sim.mj_data, state.numpy(), sig)
        return state
      with simulator.wp.ScopedDevice(xpu_device):
        state = simulator.wp.zeros((nworld, size), dtype=float)
        simulator.mjw.get_state(sim.warp_model, sim.warp_data, state, sig)
      return simulator.wp.to_torch(state)

    sim.data.qpos[:] = 1.5
    expected_state = get_state()

    sim.model.body_mass[:, body_id] = 5.0
    sim.set_const()

    torch.testing.assert_close(get_state(), expected_state)

  @parameterized.named_parameters(
      ("cpp", types.Impl.CPP, "cpu", 1),
      ("warp_cpu", types.Impl.WARP, "cpu", 2),
      ("warp_gpu", types.Impl.WARP, "cuda:0", 2),
  )
  def test_set_const_level_override(self, impl, xpu_device, nworld):
    if not torch.cuda.is_available() and xpu_device.startswith("cuda"):
      self.skipTest("CUDA not available")
    spec = mujoco.MjSpec.from_string(_TEST_XML)
    sim = simulator.Simulator(
        mj_spec=spec,
        nworld=nworld,
        xpu_device=xpu_device,
        impl=impl,
        set_const_level_override={
            "body_mass": torch_wrapper.SetConstLevel.FIXED
        },
    )
    invweight0_before = sim.model.body_invweight0.clone()
    sim.model.body_mass[:, 1] = 5.0
    self.assertEqual(sim.set_const(), torch_wrapper.SetConstLevel.FIXED)
    if impl == types.Impl.WARP:
      torch.testing.assert_close(
          sim.model.body_subtreemass[:, 1].clone(),
          torch.full((nworld,), 5.0, device=xpu_device),
      )
      torch.testing.assert_close(
          sim.model.body_invweight0.clone(), invweight0_before
      )
    sim.compile()
    sim.model.body_mass[:, 1] = 6.0
    self.assertEqual(sim.set_const(), torch_wrapper.SetConstLevel.FIXED)

  def test_outer_cuda_graph_capture_runs_inline(self):
    if not torch.cuda.is_available():
      self.skipTest("CUDA is not available")
    spec = mujoco.MjSpec.from_string(_TEST_XML)
    sim = simulator.Simulator(
        mj_spec=spec,
        nworld=2,
        xpu_device="cuda:0",
        impl=types.Impl.WARP,
        set_const_level_override={
            "body_mass": torch_wrapper.SetConstLevel.FIXED
        },
    )
    # Pre-tile body_mass outside capture.
    _ = sim.model.body_mass
    mask = torch.tensor([True, False], dtype=torch.bool, device="cuda:0")
    mass_val = torch.tensor([3.0, 4.0], dtype=torch.float32, device="cuda:0")
    stream = torch.cuda.Stream(device="cuda:0")
    wp_dev = simulator.wp.get_device("cuda:0")
    wp_stream = simulator.wp.stream_from_torch(stream)

    def body():
      sim.reset(mask)
      sim.model.body_mass[:, 1] = mass_val
      sim.set_const()
      sim.forward()
      sim.step()

    # Warm up on the capture stream so Warp kernels are compiled.
    stream.wait_stream(torch.cuda.current_stream("cuda:0"))
    with torch.cuda.stream(stream), simulator.wp.ScopedStream(wp_stream):
      body()
    torch.cuda.current_stream("cuda:0").wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with (
        torch.cuda.stream(stream),
        simulator.wp.ScopedStream(wp_stream),
        torch.cuda.graph(graph, stream=stream),
        simulator.wp.ScopedCapture(
            device=wp_dev, stream=wp_stream, external=True
        ),
    ):
      body()
    torch.cuda.current_stream("cuda:0").wait_stream(stream)

    mass_val.copy_(torch.tensor([5.0, 6.0], device="cuda:0"))
    graph.replay()
    torch.cuda.synchronize("cuda:0")
    torch.testing.assert_close(
        sim.model.body_subtreemass[:, 1].clone(),
        torch.tensor([5.0, 6.0], device="cuda:0"),
    )


if __name__ == "__main__":
  absltest.main()
