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

"""Tests for command and action processors."""

import logging
from unittest import mock

from absl.testing import absltest
from reaf.simulation.torch._src.common import math
from reaf.simulation.torch._src.common import noise
from reaf.simulation.torch._src.common import processors
import torch

_M = mock.MagicMock()
_SIM_DT = 0.005  # 5ms physics timestep


class StochasticSubstepCommandsTest(absltest.TestCase):

  def test_noise_only(self):
    proc = processors.StochasticSubstepCommands(
        keys="ctrl",
        noise=noise.Noise(dist=noise.Uniform(low=0.5, high=1.0), op="add"),
        nworld=64,
        xpu_device="cpu",
    )
    cmd = {"ctrl": torch.zeros(64, 3)}
    proc.process_substep_commands(_M, cmd)
    self.assertTrue(torch.all(cmd["ctrl"] > 0).item())

  def test_delay_only(self):
    proc = processors.StochasticSubstepCommands(
        keys="ctrl",
        delay=(0.005, 0.005),
        nworld=1,
        xpu_device="cpu",
        simulation_timestep=_SIM_DT,
    )
    cmd1 = {"ctrl": torch.ones(1, 2)}
    proc.process_substep_commands(_M, cmd1)
    cmd2 = {"ctrl": torch.ones(1, 2) * 5}
    proc.process_substep_commands(_M, cmd2)
    torch.testing.assert_close(cmd2["ctrl"], torch.ones(1, 2))

  def test_reset(self):
    proc = processors.StochasticSubstepCommands(
        keys="ctrl",
        delay=(0.005, 0.005),
        nworld=2,
        xpu_device="cpu",
        simulation_timestep=_SIM_DT,
    )
    cmd1 = {"ctrl": torch.ones(2, 2)}
    proc.process_substep_commands(_M, cmd1)
    proc.reset()
    cmd2 = {"ctrl": torch.ones(2, 2) * 9}
    proc.process_substep_commands(_M, cmd2)
    torch.testing.assert_close(cmd2["ctrl"], torch.ones(2, 2) * 9)

  def test_passthrough(self):
    """Empty modifier config = pure passthrough."""
    proc = processors.StochasticSubstepCommands(
        keys=("arm", "grip"),
        nworld=2,
        xpu_device="cpu",
    )
    arm = torch.randn(2, 6)
    grip = torch.randn(2, 1)
    cmd = {"arm": arm, "grip": grip}
    proc.process_substep_commands(_M, cmd)
    torch.testing.assert_close(cmd["arm"], arm)
    torch.testing.assert_close(cmd["grip"], grip)

  def test_zero_delay_warning(self):
    """Delay smaller than simulation_timestep should log a warning."""
    with self.assertLogs(level=logging.WARNING) as cm:
      processors.StochasticSubstepCommands(
          keys="ctrl",
          delay=(0.001, 0.001),
          nworld=1,
          xpu_device="cpu",
          simulation_timestep=_SIM_DT,
      )
    self.assertTrue(any("no-op" in msg for msg in cm.output))

  def test_bias_and_reset(self):
    torch.manual_seed(0)
    nworld = 4
    procs = [
        processors.StochasticSubstepCommands(
            keys="ctrl",
            bias=noise.uniform(0.1, 0.9, op="add"),
            nworld=nworld,
            xpu_device="cpu",
        ),
        processors.StochasticSubstepCommands(
            keys="quat",
            bias=noise.Noise(dist=noise.SO3Uniform(low=-0.2, high=0.2)),
            nworld=nworld,
            xpu_device="cpu",
        ),
        processors.StochasticSubstepCommands(
            keys="rot6d",
            bias=noise.Noise(dist=noise.SO3Gaussian(mean=0.0, std=0.1)),
            nworld=nworld,
            xpu_device="cpu",
        ),
    ]
    q_in = noise.sample_so3_uniform(
        (nworld, 4), torch.device("cpu"), low=-1.0, high=1.0
    )
    r6_in = math.rot_matrix_to_6d(math.quat_to_matrix(q_in))
    make_cmd = lambda: {
        "ctrl": torch.zeros(nworld, 3),
        "quat": q_in.clone(),
        "rot6d": r6_in.clone(),
    }

    cmd0, cmd1 = make_cmd(), make_cmd()
    for p in procs:
      p.process_substep_commands(_M, cmd0)
      p.process_substep_commands(_M, cmd1)
    for k in ("ctrl", "quat", "rot6d"):
      torch.testing.assert_close(cmd0[k], cmd1[k])
    self.assertTrue((cmd0["ctrl"] >= 0.1).all() and (cmd0["ctrl"] <= 0.9).all())
    torch.testing.assert_close(
        torch.linalg.norm(cmd0["quat"], dim=-1), torch.ones(nworld)
    )

    mask = torch.tensor([True, False, True, False])
    for p in procs:
      p.reset(mask)
    cmd2 = make_cmd()
    for p in procs:
      p.process_substep_commands(_M, cmd2)
    for k in ("ctrl", "quat", "rot6d"):
      torch.testing.assert_close(cmd2[k][1], cmd0[k][1])
      self.assertFalse(torch.allclose(cmd2[k][0], cmd0[k][0]))

    for _ in range(50):
      for p in procs:
        p.reset()
    cmd50 = make_cmd()
    for p in procs:
      p.process_substep_commands(_M, cmd50)
    self.assertTrue(
        (cmd50["ctrl"] >= 0.1).all() and (cmd50["ctrl"] <= 0.9).all()
    )


class StochasticSubstepMeasurementsTest(absltest.TestCase):

  def _substep_and_process(
      self,
      proc: processors.StochasticSubstepMeasurements,
      meas: dict[str, torch.Tensor],
  ) -> None:
    proc.on_substep(_M, meas)
    proc.process_measurements(_M, meas)

  def test_noise_only(self):
    proc = processors.StochasticSubstepMeasurements(
        keys="pos",
        noise=noise.Noise(dist=noise.Uniform(low=0.5, high=1.0), op="add"),
        nworld=64,
        xpu_device="cpu",
    )
    meas = {"pos": torch.zeros(64, 3)}
    self._substep_and_process(proc, meas)
    self.assertTrue(torch.all(meas["pos"] > 0).item())

  def test_delay_only(self):
    proc = processors.StochasticSubstepMeasurements(
        keys="pos",
        delay=(0.005, 0.005),
        nworld=1,
        xpu_device="cpu",
        simulation_timestep=_SIM_DT,
    )
    meas1 = {"pos": torch.ones(1, 2)}
    self._substep_and_process(proc, meas1)
    meas2 = {"pos": torch.ones(1, 2) * 5}
    self._substep_and_process(proc, meas2)
    torch.testing.assert_close(meas2["pos"], torch.ones(1, 2))

  def test_reset(self):
    proc = processors.StochasticSubstepMeasurements(
        keys="pos",
        delay=(0.005, 0.005),
        nworld=2,
        xpu_device="cpu",
        simulation_timestep=_SIM_DT,
    )
    meas1 = {"pos": torch.ones(2, 2)}
    self._substep_and_process(proc, meas1)
    proc.reset()
    meas2 = {"pos": torch.ones(2, 2) * 9}
    proc.on_begin_stepping(_M, meas2)
    proc.process_measurements(_M, meas2)
    torch.testing.assert_close(meas2["pos"], torch.ones(2, 2) * 9)

  def test_partial_reset_holds_reset_reading_until_delay_passed(self):
    proc = processors.StochasticSubstepMeasurements(
        keys="pos",
        delay=(0.005, 0.005),  # 1 substep lag.
        nworld=2,
        xpu_device="cpu",
        simulation_timestep=_SIM_DT,
    )

    def substep(value: float) -> torch.Tensor:
      meas = {"pos": torch.full((2, 1), value)}
      self._substep_and_process(proc, meas)
      return meas["pos"]

    substep(1.0)
    torch.testing.assert_close(substep(2.0), torch.full((2, 1), 1.0))

    env_mask = torch.tensor([True, False])
    proc.reset(env_mask)
    proc.on_begin_stepping(_M, {"pos": torch.full((2, 1), 9.0)}, env_mask)
    for _ in range(3):  # Reads do not advance the delay buffer.
      meas = {"pos": torch.full((2, 1), 9.0)}
      proc.process_measurements(_M, meas)
      # World 0 reads its reset reading; world 1 still reads frame 1.
      torch.testing.assert_close(meas["pos"], torch.tensor([[9.0], [1.0]]))

    # World 0 holds its reset reading until the delay has passed; world 1
    # reads frame 2 (no duplicated frame from the reset).
    torch.testing.assert_close(substep(3.0), torch.tensor([[9.0], [2.0]]))
    torch.testing.assert_close(substep(4.0), torch.tensor([[3.0], [3.0]]))

  def test_bias_noise_and_delay_with_partial_reset(self):
    torch.manual_seed(0)
    proc = processors.StochasticSubstepMeasurements(
        keys="pos",
        bias=noise.uniform(10.0, 20.0, op="add"),
        noise=noise.uniform(0.1, 0.9, op="add"),
        delay=(0.005, 0.005),  # 1 substep lag.
        nworld=2,
        xpu_device="cpu",
        simulation_timestep=_SIM_DT,
    )

    def substep(value: float) -> torch.Tensor:
      meas = {"pos": torch.full((2, 3), value)}
      self._substep_and_process(proc, meas)
      return meas["pos"]

    # Substep 1 buffers `0 + b0 + n1` and fills the initial history with it.
    first = substep(0.0)
    self.assertTrue(((first >= 10.1) & (first <= 20.9)).all())

    # Substep 2 buffers `100 + b0 + n2` and outputs substep 1's frame.
    torch.testing.assert_close(substep(100.0), first)

    # Partial reset on world 0 resamples its bias (`b0'`) and fills its delay
    # buffer with `50 + b0' + n_reset`; world 1 keeps its bias and buffered
    # frames.
    env_mask = torch.tensor([True, False])
    proc.reset(env_mask)
    proc.on_begin_stepping(_M, {"pos": torch.full((2, 3), 50.0)}, env_mask)
    after_reset = {"pos": torch.zeros(2, 3)}
    proc.process_measurements(_M, after_reset)
    self.assertTrue(
        (
            (after_reset["pos"][0] >= 60.1) & (after_reset["pos"][0] <= 70.9)
        ).all()
    )
    torch.testing.assert_close(after_reset["pos"][1], first[1])

    # Next substep: world 0 holds its reset reading (1-substep lag); world 1
    # advances to substep 2's `100 + b0 + n2`, with the same bias `b0`.
    after_step = substep(0.0)
    torch.testing.assert_close(after_step[0], after_reset["pos"][0])
    # `(100 + n2) - n1` is in `(99.2, 100.8)`.
    diff_world_1 = after_step[1] - first[1]
    self.assertTrue(((diff_world_1 > 99.2) & (diff_world_1 < 100.8)).all())

    # Substep after that: world 0 advances to `0 + b0' + n` (bias resampled vs
    # `b0`, difference from `50 + b0' + n_reset` is `-50 + n - n_reset`).
    next_step = substep(0.0)
    diff_world_0 = next_step[0] - after_reset["pos"][0]
    self.assertTrue(((diff_world_0 > -50.8) & (diff_world_0 < -49.2)).all())

  def test_noise_is_only_sampled_in_hooks(self):
    proc = processors.StochasticSubstepMeasurements(
        keys="pos",
        noise=noise.Noise(dist=noise.Uniform(low=0.5, high=1.0), op="add"),
        nworld=2,
        xpu_device="cpu",
    )
    zeros = {"pos": torch.zeros(2, 3)}

    proc.on_substep(_M, zeros)
    rng_state = torch.get_rng_state()
    first = dict(zeros)
    proc.process_measurements(_M, first)
    for _ in range(3):  # Reads return the same reading and do not use the RNG.
      meas = dict(zeros)
      proc.process_measurements(_M, meas)
      torch.testing.assert_close(meas["pos"], first["pos"])
    torch.testing.assert_close(torch.get_rng_state(), rng_state)

    # Only the reading of `env_mask` worlds is resampled after a reset.
    env_mask = torch.tensor([True, False])
    proc.reset(env_mask)
    proc.on_begin_stepping(_M, zeros, env_mask)
    meas = dict(zeros)
    proc.process_measurements(_M, meas)
    self.assertFalse(torch.allclose(meas["pos"][0], first["pos"][0]))
    torch.testing.assert_close(meas["pos"][1], first["pos"][1])

    # The noise sample is applied to the current reading (e.g. after a state
    # change without stepping).
    ones = {"pos": torch.ones(2, 3)}
    proc.process_measurements(_M, ones)
    torch.testing.assert_close(ones["pos"], meas["pos"] + 1.0)

  def test_process_measurements_before_hooks_passes_through(self):
    delayed = processors.StochasticSubstepMeasurements(
        keys="pos",
        delay=(0.005, 0.005),
        nworld=2,
        xpu_device="cpu",
        simulation_timestep=_SIM_DT,
    )
    noisy = processors.StochasticSubstepMeasurements(
        keys="pos",
        noise=noise.uniform(0.5, 1.0),
        bias=noise.uniform(0.1, 0.9),
        nworld=2,
        xpu_device="cpu",
    )
    for proc in (delayed, noisy):
      meas = {"pos": torch.full((2, 1), 3.0)}
      proc.process_measurements(_M, meas)
      torch.testing.assert_close(meas["pos"], torch.full((2, 1), 3.0))

  def test_cuda_zero_sync_and_graph_replay(self):
    if not torch.cuda.is_available():
      self.skipTest("CUDA is not available")
    proc = processors.StochasticSubstepMeasurements(
        keys="pos",
        bias=noise.uniform(-0.5, 0.5, op="add"),
        noise=noise.uniform(1.0, 2.0, op="add"),
        nworld=2,
        xpu_device="cuda:0",
    )
    zeros = {"pos": torch.zeros((2, 3), device="cuda:0")}
    mask = torch.tensor([True, False], device="cuda:0")
    mask_tf = torch.tensor([True, False], device="cuda:0")
    mask_ft = torch.tensor([False, True], device="cuda:0")
    out = torch.zeros((2, 3), device="cuda:0")

    def run_step():
      proc.on_substep(_M, zeros)
      proc.reset(mask)
      proc.on_begin_stepping(_M, zeros, mask)
      meas = {"pos": zeros["pos"].clone()}
      proc.process_measurements(_M, meas)
      out.copy_(meas["pos"])

    run_step()
    bias_ptr = proc._bias_buffers["pos"].data_ptr()
    noise_ptr = proc._noise_samples["pos"].data_ptr()

    stream = torch.cuda.Stream(device="cuda:0")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
      run_step()
    stream.synchronize()
    self.assertEqual(proc._bias_buffers["pos"].data_ptr(), bias_ptr)
    self.assertEqual(proc._noise_samples["pos"].data_ptr(), noise_ptr)

    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
      torch.cuda.manual_seed(0)
      proc.reset()
      mask.copy_(mask_tf)
      graph.replay()
      graph_step1 = out.clone()
      mask.copy_(mask_ft)
      graph.replay()
      graph_step2 = out.clone()

      torch.cuda.manual_seed(0)
      proc.reset()
      mask.copy_(mask_tf)
      run_step()
      eager_step1 = out.clone()
      mask.copy_(mask_ft)
      run_step()
      eager_step2 = out.clone()
    finally:
      torch.cuda.set_sync_debug_mode("default")

    torch.testing.assert_close(graph_step1, eager_step1)
    torch.testing.assert_close(graph_step2, eager_step2)

  def test_passthrough(self):
    """Empty modifier config = pure passthrough."""
    proc = processors.StochasticSubstepMeasurements(
        keys=("pos", "vel"),
        nworld=2,
        xpu_device="cpu",
    )
    pos = torch.randn(2, 6)
    vel = torch.randn(2, 6)
    meas = {"pos": pos, "vel": vel}
    self._substep_and_process(proc, meas)
    torch.testing.assert_close(meas["pos"], pos)
    torch.testing.assert_close(meas["vel"], vel)

  def test_zero_delay_warning(self):
    """Delay smaller than simulation_timestep should log a warning."""
    with self.assertLogs(level=logging.WARNING) as cm:
      processors.StochasticSubstepMeasurements(
          keys="pos",
          delay=(0.001, 0.001),
          nworld=1,
          xpu_device="cpu",
          simulation_timestep=_SIM_DT,
      )
    self.assertTrue(any("no-op" in msg for msg in cm.output))

  def test_bias_and_reset(self):
    torch.manual_seed(0)
    nworld = 4
    procs = [
        processors.StochasticSubstepMeasurements(
            keys="pos",
            bias=noise.uniform(0.1, 0.9, op="add"),
            nworld=nworld,
            xpu_device="cpu",
        ),
        processors.StochasticSubstepMeasurements(
            keys="quat",
            bias=noise.Noise(dist=noise.SO3Uniform(low=-0.2, high=0.2)),
            nworld=nworld,
            xpu_device="cpu",
        ),
        processors.StochasticSubstepMeasurements(
            keys="rot6d",
            bias=noise.Noise(dist=noise.SO3Gaussian(mean=0.0, std=0.1)),
            nworld=nworld,
            xpu_device="cpu",
        ),
    ]
    q_in = noise.sample_so3_uniform(
        (nworld, 4), torch.device("cpu"), low=-1.0, high=1.0
    )
    r6_in = math.rot_matrix_to_6d(math.quat_to_matrix(q_in))
    make_meas = lambda: {
        "pos": torch.zeros(nworld, 3),
        "quat": q_in.clone(),
        "rot6d": r6_in.clone(),
    }

    meas0, meas1 = make_meas(), make_meas()
    for p in procs:
      self._substep_and_process(p, meas0)
      self._substep_and_process(p, meas1)
    for k in ("pos", "quat", "rot6d"):
      torch.testing.assert_close(meas0[k], meas1[k])
    self.assertTrue((meas0["pos"] >= 0.1).all() and (meas0["pos"] <= 0.9).all())
    torch.testing.assert_close(
        torch.linalg.norm(meas0["quat"], dim=-1), torch.ones(nworld)
    )

    mask = torch.tensor([True, False, True, False])
    meas2 = make_meas()
    for p in procs:
      p.reset(mask)
      p.on_begin_stepping(_M, meas2, mask)
      p.process_measurements(_M, meas2)
    for k in ("pos", "quat", "rot6d"):
      torch.testing.assert_close(meas2[k][1], meas0[k][1])
      self.assertFalse(torch.allclose(meas2[k][0], meas0[k][0]))

    for _ in range(50):
      for p in procs:
        p.reset()
    meas50 = make_meas()
    for p in procs:
      p.on_begin_stepping(_M, meas50)
      p.process_measurements(_M, meas50)
    self.assertTrue(
        (meas50["pos"] >= 0.1).all() and (meas50["pos"] <= 0.9).all()
    )


class CommandNoiseTest(absltest.TestCase):

  def test_unperturbed_mask_and_validation(self) -> None:
    nworld = 8
    cmd_noise = processors.CommandNoise(
        key="actions",
        noise=noise.uniform(0.5, 1.0, op="add"),
        noise_free_fraction=0.25,
        nworld=nworld,
        xpu_device="cpu",
    )
    act = torch.full((nworld, 3), 0.25)
    act_before = act.clone()
    out = cmd_noise.process_commands({"actions": act})["actions"]

    torch.testing.assert_close(act, act_before)
    # Worlds [:2] stay unperturbed; worlds [2:] add U(0.5, 1.0) -> [0.75, 1.25].
    torch.testing.assert_close(out[:2], act[:2])
    self.assertTrue(((out[2:] >= 0.75) & (out[2:] <= 1.25)).all().item())

    all_noisy = processors.CommandNoise(
        key="actions",
        noise=noise.uniform(0.5, 1.0, op="add"),
        noise_free_fraction=0.0,
        nworld=nworld,
        xpu_device="cpu",
    )
    act_all = torch.full((nworld, 3), 0.25)
    act_all_before = act_all.clone()
    out_all = all_noisy.process_commands({"actions": act_all})["actions"]

    torch.testing.assert_close(act_all, act_all_before)
    self.assertTrue(((out_all >= 0.75) & (out_all <= 1.25)).all().item())

    with self.assertRaisesRegex(ValueError, "noise_free_fraction"):
      processors.CommandNoise(
          key="actions",
          noise=noise.uniform(0.0, 1.0),
          noise_free_fraction=1.5,
          xpu_device="cpu",
      )
    with self.assertRaisesRegex(ValueError, "noise_free_fraction"):
      processors.CommandNoise(
          key="actions",
          noise=noise.uniform(0.0, 1.0),
          noise_free_fraction=-0.1,
          xpu_device="cpu",
      )
    with self.assertRaisesRegex(ValueError, "Pass matching `nworld`"):
      cmd_noise.process_commands({"actions": torch.zeros((4, 3))})

  def test_cuda_zero_sync_and_graph_replay(self) -> None:
    if not torch.cuda.is_available():
      self.skipTest("CUDA is not available")

    cmd_noise = processors.CommandNoise(
        key="actions",
        noise=noise.uniform(0.1, 0.2, op="add"),
        noise_free_fraction=0.5,
        nworld=4,
        xpu_device="cuda:0",
    )
    act = torch.ones((4, 2), device="cuda:0")
    out_buf = torch.zeros((4, 2), device="cuda:0")

    def run_step() -> None:
      out_buf.copy_(cmd_noise.process_commands({"actions": act})["actions"])

    run_step()
    stream = torch.cuda.Stream(device="cuda:0")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
      run_step()
    stream.synchronize()

    torch.cuda.synchronize()
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
      torch.cuda.manual_seed(11)
      graph.replay()
      g_out1 = out_buf.clone()
      graph.replay()
      g_out2 = out_buf.clone()
      torch.cuda.manual_seed(11)
      run_step()
      e_out1 = out_buf.clone()
      run_step()
      e_out2 = out_buf.clone()
    finally:
      torch.cuda.set_sync_debug_mode(prev)

    torch.testing.assert_close(g_out1, e_out1)
    torch.testing.assert_close(g_out2, e_out2)
    torch.testing.assert_close(g_out1[:2], act[:2])
    torch.testing.assert_close(g_out2[:2], act[:2])
    self.assertFalse(torch.equal(g_out2[2:], g_out1[2:]))


class TransformActionsTest(absltest.TestCase):

  def _make(
      self,
      input_key="actions",
      output_key="robot/ctrl",
      scale=(1.0, 1.0, 1.0, 1.0),
      offset=None,
      clip=None,
      name="TransformActions",
  ):
    return processors.TransformActions(
        name=name,
        input_key=input_key,
        output_key=output_key,
        scale=scale,
        offset=offset,
        clip=clip,
        xpu_device="cpu",
    )

  def test_scale_scalar(self):
    mod = self._make(scale=0.5)
    result = mod.process_commands({"actions": torch.ones(2, 1)})
    torch.testing.assert_close(result["robot/ctrl"], torch.full((2, 1), 0.5))

  def test_scale_tuple(self):
    mod = self._make(scale=(1.0, 2.0, 3.0, 4.0))
    result = mod.process_commands({"actions": torch.ones(2, 4)})
    expected = torch.tensor([[1.0, 2.0, 3.0, 4.0]] * 2)
    torch.testing.assert_close(result["robot/ctrl"], expected)

  def test_offset_scalar(self):
    mod = self._make(offset=1.0)
    result = mod.process_commands({"actions": torch.zeros(2, 4)})
    torch.testing.assert_close(result["robot/ctrl"], torch.ones(2, 4))

  def test_offset_tuple(self):
    mod = self._make(offset=(1.0, 2.0, 3.0, 4.0))
    result = mod.process_commands({"actions": torch.zeros(2, 4)})
    expected = torch.tensor([[1.0, 2.0, 3.0, 4.0]] * 2)
    torch.testing.assert_close(result["robot/ctrl"], expected)

  def test_no_offset(self):
    mod = self._make()
    action = torch.ones(2, 4) * 3.0
    result = mod.process_commands({"actions": action})
    torch.testing.assert_close(result["robot/ctrl"], action)

  def test_clip(self):
    mod = self._make(clip=(-0.5, 0.5))
    action = torch.tensor([[1.0, -1.0, 0.3, -0.3]] * 2)
    result = mod.process_commands({"actions": action})
    expected = torch.tensor([[0.5, -0.5, 0.3, -0.3]] * 2)
    torch.testing.assert_close(result["robot/ctrl"], expected)

  def test_clip_vectorized(self):
    """Per-dimension clip bounds."""
    mod = self._make(clip=([-1.0, -2.0, -3.0, -4.0], [1.0, 2.0, 3.0, 4.0]))
    action = torch.tensor([[5.0, -5.0, 2.0, -2.0]] * 2)
    result = mod.process_commands({"actions": action})
    expected = torch.tensor([[1.0, -2.0, 2.0, -2.0]] * 2)
    torch.testing.assert_close(result["robot/ctrl"], expected)

  def test_clip_min_only(self):
    """One-sided: lower bound only, no upper."""
    mod = self._make(clip=(0.0, None))
    action = torch.tensor([[1.0, -1.0, 0.3, -0.3]] * 2)
    result = mod.process_commands({"actions": action})
    expected = torch.tensor([[1.0, 0.0, 0.3, 0.0]] * 2)
    torch.testing.assert_close(result["robot/ctrl"], expected)

  def test_clip_max_only(self):
    """One-sided: upper bound only, no lower."""
    mod = self._make(clip=(None, 0.5))
    action = torch.tensor([[1.0, -1.0, 0.3, -0.3]] * 2)
    result = mod.process_commands({"actions": action})
    expected = torch.tensor([[0.5, -1.0, 0.3, -0.3]] * 2)
    torch.testing.assert_close(result["robot/ctrl"], expected)

  def test_no_clip(self):
    mod = self._make()
    action = torch.tensor([[100.0, -100.0, 0.0, 0.0]] * 2)
    result = mod.process_commands({"actions": action})
    torch.testing.assert_close(result["robot/ctrl"], action)

  def test_scale_then_clip(self):
    """Scale=2.0, clip=(-1, 1): value 0.8 -> scaled 1.6 -> clipped 1.0."""
    mod = self._make(scale=2.0, clip=(-1.0, 1.0))
    action = torch.tensor([[0.8, -0.8, 0.3, -0.3]] * 2)
    result = mod.process_commands({"actions": action})
    expected = torch.tensor([[1.0, -1.0, 0.6, -0.6]] * 2)
    torch.testing.assert_close(result["robot/ctrl"], expected)

  def test_scale_offset_clip(self):
    """Scale=0.1, offset=1.0, clip=(0, 1.2): value 5.0 -> 0.5 -> 1.5 -> 1.2."""
    mod = self._make(scale=0.1, offset=1.0, clip=(0.0, 1.2))
    result = mod.process_commands({"actions": torch.full((2, 1), 5.0)})
    expected = torch.full((2, 1), 1.2)
    torch.testing.assert_close(result["robot/ctrl"], expected)

  def test_name(self):
    mod = self._make(name="my_modifier")
    self.assertEqual(mod.name, "my_modifier")


class DeltaActionsTest(absltest.TestCase):

  def _make(self, name="DeltaActions", nworld=2, **action_cfg):
    return processors.DeltaActions(
        name=name,
        output_key="robot/ctrl",
        nworld=nworld,
        xpu_device="cpu",
        **action_cfg,
    )

  def test_integration_and_reset(self):
    proc = self._make(
        scale=[0.1, 0.2],
        offset=[1.0, 2.0],
        clip=((0.0, 0.0), (2.0, 3.0)),
    )
    # Step 1: delta action [1.0, 2.0] -> scaled [0.1, 0.4] -> pos [1.1, 2.4]
    action1 = torch.tensor([[1.0, 2.0], [1.0, 2.0]])
    res1 = proc.process_commands({"actions": action1})
    torch.testing.assert_close(
        res1["robot/ctrl"], torch.tensor([[1.1, 2.4], [1.1, 2.4]])
    )

    # Step 2: delta action [10.0, 10.0] -> clipped to max [2.0, 3.0]
    action2 = torch.tensor([[10.0, 10.0], [10.0, 10.0]])
    res2 = proc.process_commands({"actions": action2})
    torch.testing.assert_close(
        res2["robot/ctrl"], torch.tensor([[2.0, 3.0], [2.0, 3.0]])
    )

    # Reset env 0 only (using boolean mask or index tensor)
    proc.reset(env_mask=torch.tensor([True, False]))
    self.assertEqual(proc.name, "DeltaActions")
    # Env 0 back to initial [1.0, 2.0], Env 1 stays at [2.0, 3.0]
    action3 = torch.zeros(2, 2)
    res3 = proc.process_commands({"actions": action3})
    torch.testing.assert_close(
        res3["robot/ctrl"], torch.tensor([[1.0, 2.0], [2.0, 3.0]])
    )

    # Full reset
    proc.reset()
    res4 = proc.process_commands({"actions": action3})
    torch.testing.assert_close(
        res4["robot/ctrl"], torch.tensor([[1.0, 2.0], [1.0, 2.0]])
    )

  def test_action_clipping(self):
    proc = self._make(
        scale=1.0,
        offset=[0.0],
        action_clip=(-0.5, 0.5),
    )
    # Incoming delta 2.0 clamped to 0.5 -> pos 0.5
    res = proc.process_commands({"actions": torch.tensor([[2.0], [-2.0]])})
    torch.testing.assert_close(res["robot/ctrl"], torch.tensor([[0.5], [-0.5]]))

  def test_action_smoothing(self):
    proc = self._make(
        scale=1.0,
        offset=[0.0],
        smoothing=0.5,
    )
    # Step 1: delta 1.0, prev 0.0 -> (0.5)*1.0 + 0 = 0.5 -> pos 0.5
    res1 = proc.process_commands({"actions": torch.tensor([[1.0], [1.0]])})
    torch.testing.assert_close(res1["robot/ctrl"], torch.tensor([[0.5], [0.5]]))

    # Step 2: delta 1.0, prev 0.5 -> (0.5)*1.0 + (0.5)*0.5 = 0.75 -> pos 1.25
    res2 = proc.process_commands({"actions": torch.tensor([[1.0], [1.0]])})
    torch.testing.assert_close(
        res2["robot/ctrl"], torch.tensor([[1.25], [1.25]])
    )

  def test_scalar_params_and_autograd(self):
    proc = self._make(scale=0.5, offset=1.0, smoothing=0.5)
    a1 = torch.tensor([[2.0, 4.0, 6.0], [2.0, 4.0, 6.0]], requires_grad=True)
    out1 = proc.process_commands({"actions": a1})["robot/ctrl"]
    a2 = torch.tensor([[2.0, 4.0, 6.0], [2.0, 4.0, 6.0]], requires_grad=True)
    out2 = proc.process_commands({"actions": a2})["robot/ctrl"]
    (out1.sum() + out2.sum()).backward()
    # out1 = 1 + 0.25*a1; out2 = out1 + 0.25*a2 + 0.125*a1.
    torch.testing.assert_close(a1.grad, torch.full_like(a1, 0.625))
    torch.testing.assert_close(a2.grad, torch.full_like(a2, 0.25))
    torch.testing.assert_close(out1[0], torch.tensor([1.5, 2.0, 2.5]))
    torch.testing.assert_close(out2[0], torch.tensor([2.25, 3.5, 4.75]))

  def test_set_position_and_partial_reset_autograd(self) -> None:
    proc = self._make(scale=0.5, offset=[1.0, 2.0], smoothing=0.5)
    proc.set_position(
        torch.tensor([[3.0, 4.0], [5.0, 6.0]]),
        torch.tensor([[0.4, -0.2], [0.2, 0.6]]),
        env_mask=torch.tensor([True, False]),
    )
    torch.testing.assert_close(
        proc._current_pos, torch.tensor([[3.0, 4.0], [1.0, 2.0]])
    )

    a0 = torch.tensor([[2.0, -2.0], [4.0, 2.0]], requires_grad=True)
    proc.process_commands({"actions": a0})
    proc.reset(torch.tensor([True, False]))
    a1 = torch.tensor([[1.0, 1.0], [2.0, -2.0]], requires_grad=True)
    proc.process_commands({"actions": a1})["robot/ctrl"].sum().backward()

    torch.testing.assert_close(
        a0.grad, torch.tensor([[0.0, 0.0], [0.375, 0.375]])
    )
    torch.testing.assert_close(a1.grad, torch.full_like(a1, 0.25))

    with torch.no_grad():
      proc.reset(torch.tensor([True, True]))
    self.assertFalse(proc._current_pos.requires_grad)

  def test_3d_actions_with_1d_params(self):
    step_actions = torch.tensor([[[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]])
    step_expected = torch.tensor([[[1.1, 2.4, 3.9], [2.0, 6.0, 12.0]]])
    for nworld in (1, 2):
      proc = self._make(
          nworld=nworld,
          scale=[0.1, 0.2, 0.3],
          offset=[1.0, 2.0, 3.0],
      )
      actions = step_actions.expand(nworld, 2, 3)
      out = proc.process_commands({"actions": actions})["robot/ctrl"]
      torch.testing.assert_close(out, step_expected.expand(nworld, 2, 3))

  def test_cuda_zero_sync_and_graph_replay(self):
    if not torch.cuda.is_available():
      self.skipTest("CUDA is not available")
    proc = processors.DeltaActions(
        output_key="robot/ctrl",
        scale=0.5,
        offset=1.0,
        smoothing=0.5,
        nworld=2,
        xpu_device="cuda:0",
    )
    action = torch.ones((2, 2), device="cuda:0")
    mask = torch.zeros(2, dtype=torch.bool, device="cuda:0")
    mask_tf = torch.tensor([True, False], device="cuda:0")
    out = torch.zeros((2, 2), device="cuda:0")

    def run_step():
      proc.reset(mask)
      out.copy_(proc.process_commands({"actions": action})["robot/ctrl"])

    run_step()
    pos_ptr = proc._current_pos.data_ptr()
    delta_ptr = proc._prev_delta.data_ptr()

    stream = torch.cuda.Stream(device="cuda:0")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
      run_step()
    stream.synchronize()
    self.assertEqual(proc._current_pos.data_ptr(), pos_ptr)
    self.assertEqual(proc._prev_delta.data_ptr(), delta_ptr)

    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
      proc.reset()
      mask.zero_()
      graph.replay()
      graph_step1 = out.clone()
      mask.copy_(mask_tf)
      graph.replay()
      graph_step2 = out.clone()

      proc.reset()
      mask.zero_()
      run_step()
      eager_step1 = out.clone()
      mask.copy_(mask_tf)
      run_step()
      eager_step2 = out.clone()
    finally:
      torch.cuda.set_sync_debug_mode("default")

    torch.testing.assert_close(graph_step1, eager_step1)
    torch.testing.assert_close(graph_step2, eager_step2)

    init_pos = torch.ones((2, 2), device="cuda:0", requires_grad=True)
    init_delta = torch.zeros((2, 2), device="cuda:0", requires_grad=True)
    act_g = torch.full((2, 2), 2.0, device="cuda:0", requires_grad=True)

    torch.cuda.synchronize()
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
      proc.set_position(init_pos, init_delta, env_mask=mask_tf)
      proc.process_commands({"actions": act_g})["robot/ctrl"].sum().backward()
    finally:
      torch.cuda.set_sync_debug_mode(prev)

    self.assertEqual(proc._current_pos.data_ptr(), pos_ptr)
    self.assertEqual(proc._prev_delta.data_ptr(), delta_ptr)


class EncoderBiasTest(absltest.TestCase):

  def test_coupled_measurement_command_reset_and_autograd(self):
    torch.manual_seed(7)
    proc = processors.EncoderBias(
        name="encoder_bias",
        measurement_key="robot/joint_pos",
        command_key="robot/ctrl",
        bias=noise.uniform(-0.05, 0.05),
        xpu_device="cpu",
    )
    q = torch.full((4, 3), 0.25)
    with self.assertRaisesRegex(RuntimeError, "on_begin_stepping"):
      proc.process_measurements(_M, {"robot/joint_pos": q})
    with self.assertRaisesRegex(RuntimeError, "on_begin_stepping"):
      proc.process_substep_commands(_M, {"robot/ctrl": q})

    proc.on_begin_stepping(_M, {"robot/joint_pos": q})
    meas = {"robot/joint_pos": q}
    proc.process_measurements(_M, meas)
    bias_buf = meas["privileged/encoder_bias"]
    bias0 = bias_buf.clone()
    ptr_bias = bias_buf.data_ptr()
    torch.testing.assert_close(meas["robot/joint_pos"], q + bias0)

    cmd = {"robot/ctrl": q}
    proc.process_substep_commands(_M, cmd)
    torch.testing.assert_close(cmd["robot/ctrl"], q - bias0)

    with self.assertRaisesRegex(ValueError, "shape"):
      proc.process_substep_commands(_M, {"robot/ctrl": torch.zeros(4, 2)})

    # Partial reset updates only masked worlds in place.
    mask = torch.tensor([True, False, True, False])
    proc.reset(mask)
    self.assertEqual(bias_buf.data_ptr(), ptr_bias)
    torch.testing.assert_close(bias_buf[~mask], bias0[~mask])
    self.assertFalse(torch.allclose(bias_buf[mask], bias0[mask]))

    # Autograd propagates gradients cleanly.
    ctrl_grad = q.clone().requires_grad_(True)
    cmd_grad = {"robot/ctrl": ctrl_grad}
    proc.process_substep_commands(_M, cmd_grad)
    torch.testing.assert_close(cmd_grad["robot/ctrl"].detach(), q - bias_buf)
    cmd_grad["robot/ctrl"].sum().backward()
    assert ctrl_grad.grad is not None
    torch.testing.assert_close(ctrl_grad.grad, torch.ones_like(q))

  def test_rejects_non_additive_bias(self):
    with self.assertRaisesRegex(ValueError, "additive"):
      processors.EncoderBias(
          measurement_key="robot/joint_pos",
          command_key="robot/ctrl",
          bias=noise.uniform(0.9, 1.1, op="scale"),
          xpu_device="cpu",
      )


if __name__ == "__main__":
  absltest.main()
