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

"""Unit tests for StateTimer."""

from absl.testing import absltest
from reaf.simulation.torch._src.common import state_timer
import torch


class StateTimerTest(absltest.TestCase):

  def test_durations_edges_and_partial_reset(self) -> None:
    timer = state_timer.StateTimer(
        name="feet",
        input_key="contact/force_history",
        num_channels=2,
        threshold=1.0,
        reduce_norm=True,
        reduce_history=True,
        control_timestep=0.02,
        nworld=3,
        xpu_device="cpu",
    )
    self.assertEqual(timer.required_features_keys(), {"contact/force_history"})
    self.assertEqual(timer.produced_features_spec()["feet/active"].shape, (2,))

    # (nworld=3, N=2, H=4, D=3): world 0 ch0 active, ch1 inactive; world 1
    # both inactive; world 2 ch0 inactive, ch1 active.
    f0 = torch.zeros((3, 2, 4, 3))
    f0[0, 0, 3, 2] = 2.0  # brief substep contact above threshold=1.0
    f0[2, 1, 1, 0] = 2.5
    timer.on_begin_stepping({"contact/force_history": f0})
    out0 = timer.produce_features({"contact/force_history": f0})
    torch.testing.assert_close(
        out0["feet/active"],
        torch.tensor([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]),
    )
    torch.testing.assert_close(out0["feet/entered"], torch.zeros((3, 2)))

    # Step 1: same state -> timers advance by dt=0.02.
    timer.on_step({"contact/force_history": f0})
    out1 = timer.produce_features({"contact/force_history": f0})
    torch.testing.assert_close(
        out1["feet/current_active_time"],
        torch.tensor([[0.02, 0.0], [0.0, 0.0], [0.0, 0.02]]),
    )
    torch.testing.assert_close(
        out1["feet/current_inactive_time"],
        torch.tensor([[0.0, 0.02], [0.02, 0.02], [0.02, 0.0]]),
    )

    # Step 2: world 0 swaps (ch0 exits, ch1 enters); latches current_* + dt.
    f2 = torch.zeros((3, 2, 4, 3))
    f2[0, 1, 0, 2] = 3.0
    f2[2, 1, 1, 0] = 2.5
    timer.on_step({"contact/force_history": f2})
    out2 = timer.produce_features({"contact/force_history": f2})
    torch.testing.assert_close(
        out2["feet/entered"],
        torch.tensor([[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]),
    )
    torch.testing.assert_close(
        out2["feet/exited"],
        torch.tensor([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]),
    )
    torch.testing.assert_close(
        out2["feet/last_active_time"],
        torch.tensor([[0.04, 0.0], [0.0, 0.0], [0.0, 0.0]]),
    )
    torch.testing.assert_close(
        out2["feet/last_inactive_time"],
        torch.tensor([[0.0, 0.04], [0.0, 0.0], [0.0, 0.0]]),
    )

    # Step 3: staying in the same state clears the 1-step entered/exited pulses.
    timer.on_step({"contact/force_history": f2})
    out3 = timer.produce_features({"contact/force_history": f2})
    torch.testing.assert_close(out3["feet/entered"], torch.zeros((3, 2)))
    torch.testing.assert_close(out3["feet/exited"], torch.zeros((3, 2)))
    torch.testing.assert_close(
        out3["feet/last_inactive_time"],
        torch.tensor([[0.0, 0.04], [0.0, 0.0], [0.0, 0.0]]),
    )

    # Partial reset clears only world 0; worlds 1 and 2 keep accumulated time.
    mask = torch.tensor([True, False, False])
    timer.reset(mask)
    timer.on_begin_stepping({"contact/force_history": f0}, env_mask=mask)
    out4 = timer.produce_features({"contact/force_history": f0})
    torch.testing.assert_close(
        out4["feet/active"],
        torch.tensor([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]),
    )
    torch.testing.assert_close(
        out4["feet/current_inactive_time"],
        torch.tensor([[0.0, 0.0], [0.06, 0.06], [0.06, 0.0]]),
    )

  def test_history_squeeze_shapes(self) -> None:
    timer = state_timer.StateTimer(
        name="found",
        input_key="contact/found_history",
        num_channels=2,
        threshold=0.5,
        reduce_history=True,
        control_timestep=0.02,
        nworld=3,
        xpu_device="cpu",
    )
    # (nworld=3, N=2, H=4, 1): trailing singleton feature dim is squeezed.
    x_4d = torch.zeros((3, 2, 4, 1))
    x_4d[1, 0, 2, 0] = 1.0
    timer.on_begin_stepping({"contact/found_history": x_4d})
    torch.testing.assert_close(
        timer.produce_features({"contact/found_history": x_4d})["found/active"],
        torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]]),
    )

    # (nworld=3, N=2, H=1): history dim is NOT prematurely squeezed.
    x_3d_h1 = torch.zeros((3, 2, 1))
    x_3d_h1[2, 1, 0] = 1.0
    timer.on_begin_stepping({"contact/found_history": x_3d_h1})
    torch.testing.assert_close(
        timer.produce_features({"contact/found_history": x_3d_h1})[
            "found/active"
        ],
        torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 1.0]]),
    )

  def test_scalar_signal(self) -> None:
    timer = state_timer.StateTimer(
        name="goal",
        input_key="goal/inside",
        num_channels=1,
        threshold=0.5,
        control_timestep=0.1,
        nworld=1,
        xpu_device="cpu",
    )
    timer.on_begin_stepping({"goal/inside": torch.tensor([[0.0]])})
    timer.on_step({"goal/inside": torch.tensor([[1.0]])})
    out_first = timer.produce_features({"goal/inside": torch.tensor([[1.0]])})
    # current_inactive_time was 0.0, so entered stays 0.0 (mjlab semantics).
    self.assertEqual(float(out_first["goal/entered"][0, 0]), 0.0)
    timer.on_step({"goal/inside": torch.tensor([[1.0]])})
    out = timer.produce_features({"goal/inside": torch.tensor([[1.0]])})
    self.assertAlmostEqual(float(out["goal/current_active_time"][0, 0]), 0.2)
    self.assertEqual(float(out["goal/entered"][0, 0]), 0.0)


if __name__ == "__main__":
  absltest.main()
