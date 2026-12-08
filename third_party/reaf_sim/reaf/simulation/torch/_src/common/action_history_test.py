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

"""Tests for ActionHistory."""

from absl.testing import absltest
from reaf.simulation.torch._src.common import action_history
import torch


class ActionHistoryTest(absltest.TestCase):

  def setUp(self):
    self.xpu_device = "cpu"
    self.nworld = 2
    self.history_length = 3
    self.feature_shape = (4,)
    self.key = "test_ctrl"

    self.history = action_history.ActionHistory(
        name="test_history",
        key=self.key,
        history_length=self.history_length,
        feature_shape=self.feature_shape,
        nworld=self.nworld,
        xpu_device=self.xpu_device,
    )

  def test_consumed_commands_spec(self):
    spec = self.history.consumed_commands_spec()
    self.assertEqual(set(spec.keys()), {self.key})
    self.assertEqual(spec[self.key].shape, self.feature_shape)

  def test_produced_commands_keys(self):
    keys = self.history.produced_commands_keys()
    self.assertEqual(keys, {self.key})

  def test_produced_features_spec(self):
    spec = self.history.produced_features_spec()
    history_key = f"{self.key}_history"
    self.assertEqual(set(spec.keys()), {self.key, history_key})
    self.assertEqual(spec[self.key].shape, self.feature_shape)
    self.assertEqual(
        spec[history_key].shape,
        (self.history_length, *self.feature_shape),
    )

  def test_required_features_keys(self):
    keys = self.history.required_features_keys()
    self.assertEqual(keys, set())

  def test_process_commands_passthrough(self):
    action = torch.ones(
        self.nworld, *self.feature_shape, device=self.xpu_device
    )
    result = self.history.process_commands({self.key: action})
    self.assertEqual(set(result.keys()), {self.key})
    torch.testing.assert_close(result[self.key], action)

  def test_features_after_steps(self):
    """Verify current action and history buffer after processing actions."""
    # Process 3 different actions.
    # requires_grad=True verifies history updates do not mutate in-place.
    actions = [
        torch.full((self.nworld, 4), float(i), requires_grad=True)
        for i in range(1, 4)
    ]
    for a in actions:
      self.history.process_commands({self.key: a})

    features = self.history.produce_features({})
    history_key = f"{self.key}_history"

    # Current action should be the latest (3.0).
    torch.testing.assert_close(features[self.key][0], torch.full((4,), 3.0))

    # History contains PAST raw actions only (not current).
    # After processing [1, 2, 3]: current=3, history=[2, 1, 0].
    history = features[history_key]
    self.assertEqual(history.shape, (self.nworld, self.history_length, 4))
    torch.testing.assert_close(history[0, 0], torch.full((4,), 2.0))
    torch.testing.assert_close(history[0, 1], torch.full((4,), 1.0))
    torch.testing.assert_close(history[0, 2], torch.zeros(4))
    (features[self.key].sum() + history.sum()).backward()
    self.assertTrue(all(a.grad is not None for a in actions))

  def test_reset_clears_buffer(self):
    action = torch.ones(self.nworld, *self.feature_shape)
    # Process twice so history buffer has nonzero data.
    self.history.process_commands({self.key: action})
    self.history.process_commands({self.key: action * 2.0})

    # Reset env 0 only.
    self.history.reset(
        env_mask=torch.tensor([True, False], device=self.xpu_device)
    )

    features = self.history.produce_features({})
    history_key = f"{self.key}_history"

    # Env 0 current and history should be zeros.
    torch.testing.assert_close(features[self.key][0], torch.zeros(4))
    torch.testing.assert_close(
        features[history_key][0],
        torch.zeros(self.history_length, *self.feature_shape),
    )
    # Env 1 should still have data.
    self.assertGreater(features[history_key][1].sum().item(), 0)

  def test_reset_all_clears_all(self):
    action = torch.ones(self.nworld, *self.feature_shape)
    self.history.process_commands({self.key: action})

    self.history.reset(env_mask=None)

    features = self.history.produce_features({})
    history_key = f"{self.key}_history"
    torch.testing.assert_close(
        features[self.key],
        torch.zeros(self.nworld, *self.feature_shape),
    )
    torch.testing.assert_close(
        features[history_key],
        torch.zeros(self.nworld, self.history_length, *self.feature_shape),
    )

  def test_reset_action_property(self):
    self.assertEqual(
        self.history.reset_action.shape, (self.nworld, *self.feature_shape)
    )
    torch.testing.assert_close(
        self.history.reset_action,
        torch.zeros((self.nworld, *self.feature_shape), device=self.xpu_device),
    )

  def test_reset_fills_with_custom_reset_action(self):
    custom_action = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], device=self.xpu_device
    )
    self.history.reset_action.copy_(custom_action)

    action = torch.ones(
        self.nworld, *self.feature_shape, device=self.xpu_device
    )
    self.history.process_commands({self.key: action})
    self.history.process_commands({self.key: action * 2.0})

    # Reset env 0 only.
    self.history.reset(
        env_mask=torch.tensor([True, False], device=self.xpu_device)
    )

    features = self.history.produce_features({})
    history_key = f"{self.key}_history"

    # Env 0 current and history should match custom_action[0].
    torch.testing.assert_close(features[self.key][0], custom_action[0])
    torch.testing.assert_close(
        features[history_key][0],
        custom_action[0, None, ...].expand(
            self.history_length, *self.feature_shape
        ),
    )
    # Env 1 should still have data from process_commands.
    torch.testing.assert_close(features[self.key][1], action[1] * 2.0)

    # Reset all envs.
    self.history.reset(env_mask=None)
    features = self.history.produce_features({})
    torch.testing.assert_close(features[self.key], custom_action)
    torch.testing.assert_close(
        features[history_key],
        custom_action[:, None, ...].expand(
            self.nworld, self.history_length, *self.feature_shape
        ),
    )

  def test_init_with_reset_action(self):
    custom_action = torch.tensor(
        [[5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]], device=self.xpu_device
    )
    h = action_history.ActionHistory(
        key=self.key,
        feature_shape=self.feature_shape,
        nworld=self.nworld,
        xpu_device=self.xpu_device,
        history_length=self.history_length,
        reset_action=custom_action,
    )
    h.reset()
    features = h.produce_features({})
    history_key = f"{self.key}_history"
    torch.testing.assert_close(features[self.key], custom_action)
    torch.testing.assert_close(
        features[history_key],
        custom_action[:, None, ...].expand(
            self.nworld, self.history_length, *self.feature_shape
        ),
    )

  def test_init_with_wrong_shape_raises(self):
    wrong_shape_action = torch.tensor(
        [1.0, 2.0, 3.0, 4.0], device=self.xpu_device
    )
    with self.assertRaisesRegex(ValueError, "expected"):
      action_history.ActionHistory(
          key=self.key,
          feature_shape=self.feature_shape,
          nworld=self.nworld,
          xpu_device=self.xpu_device,
          reset_action=wrong_shape_action,
      )

  def test_reset_action_partial_envs(self):
    action_env1 = torch.tensor([99.0, 88.0, 77.0, 66.0], device=self.xpu_device)
    self.history.reset_action[1] = action_env1

    # Reset only env 1
    self.history.reset(
        env_mask=torch.tensor([False, True], device=self.xpu_device)
    )
    features = self.history.produce_features({})
    history_key = f"{self.key}_history"

    torch.testing.assert_close(features[self.key][1], action_env1)
    torch.testing.assert_close(
        features[history_key][1],
        action_env1[None, ...].expand(self.history_length, *self.feature_shape),
    )

  def test_no_history(self):
    """history_length=0 produces only the current action feature."""
    h = action_history.ActionHistory(
        key="a",
        feature_shape=(2,),
        nworld=1,
        xpu_device="cpu",
        history_length=0,
    )
    spec = h.produced_features_spec()
    self.assertEqual(set(spec.keys()), {"a"})

    h.process_commands({"a": torch.ones(1, 2)})
    features = h.produce_features({})
    self.assertEqual(set(features.keys()), {"a"})
    torch.testing.assert_close(features["a"], torch.ones(1, 2))

  def test_cuda_zero_sync_and_graph_replay(self):
    if not torch.cuda.is_available():
      self.skipTest("CUDA is not available")
    h = action_history.ActionHistory(
        key="a",
        feature_shape=(2,),
        nworld=2,
        xpu_device="cuda:0",
        history_length=2,
    )
    action = torch.ones((2, 2), device="cuda:0")
    mask = torch.zeros(2, dtype=torch.bool, device="cuda:0")
    mask_tf = torch.tensor([True, False], device="cuda:0")
    cur_out = torch.zeros((2, 2), device="cuda:0")
    hist_out = torch.zeros((2, 2, 2), device="cuda:0")

    def run_step():
      h.reset(mask)
      h.process_commands({"a": action})
      feats = h.produce_features({})
      cur_out.copy_(feats["a"])
      hist_out.copy_(feats["a_history"])

    run_step()
    assert h._buffer is not None
    cur_ptr = h._current_action.data_ptr()
    buf_ptr = h._buffer.data_ptr()

    stream = torch.cuda.Stream(device="cuda:0")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
      run_step()
    stream.synchronize()
    assert h._buffer is not None
    self.assertEqual(h._current_action.data_ptr(), cur_ptr)
    self.assertEqual(h._buffer.data_ptr(), buf_ptr)

    h.reset()
    mask.zero_()
    action.fill_(1.0)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
      graph.replay()
      graph_cur1, graph_hist1 = cur_out.clone(), hist_out.clone()
      mask.copy_(mask_tf)
      action.fill_(2.0)
      graph.replay()
      graph_cur2, graph_hist2 = cur_out.clone(), hist_out.clone()
    finally:
      torch.cuda.set_sync_debug_mode("default")

    h.reset()
    mask.zero_()
    action.fill_(1.0)
    run_step()
    eager_cur1, eager_hist1 = cur_out.clone(), hist_out.clone()
    mask.copy_(mask_tf)
    action.fill_(2.0)
    run_step()
    eager_cur2, eager_hist2 = cur_out.clone(), hist_out.clone()

    torch.testing.assert_close(graph_cur1, eager_cur1)
    torch.testing.assert_close(graph_hist1, eager_hist1)
    torch.testing.assert_close(graph_cur2, eager_cur2)
    torch.testing.assert_close(graph_hist2, eager_hist2)

    init_cur = torch.ones((2, 2), device="cuda:0", requires_grad=True)
    init_hist = torch.zeros((2, 2, 2), device="cuda:0", requires_grad=True)
    act_grad = torch.full((2, 2), 2.0, device="cuda:0", requires_grad=True)

    torch.cuda.synchronize()
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
      h.set_actions(init_cur, init_hist, env_mask=mask_tf)
      h.process_commands({"a": act_grad})
      feats = h.produce_features({})
      (feats["a"].sum() + feats["a_history"].sum()).backward()
    finally:
      torch.cuda.set_sync_debug_mode(prev)

    self.assertEqual(h._current_action.data_ptr(), cur_ptr)
    self.assertEqual(h._buffer.data_ptr(), buf_ptr)

  def test_set_actions_and_multistep_action_rate_bptt(self) -> None:
    h = action_history.ActionHistory(
        key="a",
        feature_shape=(2,),
        nworld=2,
        xpu_device="cpu",
        history_length=2,
    )
    assert h._buffer is not None
    ptr_cur = h._current_action.data_ptr()
    ptr_hist = h._buffer.data_ptr()

    a_prev = torch.tensor([[1.0, -1.0], [2.0, 0.0]], requires_grad=True)
    a_prev2 = torch.tensor([[0.5, 0.5], [1.0, 1.0]], requires_grad=True)
    h.set_actions(a_prev, torch.stack([a_prev2, torch.zeros_like(a_prev2)], 1))

    a0 = torch.tensor([[3.0, 1.0], [4.0, 2.0]], requires_grad=True)
    a1 = torch.tensor([[2.0, 2.0], [1.0, -1.0]], requires_grad=True)
    h.process_commands({"a": a0})
    f0 = h.produce_features({})
    rate0 = (f0["a"] - f0["a_history"][:, 0]).square().sum() + 0.5 * (
        f0["a_history"][:, 0] - f0["a_history"][:, 1]
    ).square().sum()

    h.reset(torch.tensor([True, False]))
    h.process_commands({"a": a1})
    f1 = h.produce_features({})
    (rate0 + (f1["a"] - f1["a_history"][:, 0]).square().sum()).backward()

    torch.testing.assert_close(
        a0.grad, torch.tensor([[4.0, 4.0], [10.0, 10.0]])
    )
    torch.testing.assert_close(
        a1.grad, torch.tensor([[4.0, 4.0], [-6.0, -6.0]])
    )
    torch.testing.assert_close(
        a_prev.grad, torch.tensor([[-3.5, -5.5], [-3.0, -5.0]])
    )
    torch.testing.assert_close(
        a_prev2.grad, torch.tensor([[-0.5, 1.5], [-1.0, 1.0]])
    )

    with torch.no_grad():
      h.reset(torch.tensor([True, True]))
    self.assertFalse(h._current_action.requires_grad)
    self.assertFalse(h._buffer.requires_grad)
    self.assertEqual(h._current_action.data_ptr(), ptr_cur)
    self.assertEqual(h._buffer.data_ptr(), ptr_hist)


if __name__ == "__main__":
  absltest.main()
