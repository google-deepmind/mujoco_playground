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

"""Tests for tensor utility functions."""

import dataclasses

from absl.testing import absltest
from reaf.simulation.torch._src.common import noise
from reaf.simulation.torch._src.common import tensors
import torch


class TensorsTest(absltest.TestCase):

  def test_masked_fill_with_none_mask_scalar(self):
    target = torch.zeros((4, 3))
    tensors.masked_fill(target, None, 5.0)
    self.assertTrue(torch.all(target == 5.0))

  def test_masked_fill_with_boolean_mask_scalar(self):
    target = torch.zeros((4, 3))
    env_mask = torch.tensor([True, False, True, False])
    tensors.masked_fill(target, env_mask, 2.5)
    expected = torch.tensor([
        [2.5, 2.5, 2.5],
        [0.0, 0.0, 0.0],
        [2.5, 2.5, 2.5],
        [0.0, 0.0, 0.0],
    ])
    torch.testing.assert_close(target, expected)

  def test_masked_fill_1d_target(self):
    target = torch.zeros(4, dtype=torch.long)
    env_mask = torch.tensor([False, True, True, False])
    tensors.masked_fill(target, env_mask, 10)
    expected = torch.tensor([0, 10, 10, 0], dtype=torch.long)
    torch.testing.assert_close(target, expected)

  def test_masked_fill_tensor_val(self):
    target = torch.zeros((4, 3))
    env_mask = torch.tensor([True, False, False, True])
    val = torch.tensor([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
        [7.0, 8.0, 9.0],
        [10.0, 11.0, 12.0],
    ])
    tensors.masked_fill(target, env_mask, val)
    expected = torch.tensor([
        [1.0, 2.0, 3.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [10.0, 11.0, 12.0],
    ])
    torch.testing.assert_close(target, expected)

  def test_masked_fill_multidimensional(self):
    target = torch.zeros((4, 2, 3))
    env_mask = torch.tensor([True, False, True, False])
    tensors.masked_fill(target, env_mask, 7.0)
    self.assertTrue(torch.all(target[0] == 7.0))
    self.assertTrue(torch.all(target[1] == 0.0))
    self.assertTrue(torch.all(target[2] == 7.0))
    self.assertTrue(torch.all(target[3] == 0.0))

  def test_masked_fill_slice_view(self):
    target = torch.zeros((4, 6))
    env_mask = torch.tensor([True, False, True, False])
    tensors.masked_fill(target[:, 2:5], env_mask, 3.0)
    self.assertTrue(torch.all(target[0, 2:5] == 3.0))
    self.assertTrue(torch.all(target[0, :2] == 0.0))
    self.assertTrue(torch.all(target[1, :] == 0.0))

  def test_masked_where(self):
    val = torch.ones((2, 3))
    other = torch.zeros((2, 3), requires_grad=True)
    self.assertIs(tensors.masked_where(None, val, other), val)
    torch.testing.assert_close(
        tensors.masked_where(None, 2.5, other), torch.full((2, 3), 2.5)
    )

    env_mask = torch.tensor([True, False])
    torch.testing.assert_close(
        tensors.masked_where(env_mask, 2.5, other),
        torch.tensor([[2.5, 2.5, 2.5], [0.0, 0.0, 0.0]]),
    )
    out = tensors.masked_where(env_mask, val, other)
    torch.testing.assert_close(
        out, torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    )
    out.sum().backward()
    torch.testing.assert_close(
        other.grad, torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    )

  def test_masked_where_mapping(self):
    env_mask = torch.tensor([True, False])
    val = {"x": torch.ones((2, 2)), "unbatched": torch.tensor([1.0, 2.0, 3.0])}
    other = {
        "x": torch.zeros((2, 2)),
        "unbatched": torch.tensor([4.0, 5.0, 6.0]),
    }
    self.assertEqual(
        tensors.masked_where(env_mask, val, {})["x"].tolist(),
        [[1.0, 1.0], [1.0, 1.0]],
    )
    out = tensors.masked_where(env_mask, val, other)
    torch.testing.assert_close(out["x"], torch.tensor([[1.0, 1.0], [0.0, 0.0]]))
    torch.testing.assert_close(out["unbatched"], val["unbatched"])

  def test_move_tensors_to_device_does_not_mutate_input(self):
    t1 = torch.tensor([1.0, 2.0])
    t2 = torch.tensor([3.0])
    nested = {"a": t1, "b": [t2], "c": ("label", {"d": t1}), "n": 5}
    moved = tensors.move_tensors_to_device(nested, "meta")

    self.assertIsNot(moved, nested)
    self.assertEqual(moved["a"].device.type, "meta")
    self.assertEqual(moved["b"][0].device.type, "meta")
    self.assertEqual(moved["n"], 5)
    self.assertEqual(moved["c"][0], "label")
    self.assertEqual(moved["c"][1]["d"].device.type, "meta")
    # Original container and tensors remain on CPU.
    self.assertEqual(nested["a"].device.type, "cpu")
    self.assertEqual(nested["b"][0].device.type, "cpu")
    self.assertEqual(nested["c"][1]["d"].device.type, "cpu")

  def test_move_tensors_to_device_optree_dataclasses(self):
    @dataclasses.dataclass(frozen=True)
    class _Plain:
      bounds: tuple[float, float]

    plain = _Plain(bounds=(0.1, 0.2))
    self.assertIs(tensors.move_tensors_to_device(plain, "meta"), plain)

    low = torch.tensor([0.5, 1.5])
    high = torch.tensor([1.0, 2.0])
    dist = noise.Uniform(low=low, high=high)
    cfg = noise.Noise(dist=dist, op="scale")
    moved = tensors.move_tensors_to_device(cfg, "meta")

    assert isinstance(moved.dist, noise.Uniform)
    assert isinstance(moved.dist.low, torch.Tensor)
    assert isinstance(moved.dist.high, torch.Tensor)
    self.assertEqual(moved.dist.low.device.type, "meta")
    self.assertEqual(moved.dist.high.device.type, "meta")
    self.assertEqual(moved.op, "scale")
    # Original Noise dataclass and tensors remain untouched on CPU.
    self.assertIs(cfg.dist, dist)
    self.assertIs(dist.low, low)
    self.assertIs(dist.high, high)
    self.assertEqual(low.device.type, "cpu")
    self.assertEqual(high.device.type, "cpu")


if __name__ == "__main__":
  absltest.main()
