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

"""Tests for math helper functions."""

from collections.abc import Callable
import math

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from reaf.simulation.torch._src.common import math as pg_math
import scipy.spatial.transform
import torch

R = scipy.spatial.transform.Rotation


class MathTest(parameterized.TestCase):

  def test_quat_mul(self):
    # Identity quaternion
    q1 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    q2 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    res = pg_math.quat_mul(q1, q2)
    torch.testing.assert_close(res, torch.tensor([1.0, 0.0, 0.0, 0.0]))

    # Rotation 90 deg around Z:
    # q = [cos(theta/2), 0, 0, sin(theta/2)]
    #   = [cos(pi/4), 0, 0, sin(pi/4)] = [0.7071, 0, 0, 0.7071]
    q_90_z = torch.tensor([0.70710678, 0.0, 0.0, 0.70710678])
    # Rotate twice should be 180 deg around Z -> [0, 0, 0, 1]
    res = pg_math.quat_mul(q_90_z, q_90_z)
    torch.testing.assert_close(
        res, torch.tensor([0.0, 0.0, 0.0, 1.0]), atol=1e-6, rtol=1e-6
    )

    # Batch support (2D batch)
    q_batch_1 = torch.stack([q1, q_90_z])
    q_batch_2 = torch.stack([q2, q_90_z])
    res_batch = pg_math.quat_mul(q_batch_1, q_batch_2)
    expected = torch.stack([
        torch.tensor([1.0, 0.0, 0.0, 0.0]),
        torch.tensor([0.0, 0.0, 0.0, 1.0]),
    ])
    torch.testing.assert_close(res_batch, expected, atol=1e-6, rtol=1e-6)

    # 3D Batch support (N, M, 4)
    q_3d_1 = torch.stack([q_batch_1, q_batch_1])  # (2, 2, 4)
    q_3d_2 = torch.stack([q_batch_2, q_batch_2])  # (2, 2, 4)
    res_3d = pg_math.quat_mul(q_3d_1, q_3d_2)
    expected_3d = torch.stack([expected, expected])  # (2, 2, 4)
    torch.testing.assert_close(res_3d, expected_3d, atol=1e-6, rtol=1e-6)

  def test_quat_rotate(self):
    # Identity quaternion should leave vector unchanged.
    q_id = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    v = torch.tensor([[1.0, 2.0, 3.0]])
    res = pg_math.quat_rotate(q_id, v)
    torch.testing.assert_close(res, v, atol=1e-6, rtol=1e-6)

    # 90 deg rotation around Z: [1, 0, 0] -> [0, 1, 0]
    q_90_z = torch.tensor([[0.70710678, 0.0, 0.0, 0.70710678]])
    v_x = torch.tensor([[1.0, 0.0, 0.0]])
    res = pg_math.quat_rotate(q_90_z, v_x)
    torch.testing.assert_close(
        res, torch.tensor([[0.0, 1.0, 0.0]]), atol=1e-6, rtol=1e-6
    )

    # Batch support.
    q_batch = torch.stack([q_id.squeeze(), q_90_z.squeeze()])
    v_batch = torch.stack([v.squeeze(), v_x.squeeze()])
    res_batch = pg_math.quat_rotate(q_batch, v_batch)
    expected = torch.stack([v.squeeze(), torch.tensor([0.0, 1.0, 0.0])])
    torch.testing.assert_close(res_batch, expected, atol=1e-6, rtol=1e-6)

    # Mixed precision support.
    q_float = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    v_double = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
    res_mixed = pg_math.quat_rotate(q_float, v_double)
    self.assertEqual(res_mixed.dtype, torch.float32)
    torch.testing.assert_close(
        res_mixed, v_double.float(), atol=1e-6, rtol=1e-6
    )

  def test_quat_rotate_inverse(self):
    # Identity quaternion inverse should leave vector unchanged.
    q_id = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    v = torch.tensor([[1.0, 2.0, 3.0]])
    res = pg_math.quat_rotate_inverse(q_id, v)
    torch.testing.assert_close(res, v, atol=1e-6, rtol=1e-6)

    # 90 deg rotation around Z: inverse should rotate [0, 1, 0] -> [1, 0, 0]
    q_90_z = torch.tensor([[0.70710678, 0.0, 0.0, 0.70710678]])
    v_y = torch.tensor([[0.0, 1.0, 0.0]])
    res = pg_math.quat_rotate_inverse(q_90_z, v_y)
    torch.testing.assert_close(
        res, torch.tensor([[1.0, 0.0, 0.0]]), atol=1e-6, rtol=1e-6
    )

    # Mixed precision support.
    q_float = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    v_double = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
    res_mixed = pg_math.quat_rotate_inverse(q_float, v_double)
    self.assertEqual(res_mixed.dtype, torch.float32)
    torch.testing.assert_close(
        res_mixed, v_double.float(), atol=1e-6, rtol=1e-6
    )

  def test_quat_rotate_inverse_consistency(self):
    # quat_rotate_inverse(q, quat_rotate(q, v)) == v
    q = torch.tensor([[0.5, 0.5, 0.5, 0.5]])  # unit quaternion
    v = torch.tensor([[1.0, 2.0, 3.0]])
    rotated = pg_math.quat_rotate(q, v)
    recovered = pg_math.quat_rotate_inverse(q, rotated)
    torch.testing.assert_close(recovered, v, atol=1e-5, rtol=1e-5)

  def test_quat_conjugate(self):
    q = torch.tensor([0.5, 0.5, 0.5, 0.5])
    conj = pg_math.quat_conjugate(q)
    torch.testing.assert_close(
        conj, torch.tensor([0.5, -0.5, -0.5, -0.5]), atol=1e-6, rtol=1e-6
    )

    # Batch support.
    q_batch = torch.stack([q, torch.tensor([1.0, 0.0, 0.0, 0.0])])
    conj_batch = pg_math.quat_conjugate(q_batch)
    expected = torch.stack([
        torch.tensor([0.5, -0.5, -0.5, -0.5]),
        torch.tensor([1.0, 0.0, 0.0, 0.0]),
    ])
    torch.testing.assert_close(conj_batch, expected, atol=1e-6, rtol=1e-6)

  def test_quat_error_magnitude(self):
    # Same quaternion => near-zero error (clamped to ~0.00283 by 1-1e-6 floor).
    q = torch.tensor([[0.5, 0.5, 0.5, 0.5]])
    err = pg_math.quat_error_magnitude(q, q)
    torch.testing.assert_close(err, torch.tensor([0.0]), atol=3e-3, rtol=1.0)

    # 90 deg rotation around Z vs identity => pi/2 error.
    q_id = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    q_90_z = torch.tensor([[0.70710678, 0.0, 0.0, 0.70710678]])
    err = pg_math.quat_error_magnitude(q_id, q_90_z)
    torch.testing.assert_close(
        err, torch.tensor([math.pi / 2]), atol=1e-5, rtol=1e-5
    )

  def test_quat_and_rotation_conversions(self):
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    r = pg_math.quat_to_matrix(q)
    expected_r = torch.eye(3).unsqueeze(0)
    torch.testing.assert_close(r, expected_r)

    d6 = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
    r_from_6d = pg_math.rotation_6d_to_matrix(d6)
    torch.testing.assert_close(r_from_6d, expected_r)

    d6_recon = pg_math.rot_matrix_to_6d(r_from_6d)
    torch.testing.assert_close(d6_recon, d6)

  def test_matrix_to_quat(self):
    r = torch.eye(3)
    q = pg_math.matrix_to_quat(r)
    expected_q = torch.tensor([1.0, 0.0, 0.0, 0.0])
    torch.testing.assert_close(q, expected_q)

    r_batched = torch.eye(3).repeat(2, 1, 1)
    q_batched = pg_math.matrix_to_quat(r_batched)
    expected_q_batched = expected_q.repeat(2, 1)
    torch.testing.assert_close(q_batched, expected_q_batched)

    q_branches = torch.eye(4)  # Exercises all 4 Shepperd branches (t0..t3).
    q_orig = torch.randn(10, 4)
    q_orig = q_orig / torch.linalg.norm(q_orig, dim=-1, keepdim=True)
    q_orig = torch.where(q_orig[:, 0:1] < 0, -q_orig, q_orig)
    q_orig = torch.cat([q_branches, q_orig], dim=0)

    r_orig = pg_math.quat_to_matrix(q_orig)
    q_recon = pg_math.matrix_to_quat(r_orig)
    torch.testing.assert_close(
        pg_math.matrix_to_quat(r_orig.view(2, 7, 3, 3)),
        q_recon.view(2, 7, 4),
    )
    q_recon = torch.where(q_recon[:, 0:1] < 0, -q_recon, q_recon)

    torch.testing.assert_close(q_recon, q_orig, atol=1e-5, rtol=1e-5)

    r_np = r_orig.numpy()
    r_scipy = R.from_matrix(r_np)
    q_scipy = r_scipy.as_quat()
    q_scipy_wxyz = np.stack(
        [q_scipy[:, 3], q_scipy[:, 0], q_scipy[:, 1], q_scipy[:, 2]], axis=-1
    )
    q_scipy_wxyz = torch.from_numpy(q_scipy_wxyz).to(q_recon.dtype)
    q_scipy_wxyz = torch.where(
        q_scipy_wxyz[:, 0:1] < 0, -q_scipy_wxyz, q_scipy_wxyz
    )
    torch.testing.assert_close(q_recon, q_scipy_wxyz, atol=1e-5, rtol=1e-5)

  def test_quat_from_euler_extrinsic_zyx(self):
    roll = torch.tensor([0.0])
    pitch = torch.tensor([0.0])
    yaw = torch.tensor([0.0])
    q = pg_math.quat_from_euler_extrinsic_zyx(roll, pitch, yaw)
    expected_q = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    torch.testing.assert_close(q, expected_q)

    half_pi = torch.tensor([torch.pi / 2.0])
    zero = torch.tensor([0.0])

    q_roll = pg_math.quat_from_euler_extrinsic_zyx(half_pi, zero, zero)
    expected_roll = torch.tensor([[0.70710678, 0.70710678, 0.0, 0.0]])
    torch.testing.assert_close(q_roll, expected_roll)

    q_pitch = pg_math.quat_from_euler_extrinsic_zyx(zero, half_pi, zero)
    expected_pitch = torch.tensor([[0.70710678, 0.0, 0.70710678, 0.0]])
    torch.testing.assert_close(q_pitch, expected_pitch)

    q_yaw = pg_math.quat_from_euler_extrinsic_zyx(zero, zero, half_pi)
    expected_yaw = torch.tensor([[0.70710678, 0.0, 0.0, 0.70710678]])
    torch.testing.assert_close(q_yaw, expected_yaw)

    q_comb = pg_math.quat_from_euler_extrinsic_zyx(zero, half_pi, half_pi)
    expected_comb = torch.tensor([[0.5, 0.5, 0.5, 0.5]])
    torch.testing.assert_close(q_comb, expected_comb)

    roll_rand = torch.randn(10)
    pitch_rand = torch.randn(10)
    yaw_rand = torch.randn(10)
    q_rand = pg_math.quat_from_euler_extrinsic_zyx(
        roll_rand, pitch_rand, yaw_rand
    )

    angles = np.stack(
        [yaw_rand.numpy(), pitch_rand.numpy(), roll_rand.numpy()], axis=-1
    )
    r_scipy = R.from_euler('zyx', angles, degrees=False)
    q_scipy = r_scipy.as_quat()
    q_scipy_wxyz = np.stack(
        [q_scipy[:, 3], q_scipy[:, 0], q_scipy[:, 1], q_scipy[:, 2]], axis=-1
    )
    q_scipy_wxyz = torch.from_numpy(q_scipy_wxyz).to(q_rand.dtype)

    q_rand = torch.where(q_rand[:, 0:1] < 0, -q_rand, q_rand)
    q_scipy_wxyz = torch.where(
        q_scipy_wxyz[:, 0:1] < 0, -q_scipy_wxyz, q_scipy_wxyz
    )
    torch.testing.assert_close(q_rand, q_scipy_wxyz, atol=1e-5, rtol=1e-5)

  def test_quat_inv_identity(self):
    """Inverse of identity quaternion is identity."""
    q = torch.tensor([1.0, 0.0, 0.0, 0.0])
    q_inv = pg_math.quat_inv(q)
    torch.testing.assert_close(
        q_inv, torch.tensor([1.0, 0.0, 0.0, 0.0]), atol=1e-6, rtol=1e-6
    )

  def test_quat_inv_unit(self):
    """For unit quaternions, inv equals conjugate; q * q_inv = identity."""
    q = torch.tensor([0.5, 0.5, 0.5, 0.5])  # unit quaternion
    q_inv = pg_math.quat_inv(q)
    torch.testing.assert_close(
        q_inv,
        pg_math.quat_conjugate(q),
        atol=1e-6,
        rtol=1e-6,
    )
    product = pg_math.quat_mul(q, q_inv)
    torch.testing.assert_close(
        product, torch.tensor([1.0, 0.0, 0.0, 0.0]), atol=1e-6, rtol=1e-6
    )

  def test_quat_inv_non_unit(self):
    """Inverse of non-unit quaternion: q * q_inv = identity (scaled)."""
    q = torch.tensor([2.0, 1.0, 0.0, 0.0])  # non-unit
    q_inv = pg_math.quat_inv(q)
    product = pg_math.quat_mul(q, q_inv)
    torch.testing.assert_close(
        product, torch.tensor([1.0, 0.0, 0.0, 0.0]), atol=1e-5, rtol=1e-5
    )

  def test_quat_inv_batch(self):
    """Batch inverse."""
    q_batch = torch.tensor([
        [1.0, 0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5, 0.5],
    ])
    q_inv_batch = pg_math.quat_inv(q_batch)
    product = pg_math.quat_mul(q_batch, q_inv_batch)
    expected = torch.tensor([
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ])
    torch.testing.assert_close(product, expected, atol=1e-6, rtol=1e-6)

  def test_axis_angle_from_quat_identity(self):
    """Identity quaternion maps to zero rotation vector."""
    q = torch.tensor([1.0, 0.0, 0.0, 0.0])
    aa = pg_math.axis_angle_from_quat(q)
    torch.testing.assert_close(
        aa, torch.tensor([0.0, 0.0, 0.0]), atol=1e-6, rtol=1e-6
    )

  def test_axis_angle_from_quat_90_deg(self):
    """90 deg around Z => axis-angle = [0, 0, pi/2]."""
    q = torch.tensor([0.70710678, 0.0, 0.0, 0.70710678])
    aa = pg_math.axis_angle_from_quat(q)
    expected = torch.tensor([0.0, 0.0, math.pi / 2])
    torch.testing.assert_close(aa, expected, atol=1e-5, rtol=1e-5)

  def test_axis_angle_from_quat_90_deg_x(self):
    """90 deg around X => axis-angle = [pi/2, 0, 0]."""
    q = torch.tensor([0.70710678, 0.70710678, 0.0, 0.0])
    aa = pg_math.axis_angle_from_quat(q)
    expected = torch.tensor([math.pi / 2, 0.0, 0.0])
    torch.testing.assert_close(aa, expected, atol=1e-5, rtol=1e-5)

  def test_axis_angle_from_quat_roundtrip(self):
    """axis_angle_to_quat(axis_angle_from_quat(q)) ≈ q."""
    n = 8
    q = torch.randn(n, 4)
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    q = torch.where(q[:, 0:1] < 0, -q, q)  # positive w hemisphere
    aa = pg_math.axis_angle_from_quat(q)
    angle = torch.linalg.norm(aa, dim=-1)
    axis = aa / angle.unsqueeze(-1).clamp(min=1e-8)
    q_recon = pg_math.axis_angle_to_quat(axis, angle)
    q_recon = torch.where(q_recon[:, 0:1] < 0, -q_recon, q_recon)
    torch.testing.assert_close(q_recon, q, atol=1e-5, rtol=1e-5)

  def test_axis_angle_from_quat_scipy(self):
    """Cross-validate against scipy rotvec."""
    q_wxyz = torch.tensor([
        [0.70710678, 0.70710678, 0.0, 0.0],  # 90° X
        [0.70710678, 0.0, 0.70710678, 0.0],  # 90° Y
        [0.70710678, 0.0, 0.0, 0.70710678],  # 90° Z
    ])
    # scipy uses xyzw convention
    q_xyzw = np.stack(
        [
            q_wxyz[:, 1].numpy(),
            q_wxyz[:, 2].numpy(),
            q_wxyz[:, 3].numpy(),
            q_wxyz[:, 0].numpy(),
        ],
        axis=-1,
    )
    expected_aa = torch.from_numpy(R.from_quat(q_xyzw).as_rotvec()).float()
    aa = pg_math.axis_angle_from_quat(q_wxyz)
    torch.testing.assert_close(aa, expected_aa, atol=1e-5, rtol=1e-5)

  def test_quat_box_minus_identity(self):
    """Box-minus of identical quaternions is zero."""
    q = torch.tensor([0.5, 0.5, 0.5, 0.5])
    diff = pg_math.quat_box_minus(q, q)
    torch.testing.assert_close(
        diff, torch.tensor([0.0, 0.0, 0.0]), atol=1e-6, rtol=1e-6
    )

  def test_quat_box_minus_known_diff(self):
    """90° Z rotation box-minus identity = [0, 0, pi/2]."""
    q_id = torch.tensor([1.0, 0.0, 0.0, 0.0])
    q_90z = torch.tensor([0.70710678, 0.0, 0.0, 0.70710678])
    diff = pg_math.quat_box_minus(q_90z, q_id)
    expected = torch.tensor([0.0, 0.0, math.pi / 2])
    torch.testing.assert_close(diff, expected, atol=1e-5, rtol=1e-5)

  def test_quat_box_minus_antisymmetry(self):
    """box_minus(q1, q2) ≈ -box_minus(q2, q1)."""
    q1 = torch.tensor([0.70710678, 0.70710678, 0.0, 0.0])
    q2 = torch.tensor([0.70710678, 0.0, 0.70710678, 0.0])
    diff12 = pg_math.quat_box_minus(q1, q2)
    diff21 = pg_math.quat_box_minus(q2, q1)
    torch.testing.assert_close(diff12, -diff21, atol=1e-5, rtol=1e-5)

  def test_quat_error_magnitude2_same(self):
    """Same quaternion => zero error."""
    q = torch.tensor([[0.5, 0.5, 0.5, 0.5]])
    err = pg_math.quat_error_magnitude2(q, q)
    torch.testing.assert_close(err, torch.tensor([0.0]), atol=1e-6, rtol=1e-6)

  def test_quat_error_magnitude2_known_angle(self):
    """Identity vs 90° Z should give pi/2."""
    q_id = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    q_90z = torch.tensor([[0.70710678, 0.0, 0.0, 0.70710678]])
    err = pg_math.quat_error_magnitude2(q_id, q_90z)
    torch.testing.assert_close(
        err, torch.tensor([math.pi / 2]), atol=1e-5, rtol=1e-5
    )

  def test_quat_error_magnitude2_consistency(self):
    """quat_error_magnitude2 agrees with quat_error_magnitude."""
    q1 = torch.randn(5, 4)
    q1 = q1 / torch.linalg.norm(q1, dim=-1, keepdim=True)
    q2 = torch.randn(5, 4)
    q2 = q2 / torch.linalg.norm(q2, dim=-1, keepdim=True)
    torch.manual_seed(42)
    err1 = pg_math.quat_error_magnitude(q1, q2)
    err2 = pg_math.quat_error_magnitude2(q1, q2)
    torch.testing.assert_close(err1, err2, atol=1e-4, rtol=1e-4)

  def test_quat_error_magnitude2_matches_box_minus_norm(self):
    """Equals the norm of quat_box_minus, with finite gradients at zero/180."""
    q1 = torch.randn(64, 4, dtype=torch.float64)
    q1 = q1 / torch.linalg.norm(q1, dim=-1, keepdim=True)
    q2 = torch.randn(64, 4, dtype=torch.float64)
    q2 = q2 / torch.linalg.norm(q2, dim=-1, keepdim=True)
    q2[:8] = q1[:8]  # Identical orientations.
    q2[8:16] = -q1[8:16]  # Same orientation, opposite hemisphere.
    q1[16] = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    q2[16] = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64)  # 180 deg.
    expected = torch.linalg.norm(pg_math.quat_box_minus(q1, q2), dim=-1)
    err = pg_math.quat_error_magnitude2(q1, q2)
    torch.testing.assert_close(err, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        err[:16], torch.zeros(16, dtype=torch.float64), atol=1e-6, rtol=0.0
    )
    torch.testing.assert_close(
        err[16], torch.tensor(math.pi, dtype=torch.float64), atol=1e-6, rtol=0.0
    )

    q1.requires_grad_(True)
    q2.requires_grad_(True)
    pg_math.quat_error_magnitude2(q1, q2).sum().backward()
    self.assertTrue(torch.isfinite(q1.grad).all().item())
    self.assertTrue(torch.isfinite(q2.grad).all().item())

  def test_quat_error_magnitude2_smooth_eps(self):
    """Smooth eps gives C^1 gradients at 0/pi, non-identity q2, and low dtypes."""
    q_non_id = torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float64)
    q_90x = torch.tensor(
        [math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0], dtype=torch.float64
    )
    q_180x = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    q1 = torch.stack(
        [
            torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64),  # theta=0
            torch.tensor([-1.0, 0.0, 0.0, 0.0], dtype=torch.float64),  # -q
            pg_math.quat_mul(q_90x, q_non_id),  # pi/2 with non-identity q2
            pg_math.quat_mul(q_180x, q_non_id),  # pi with non-identity q2
        ],
    )
    q2 = torch.stack(
        [
            torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64),
            torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64),
            q_non_id,
            q_non_id,
        ],
    )
    err = pg_math.quat_error_magnitude2(q1, q2, eps=1e-12)
    expected = pg_math.quat_error_magnitude2(q1, q2)
    torch.testing.assert_close(err, expected, atol=1e-5, rtol=1e-5)

    # Gradcheck (step 1e-6 << sqrt(1e-4)) verifies C^1 smoothness and exact
    # gradients across theta=0, intermediate angles, and antipodal theta=pi.
    q1_gc = q1.clone().requires_grad_(True)
    q2_gc = q2.clone().requires_grad_(True)
    self.assertTrue(
        torch.autograd.gradcheck(
            lambda a, b: pg_math.quat_error_magnitude2(a, b, 1e-4),
            (q1_gc, q2_gc),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )
    )
    self.assertTrue(
        torch.autograd.gradcheck(
            lambda a, b: pg_math.quat_error_magnitude2(a, b, 1e-4).square(),
            (q1_gc, q2_gc),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )
    )

    # Continuity across antipodal theta=pi (w = +delta vs -delta).
    delta = 1e-5
    q_near_pi = torch.tensor(
        [
            [delta, math.sqrt(1.0 - delta * delta), 0.0, 0.0],
            [-delta, math.sqrt(1.0 - delta * delta), 0.0, 0.0],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    q_id2 = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float64
    )
    pg_math.quat_error_magnitude2(
        q_near_pi, q_id2, eps=1e-6
    ).square().sum().backward()
    assert q_near_pi.grad is not None
    self.assertLess(q_near_pi.grad[:, 0].abs().max().item(), 0.2)

    # Runtime dtypes (float32, float16, bfloat16) and mixed-dtype promotion.
    dtype_pairs = (
        (torch.float32, torch.float32, 1e-4),
        (torch.float16, torch.float16, 2e-2),
        (torch.bfloat16, torch.bfloat16, 5e-2),
        (torch.float16, torch.float32, 1e-2),
    )
    for dt1, dt2, atol in dtype_pairs:
      q1_t = q1.to(dt1).requires_grad_(True)
      q2_t = q2.to(dt2).requires_grad_(True)
      err_t = pg_math.quat_error_magnitude2(q1_t, q2_t, eps=1e-12)
      self.assertEqual(err_t.dtype, torch.promote_types(dt1, dt2))
      torch.testing.assert_close(err_t.double(), expected, atol=atol, rtol=0.0)
      err_t.square().sum().backward()
      assert q1_t.grad is not None
      assert q2_t.grad is not None
      self.assertTrue(torch.isfinite(q1_t.grad).all().item())
      self.assertTrue(torch.isfinite(q2_t.grad).all().item())

    for bad_eps in (-1e-6, float('nan')):
      with self.assertRaisesRegex(ValueError, 'eps must be non-negative'):
        pg_math.quat_error_magnitude2(q1, q2, eps=bad_eps)

  def test_yaw_from_quat(self):
    """yaw_from_quat matches rotation matrix heading, handles edges & scaling."""
    # Independent check on random unit quaternions against quat_to_matrix.
    torch.manual_seed(0)
    q_rand = torch.randn(32, 4, dtype=torch.float64)
    q_rand = q_rand / torch.linalg.norm(q_rand, dim=-1, keepdim=True)
    rot = pg_math.quat_to_matrix(q_rand)
    expected_rand = torch.atan2(rot[..., 1, 0], rot[..., 0, 0])
    torch.testing.assert_close(
        pg_math.yaw_from_quat(q_rand), expected_rand, atol=1e-12, rtol=0
    )

    # Known Euler triples including boundary yaws (0, +/-pi) and large roll.
    roll = torch.tensor(
        [0.3, -0.4, 0.0, math.pi, -math.pi], dtype=torch.float64
    )
    pitch = torch.tensor([-0.2, 0.5, 0.0, 0.2, -0.3], dtype=torch.float64)
    yaw = torch.tensor([1.1, -2.2, 0.0, math.pi, -math.pi], dtype=torch.float64)
    q = pg_math.quat_from_euler_xyz(roll, pitch, yaw)
    got_yaw = pg_math.yaw_from_quat(q)
    # Compare via (cos, sin) so +pi and -pi are treated identically.
    torch.testing.assert_close(
        torch.cos(got_yaw), torch.cos(yaw), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        torch.sin(got_yaw), torch.sin(yaw), atol=1e-6, rtol=0
    )

    # Scale invariance (positive, negative, and fractional scales).
    for scale in (3.5, -1.0, 0.25):
      torch.testing.assert_close(
          pg_math.yaw_from_quat(q * scale), got_yaw, atol=1e-6, rtol=0
      )
      torch.testing.assert_close(
          pg_math.yaw_quat(q * scale), pg_math.yaw_quat(q), atol=1e-6, rtol=0
      )

    # 1-D single quaternion and 3-D batched inputs.
    torch.testing.assert_close(
        pg_math.yaw_from_quat(q[0]), got_yaw[0], atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        pg_math.yaw_from_quat(q.unsqueeze(0)),
        got_yaw.unsqueeze(0),
        atol=1e-6,
        rtol=0,
    )

    # Degenerate inputs: gimbal lock (pitch = +/-pi/2) and zero quaternion.
    q_gimbal = pg_math.quat_from_euler_xyz(
        torch.tensor([0.0, 0.3], dtype=torch.float64),
        torch.tensor([math.pi / 2, -math.pi / 2], dtype=torch.float64),
        torch.tensor([0.7, -1.2], dtype=torch.float64),
    )
    q_degen = torch.cat(
        [q_gimbal, torch.zeros(1, 4, dtype=torch.float64)], dim=0
    )
    self.assertTrue(torch.isfinite(pg_math.yaw_from_quat(q_degen)).all().item())

  @parameterized.named_parameters(
      ('float32', torch.float32, 1e-5, 2.5e-3, 3.2e-3),
      ('float64', torch.float64, 1e-10, 2.5e-5, 4.0e-5),
  )
  def test_quat_slerp(
      self,
      dtype: torch.dtype,
      atol: float,
      small_angle: float,
      near_angle: float,
  ):
    """quat_slerp matches scipy Slerp, shortest path, edges, and broadcasts."""
    z_axis = torch.tensor([[0.0, 0.0, 1.0]], dtype=dtype)
    q_id, q_90z, q_small, q_near = pg_math.axis_angle_to_quat(
        z_axis.expand(4, 3),
        torch.tensor([0.0, math.pi / 2, small_angle, near_angle], dtype=dtype),
    )
    # Exact 180-deg quaternion so q_id' * q_180z == 0.0 (cos(pi/2) is nonzero).
    q_180z = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=dtype)
    weights = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=dtype)
    expected = pg_math.axis_angle_to_quat(
        z_axis.expand(5, 3), weights * (math.pi / 2)
    )

    # Known rotation (0..90 deg around Z) and shortest-path (-q1) alignment.
    torch.testing.assert_close(
        pg_math.quat_slerp(q_id, q_90z, weights), expected, atol=atol, rtol=0
    )
    torch.testing.assert_close(
        pg_math.quat_slerp(q_id, -q_90z, weights), expected, atol=atol, rtol=0
    )

    # Identical, antipodal, exact 180-deg, and both sides of the small-angle
    # threshold (full-quaternion compare checks shape, dtype, sign, and norm).
    edge_expected = pg_math.axis_angle_to_quat(
        z_axis.expand(5, 3),
        torch.tensor(
            [0.0, 0.0, math.pi / 4, 0.25 * small_angle, 0.25 * near_angle],
            dtype=dtype,
        ),
    )
    for q_end, q_exp in zip(
        (q_id, -q_id, q_180z, q_small, q_near), edge_expected
    ):
      torch.testing.assert_close(
          pg_math.quat_slerp(q_id, q_end, 0.25), q_exp, atol=atol, rtol=0
      )

    # Random unit quaternions vs scipy Slerp (aligned to q0's hemisphere).
    torch.manual_seed(0)
    q0 = torch.nn.functional.normalize(torch.randn(16, 4, dtype=dtype), dim=-1)
    q1 = torch.nn.functional.normalize(torch.randn(16, 4, dtype=dtype), dim=-1)
    t_rand = torch.rand(16, dtype=dtype)
    q_refs = []
    for i in range(16):
      # scipy Rotation uses xyzw convention.
      slerp = scipy.spatial.transform.Slerp(
          [0.0, 1.0],
          R.from_quat(torch.stack([q0[i], q1[i]])[:, [1, 2, 3, 0]].numpy()),
      )
      q_xyzw = slerp(float(t_rand[i])).as_quat()
      q_refs.append([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
    q_ref = torch.tensor(q_refs, dtype=dtype)
    q_ref = torch.where(
        (q0 * q_ref).sum(dim=-1, keepdim=True) < 0, -q_ref, q_ref
    )
    torch.testing.assert_close(
        pg_math.quat_slerp(q0, q1, t_rand), q_ref, atol=atol, rtol=0
    )

    # Distinct leading batch dims (!= 4) and broadcastable q0, q1, and t.
    q0_3d = q0[:2].view(2, 1, 4)
    q1_3d = q1[:3].view(1, 3, 4)
    t_bcast = torch.tensor([[0.2], [0.8]], dtype=dtype)
    expected_3d = torch.stack([
        pg_math.quat_slerp(q0_3d[0].expand(3, 4), q1_3d[0], 0.2),
        pg_math.quat_slerp(q0_3d[1].expand(3, 4), q1_3d[0], 0.8),
    ])
    torch.testing.assert_close(
        pg_math.quat_slerp(q0_3d, q1_3d, t_bcast),
        expected_3d,
        atol=atol,
        rtol=0,
    )
    torch.testing.assert_close(
        pg_math.quat_slerp(q_id, q_90z, torch.tensor(0.5, dtype=dtype)),
        expected[2],
        atol=atol,
        rtol=0,
    )

    # Finite gradients on identical, antipodal, norm>1, 180-deg, and general.
    q0_g = torch.stack([q_id, q_id, q_id, q_id, q_id]).requires_grad_(True)
    q1_g = torch.stack(
        [q_id, -q_id, q_id * 1.0001, q_180z, q_90z]
    ).requires_grad_(True)
    t_g = torch.full((5,), 0.25, dtype=dtype, requires_grad=True)
    pg_math.quat_slerp(q0_g, q1_g, t_g).sum().backward()
    for g in (q0_g.grad, q1_g.grad, t_g.grad):
      assert g is not None
      self.assertTrue(torch.isfinite(g).all().item())

  def test_quat_slerp_gradcheck(self):
    """quat_slerp autograd matches finite differences across both branches."""
    torch.manual_seed(0)
    q0_rand = torch.nn.functional.normalize(
        torch.randn(4, 4, dtype=torch.float64), dim=-1
    )
    q1_rand = torch.nn.functional.normalize(
        torch.randn(4, 4, dtype=torch.float64), dim=-1
    )
    z_axis = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    q_id, q_small, q_near = pg_math.axis_angle_to_quat(
        z_axis.expand(3, 3),
        torch.tensor([0.0, 1e-5, 4e-5], dtype=torch.float64),
    )
    # Cover general (both dot signs), identical, antipodal, norm>1, and both
    # sides of the float64 small-angle threshold.
    q0 = torch.cat([q0_rand, q_id.expand(5, 4)]).requires_grad_(True)
    q1 = torch.cat([
        q1_rand,
        torch.stack([q_id, -q_id, q_id * 1.0001, q_small, q_near]),
    ]).requires_grad_(True)
    t = torch.cat([
        torch.rand(4, dtype=torch.float64),
        torch.full((5,), 0.25, dtype=torch.float64),
    ]).requires_grad_(True)
    self.assertTrue(
        torch.autograd.gradcheck(
            pg_math.quat_slerp, (q0, q1, t), eps=1e-6, atol=1e-4, rtol=1e-3
        )
    )

    # Exact q0' * q1 == 0 matches the right-hand derivative of the +q1 branch.
    grads = []
    for d in (0.0, 1e-12):
      a = q_id.clone().requires_grad_(True)
      b = torch.tensor(
          [d, 0.0, 0.0, math.sqrt(1.0 - d * d)],
          dtype=torch.float64,
          requires_grad=True,
      )
      w = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
      pg_math.quat_slerp(a, b, w).sum().backward()
      grads.append((a.grad, b.grad, w.grad))
    for g_zero, g_pos in zip(*grads):
      assert g_zero is not None and g_pos is not None
      torch.testing.assert_close(g_zero, g_pos, atol=1e-10, rtol=0)

  def test_quat_from_euler_xyz_scipy(self):
    """quat_from_euler_xyz matches scipy extrinsic 'xyz' Euler angles."""
    roll, pitch, yaw = torch.randn(3, 10, dtype=torch.float64)
    q = pg_math.quat_from_euler_xyz(roll, pitch, yaw)
    angles = torch.stack([roll, pitch, yaw], dim=-1).numpy()
    q_xyzw = R.from_euler('xyz', angles).as_quat()
    q_scipy = torch.from_numpy(q_xyzw[:, [3, 0, 1, 2]])
    q = torch.where(q[:, 0:1] < 0, -q, q)
    q_scipy = torch.where(q_scipy[:, 0:1] < 0, -q_scipy, q_scipy)
    torch.testing.assert_close(q, q_scipy, atol=1e-10, rtol=1e-10)

  def test_yaw_quat_pure_yaw(self):
    """A pure yaw rotation should be returned unchanged (up to sign)."""
    yaw_angle = math.pi / 3
    q_yaw = torch.tensor(
        [math.cos(yaw_angle / 2), 0.0, 0.0, math.sin(yaw_angle / 2)]
    )
    result = pg_math.yaw_quat(q_yaw.unsqueeze(0)).squeeze(0)
    # Normalize sign for comparison
    result = result * torch.sign(result[0])
    q_yaw = q_yaw * torch.sign(q_yaw[0])
    torch.testing.assert_close(result, q_yaw, atol=1e-5, rtol=1e-5)

  def test_yaw_quat_compound_rotation(self):
    """Compound rotation keeps only yaw, discarding roll/pitch."""
    # Build a quaternion with roll=30°, pitch=45°, yaw=60°
    roll = torch.tensor([math.radians(30)])
    pitch = torch.tensor([math.radians(45)])
    yaw = torch.tensor([math.radians(60)])
    q = pg_math.quat_from_euler_xyz(roll, pitch, yaw)
    q_yaw = pg_math.yaw_quat(q)
    # The yaw-only quaternion should have zero x and y components
    torch.testing.assert_close(
        q_yaw[..., 1], torch.tensor([0.0]), atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(
        q_yaw[..., 2], torch.tensor([0.0]), atol=1e-6, rtol=1e-6
    )

  def test_yaw_quat_batch(self):
    """Batch yaw extraction."""
    q_batch = torch.tensor([
        [1.0, 0.0, 0.0, 0.0],  # identity
        [0.70710678, 0.0, 0.0, 0.70710678],  # 90° Z
    ])
    q_yaw = pg_math.yaw_quat(q_batch)
    # Identity yaw is identity
    torch.testing.assert_close(
        q_yaw[0], torch.tensor([1.0, 0.0, 0.0, 0.0]), atol=1e-6, rtol=1e-6
    )
    # 90° Z yaw is 90° Z
    torch.testing.assert_close(
        q_yaw[1],
        torch.tensor([0.70710678, 0.0, 0.0, 0.70710678]),
        atol=1e-5,
        rtol=1e-5,
    )

  def test_subtract_frame_transforms_identity(self):
    """When frame 1 is the origin, frame 2's world pose is returned."""
    t01 = torch.tensor([0.0, 0.0, 0.0])
    q01 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    t02 = torch.tensor([1.0, 2.0, 3.0])
    q02 = torch.tensor([0.70710678, 0.0, 0.0, 0.70710678])
    t12, q12 = pg_math.subtract_frame_transforms(t01, q01, t02, q02)
    torch.testing.assert_close(t12, t02, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(q12, q02, atol=1e-5, rtol=1e-5)

  def test_subtract_frame_transforms_same_frame(self):
    """When both frames are the same, result is identity transform."""
    t = torch.tensor([1.0, 2.0, 3.0])
    q = torch.tensor([0.5, 0.5, 0.5, 0.5])
    t12, q12 = pg_math.subtract_frame_transforms(t, q, t, q)
    torch.testing.assert_close(
        t12, torch.tensor([0.0, 0.0, 0.0]), atol=1e-5, rtol=1e-5
    )
    # q12 should be identity (up to sign)
    product = pg_math.quat_mul(q12, pg_math.quat_conjugate(q12))
    torch.testing.assert_close(
        product, torch.tensor([1.0, 0.0, 0.0, 0.0]), atol=1e-5, rtol=1e-5
    )

  def test_subtract_frame_transforms_known(self):
    """Known transform: frame 1 at origin facing +Z yaw 90°, frame 2 at (1,0,0)."""
    t01 = torch.tensor([0.0, 0.0, 0.0])
    q01 = torch.tensor([0.70710678, 0.0, 0.0, 0.70710678])  # 90° Z
    t02 = torch.tensor([1.0, 0.0, 0.0])
    q02 = torch.tensor([1.0, 0.0, 0.0, 0.0])  # identity
    t12, _ = pg_math.subtract_frame_transforms(t01, q01, t02, q02)
    # In frame 1 (rotated 90° CCW around Z), world +x maps to local -y
    expected_t12 = torch.tensor([0.0, -1.0, 0.0])
    torch.testing.assert_close(t12, expected_t12, atol=1e-5, rtol=1e-5)

  def test_subtract_frame_transforms_batch(self):
    """Batch frame subtraction."""
    t01 = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    q01 = torch.tensor([
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ])
    t02 = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
    q02 = torch.tensor([
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ])
    t12, _ = pg_math.subtract_frame_transforms(t01, q01, t02, q02)
    expected_t = torch.tensor([[1.0, 2.0, 3.0], [1.0, 3.0, 4.0]])
    torch.testing.assert_close(t12, expected_t, atol=1e-5, rtol=1e-5)

  def test_sample_uniform_range_shape(self):
    """Output shape matches the requested size."""
    result = pg_math.sample_uniform_range(0.0, 1.0, (4, 3), device='cpu')
    self.assertEqual(result.shape, (4, 3))

  def test_sample_uniform_range_bounds(self):
    """All samples fall within [lower, upper)."""
    lower, upper = -2.0, 5.0
    result = pg_math.sample_uniform_range(lower, upper, (1000,), device='cpu')
    self.assertTrue(torch.all(result >= lower).item())
    self.assertTrue(torch.all(result < upper).item())

  def test_sample_uniform_range_tensor_bounds(self):
    """Per-dimension tensor bounds broadcast correctly."""
    lower = torch.tensor([0.0, 10.0, -5.0])
    upper = torch.tensor([1.0, 20.0, 5.0])
    result = pg_math.sample_uniform_range(lower, upper, (500, 3), device='cpu')
    self.assertEqual(result.shape, (500, 3))
    self.assertTrue(torch.all(result[:, 0] >= 0.0).item())
    self.assertTrue(torch.all(result[:, 0] < 1.0).item())
    self.assertTrue(torch.all(result[:, 1] >= 10.0).item())
    self.assertTrue(torch.all(result[:, 1] < 20.0).item())
    self.assertTrue(torch.all(result[:, 2] >= -5.0).item())
    self.assertTrue(torch.all(result[:, 2] < 5.0).item())

  def test_sample_uniform_range_int_size(self):
    """Int size is treated as (size,)."""
    result = pg_math.sample_uniform_range(0.0, 1.0, 10, device='cpu')
    self.assertEqual(result.shape, (10,))

  def test_sigmoids(self):
    """Test sigmoid functions (gaussian, quadratic, linear)."""
    x = torch.tensor([0.0, 0.5, 1.0])

    # Gaussian sigmoid: value at 0 is 1.0, value at 1.0 matches value_at_1
    val_g = pg_math.sigmoids(x, value_at_1=0.1, sigmoid='gaussian')
    torch.testing.assert_close(val_g[0], torch.tensor(1.0))
    torch.testing.assert_close(val_g[2], torch.tensor(0.1))

    # Quadratic sigmoid
    val_q = pg_math.sigmoids(x, value_at_1=0.1, sigmoid='quadratic')
    torch.testing.assert_close(val_q[0], torch.tensor(1.0))
    torch.testing.assert_close(val_q[2], torch.tensor(0.1))

    # Linear sigmoid
    val_l = pg_math.sigmoids(x, value_at_1=0.1, sigmoid='linear')
    torch.testing.assert_close(val_l[0], torch.tensor(1.0))
    torch.testing.assert_close(val_l[2], torch.tensor(0.1))

    # Quadratic and linear are zero beyond their support, preserving dtype.
    x_far = torch.tensor([10.0], dtype=torch.float64)
    for sigmoid in ('quadratic', 'linear'):
      val = pg_math.sigmoids(x_far, value_at_1=0.1, sigmoid=sigmoid)
      self.assertEqual(val.dtype, torch.float64)
      torch.testing.assert_close(val, torch.zeros(1, dtype=torch.float64))

  def test_tolerance(self):
    """Test tolerance computation for values in/out of bounds."""
    # Values inside bounds return 1.0
    x_in = torch.tensor([0.5])
    res_in = pg_math.tolerance(x_in, bounds=(0.0, 1.0))
    torch.testing.assert_close(res_in, torch.tensor([1.0]))

    # Zero margin outside bounds returns 0.0 and preserves dtype.
    x_zero = torch.tensor([-0.5, 0.5, 1.5], dtype=torch.float64)
    res_zero = pg_math.tolerance(x_zero, bounds=(0.0, 1.0), margin=0.0)
    self.assertEqual(res_zero.dtype, torch.float64)
    torch.testing.assert_close(
        res_zero, torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    )

    # Values at lower - margin and upper + margin match value_at_margin.
    x_margin = torch.tensor([-1.0, 2.0])
    for sigmoid in ('gaussian', 'quadratic', 'linear'):
      res_margin = pg_math.tolerance(
          x_margin,
          bounds=(0.0, 1.0),
          margin=1.0,
          sigmoid=sigmoid,
          value_at_margin=0.1,
      )
      torch.testing.assert_close(res_margin, torch.tensor([0.1, 0.1]))


def _rand_quat(n: int) -> torch.Tensor:
  q = torch.randn(n, 4, device='cuda')
  return q / torch.linalg.norm(q, dim=-1, keepdim=True)


_N = 256
_CASES: dict[
    str, Callable[[], tuple[Callable[..., object], tuple[torch.Tensor, ...]]]
] = {
    'quat_mul': lambda: (
        pg_math.quat_mul,
        (_rand_quat(_N), _rand_quat(_N)),
    ),
    'quat_rotate': lambda: (
        pg_math.quat_rotate,
        (_rand_quat(_N), torch.randn(_N, 3, device='cuda')),
    ),
    'quat_rotate_inverse': lambda: (
        pg_math.quat_rotate_inverse,
        (_rand_quat(_N), torch.randn(_N, 3, device='cuda')),
    ),
    'quat_conjugate': lambda: (pg_math.quat_conjugate, (_rand_quat(_N),)),
    'quat_inv': lambda: (pg_math.quat_inv, (_rand_quat(_N),)),
    'quat_slerp': lambda: (
        pg_math.quat_slerp,
        (_rand_quat(_N), _rand_quat(_N), torch.rand(_N, device='cuda')),
    ),
    'axis_angle_from_quat': lambda: (
        pg_math.axis_angle_from_quat,
        (_rand_quat(_N),),
    ),
    'axis_angle_to_quat': lambda: (
        pg_math.axis_angle_to_quat,
        (
            torch.nn.functional.normalize(
                torch.randn(_N, 3, device='cuda'), dim=-1
            ),
            torch.randn(_N, device='cuda'),
        ),
    ),
    'quat_box_minus': lambda: (
        pg_math.quat_box_minus,
        (_rand_quat(_N), _rand_quat(_N)),
    ),
    'quat_error_magnitude': lambda: (
        pg_math.quat_error_magnitude,
        (_rand_quat(_N), _rand_quat(_N)),
    ),
    'quat_error_magnitude2': lambda: (
        pg_math.quat_error_magnitude2,
        (_rand_quat(_N), _rand_quat(_N)),
    ),
    'quat_error_magnitude2_smooth_eps': lambda: (
        lambda q1, q2: pg_math.quat_error_magnitude2(q1, q2, eps=1e-12),
        (_rand_quat(_N), _rand_quat(_N)),
    ),
    'yaw_from_quat': lambda: (pg_math.yaw_from_quat, (_rand_quat(_N),)),
    'yaw_quat': lambda: (pg_math.yaw_quat, (_rand_quat(_N),)),
    'subtract_frame_transforms': lambda: (
        pg_math.subtract_frame_transforms,
        (
            torch.randn(_N, 3, device='cuda'),
            _rand_quat(_N),
            torch.randn(_N, 3, device='cuda'),
            _rand_quat(_N),
        ),
    ),
    'quat_from_euler_xyz': lambda: (
        pg_math.quat_from_euler_xyz,
        tuple(torch.randn(3, _N, device='cuda')),
    ),
    'quat_from_euler_extrinsic_zyx': lambda: (
        pg_math.quat_from_euler_extrinsic_zyx,
        tuple(torch.randn(3, _N, device='cuda')),
    ),
    'sigmoids_gaussian': lambda: (
        lambda x: pg_math.sigmoids(x, 0.1, 'gaussian'),
        (torch.randn(_N, device='cuda').abs(),),
    ),
    'sigmoids_quadratic': lambda: (
        lambda x: pg_math.sigmoids(x, 0.1, 'quadratic'),
        (torch.randn(_N, device='cuda').abs(),),
    ),
    'sigmoids_linear': lambda: (
        lambda x: pg_math.sigmoids(x, 0.1, 'linear'),
        (torch.randn(_N, device='cuda').abs(),),
    ),
    'tolerance_zero_margin': lambda: (
        lambda x: pg_math.tolerance(x, (0.0, 0.5), 0.0, 'gaussian', 0.1),
        (torch.randn(_N, device='cuda'),),
    ),
    'tolerance_gaussian': lambda: (
        lambda x: pg_math.tolerance(x, (0.0, 0.5), 1.0, 'gaussian', 0.1),
        (torch.randn(_N, device='cuda'),),
    ),
    'tolerance_quadratic': lambda: (
        lambda x: pg_math.tolerance(x, (0.0, 0.5), 1.0, 'quadratic', 0.1),
        (torch.randn(_N, device='cuda'),),
    ),
    'tolerance_linear': lambda: (
        lambda x: pg_math.tolerance(x, (0.0, 0.5), 1.0, 'linear', 0.1),
        (torch.randn(_N, device='cuda'),),
    ),
    'quat_to_matrix': lambda: (pg_math.quat_to_matrix, (_rand_quat(_N),)),
    'rotation_6d_to_matrix': lambda: (
        pg_math.rotation_6d_to_matrix,
        (torch.randn(_N, 6, device='cuda'),),
    ),
    'rot_matrix_to_6d': lambda: (
        lambda r: pg_math.rot_matrix_to_6d(r.transpose(-1, -2)),
        (pg_math.quat_to_matrix(_rand_quat(_N)),),
    ),
    'matrix_to_quat': lambda: (
        pg_math.matrix_to_quat,
        (pg_math.quat_to_matrix(_rand_quat(_N)),),
    ),
}


def _bound_pair() -> tuple[torch.Tensor, torch.Tensor]:
  return (
      torch.tensor([-2.0, -1.0, 0.0], device='cuda'),
      torch.tensor([1.0, 2.0, 3.0], device='cuda'),
  )


_RNG_CASES: dict[
    str, Callable[[], tuple[Callable[[], torch.Tensor], tuple[int, ...]]]
] = {
    'sample_uniform': lambda: (
        lambda: pg_math.sample_uniform(_N, -2.0, 3.0, torch.device('cuda')),
        (_N,),
    ),
    'sample_uniform_3d': lambda: (
        lambda bounds=_bound_pair(): pg_math.sample_uniform_3d(
            _N, bounds[0], bounds[1], torch.device('cuda')
        ),
        (_N, 3),
    ),
    'sample_uniform_range': lambda: (
        lambda bounds=_bound_pair(): pg_math.sample_uniform_range(
            bounds[0], bounds[1], (_N, 3), torch.device('cuda')
        ),
        (_N, 3),
    ),
}


class MathCudaGraphTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if not torch.cuda.is_available():
      self.skipTest('CUDA is not available')

  @parameterized.named_parameters((name, name) for name in _CASES)
  def test_cuda_graph_capture(self, name: str):
    fn, args = _CASES[name]()
    _, replay_args = _CASES[name]()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    # Any host-device sync in fn raises; H2D copies of unpinned CPU tensors
    # fail graph capture.
    torch.cuda.set_sync_debug_mode('error')
    try:
      with torch.cuda.stream(stream):
        for _ in range(3):
          fn(*args)  # Warm up TorchScript profiling outside capture.
        with torch.cuda.graph(graph, stream=stream):
          captured = fn(*args)
      torch.cuda.current_stream().wait_stream(stream)
    finally:
      torch.cuda.set_sync_debug_mode('default')
    for arg, new_arg in zip(args, replay_args):
      arg.copy_(new_arg)
    graph.replay()
    expected = fn(*replay_args)
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, expected)

  @parameterized.named_parameters((name, name) for name in _RNG_CASES)
  def test_cuda_graph_capture_rng(self, name: str):
    fn, expected_shape = _RNG_CASES[name]()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
      torch.cuda.set_sync_debug_mode('error')
      try:
        for _ in range(3):
          fn()
      finally:
        torch.cuda.set_sync_debug_mode('default')
      # CUDAGeneratorCaptureState::initialize syncs the default stream once
      # when registering extragraph Philox state on a new CUDAGraph.
      with torch.cuda.graph(graph, stream=stream):
        captured = fn()
    torch.cuda.current_stream().wait_stream(stream)
    captured.zero_()
    graph.replay()
    first = captured.clone()
    graph.replay()
    torch.cuda.synchronize()
    self.assertEqual(tuple(captured.shape), expected_shape)
    self.assertTrue(torch.all((captured >= -2.0) & (captured < 3.0)).item())
    self.assertGreater(captured.abs().sum().item(), 0.0)
    self.assertFalse(torch.equal(first, captured))

  def test_all_public_functions_covered(self):
    public_fns = {
        name
        for name, obj in vars(pg_math).items()
        if not name.startswith('_') and callable(obj)
    }
    covered = (
        set(_CASES)
        | set(_RNG_CASES)
        | {
            k.split('_')[0]
            for k in _CASES
            if k.startswith(('sigmoids_', 'tolerance_'))
        }
    )
    self.assertEmpty(public_fns - covered)


if __name__ == '__main__':
  absltest.main()
