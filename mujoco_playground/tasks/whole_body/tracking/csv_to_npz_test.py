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

"""Tests for the CSV to NPZ motion converter."""

import os
import tempfile

from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from mujoco_playground.robots.g1.sim import device as g1_device
from mujoco_playground.tasks.whole_body.tracking import csv_to_npz
import numpy as np
from scipy.spatial import transform


class CsvToNpzTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls) -> None:
    super().setUpClass()
    flags.FLAGS.mark_as_parsed()

  def test_body_velocities_are_in_world_frame(self) -> None:
    """A rigid spin about a fixed world axis has a known velocity everywhere."""
    lin_vel = np.array([0.4, -0.2, 0.1])
    ang_vel = np.array([1.0, -0.5, 0.7])
    t = np.arange(31)[:, None] / 30.0
    initial_rot = transform.Rotation.from_euler("ZYX", [2.0, 0.3, -0.4])
    rot = transform.Rotation.from_rotvec(ang_vel * t) * initial_rot
    motion = np.hstack([
        np.array([0.0, 0.0, 0.8]) + lin_vel * t,
        rot.as_quat(),
        np.zeros((len(t), g1_device.NUM_JOINTS)),
    ])
    tmpdir = self.enterContext(tempfile.TemporaryDirectory())
    input_csv = os.path.join(tmpdir, "motion.csv")
    output_npz = os.path.join(tmpdir, "motion.npz")
    np.savetxt(input_csv, motion, delimiter=",")

    with flagsaver.flagsaver(input_csv=input_csv, output_npz=output_npz):
      csv_to_npz.main([])

    with np.load(output_npz) as data:
      body_pos = data["body_pos_w"]
      body_lin_vel = data["body_lin_vel_w"]
      body_ang_vel = data["body_ang_vel_w"]
    np.testing.assert_allclose(
        body_ang_vel, np.broadcast_to(ang_vel, body_ang_vel.shape), atol=1e-6
    )
    np.testing.assert_allclose(
        body_lin_vel,
        lin_vel + np.cross(ang_vel, body_pos - body_pos[:, :1]),
        atol=1e-6,
    )


if __name__ == "__main__":
  # The path flags are required, but the test sets them itself.
  flags.FLAGS.set_default("input_csv", "")
  flags.FLAGS.set_default("output_npz", "")
  absltest.main()
