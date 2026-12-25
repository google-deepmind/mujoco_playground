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

"""CPU test for train.py execution."""

import os
import tempfile

from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from mujoco_playground._src.rl import env_registry
from mujoco_playground._src.rl.rsl_rl import checkpoint
from mujoco_playground.rl.rsl_rl import train


class CpuTrainTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls) -> None:
    super().setUpClass()
    flags.FLAGS.mark_as_parsed()

  def test_train_one_step_cpu_device(self) -> None:
    """Test train.py runs successfully when explicitly targeting CPU."""
    tmpdir = self.enterContext(tempfile.TemporaryDirectory())

    with flagsaver.flagsaver(
        env="CartpoleBalance",
        device="cpu",
        logdir=os.path.join(tmpdir, "logdir"),
        wp_kernel_cache_dir=os.path.join(tmpdir, "wp_kernel_cache"),
        overrides=(
            '{"max_iterations": 1, "nworld": 2, "num_steps_per_env": 2,'
            ' "algorithm.num_learning_epochs": 1,'
            ' "algorithm.num_mini_batches": 1, "actor.hidden_dims": [8],'
            ' "critic.hidden_dims": [8]}'
        ),
    ):
      train.main([])

  def test_resume_path_accepts_logdir_and_rejects_missing_path(self) -> None:
    tmpdir = self.enterContext(tempfile.TemporaryDirectory())
    logdir = os.path.join(tmpdir, "logdir")
    resumed_logdir = os.path.join(tmpdir, "resumed_logdir")

    with flagsaver.flagsaver(
        env="CartpoleBalance",
        device="cpu",
        logdir=logdir,
        wp_kernel_cache_dir=os.path.join(tmpdir, "wp_kernel_cache"),
        overrides=(
            '{"max_iterations": 2, "nworld": 2, "num_steps_per_env": 2,'
            ' "algorithm.num_learning_epochs": 1,'
            ' "algorithm.num_mini_batches": 1, "actor.hidden_dims": [8],'
            ' "critic.hidden_dims": [8]}'
        ),
    ):
      train.main([])
      latest = checkpoint.get_checkpoints(logdir)[0]
      self.assertEqual(latest.name, "model_1.pt")

      with flagsaver.flagsaver(resume_path=logdir, logdir=resumed_logdir):
        train.main([])
      latest = checkpoint.get_checkpoints(resumed_logdir)[0]
      self.assertEqual(latest.name, "model_2.pt")

      with flagsaver.flagsaver(resume_path=os.path.join(tmpdir, "model_9.pt")):
        with self.assertRaises(FileNotFoundError):
          train.main([])

  def test_update_from_dotted_keys_rejects_unknown_fields_with_hint(
      self,
  ) -> None:
    cfg = env_registry.get("CartpoleBalance").runner_cfg
    with self.assertRaisesRegex(
        KeyError, r"Unknown config field 'max_iteration'.*Did you mean:"
    ):
      train.update_from_dotted_keys(cfg, {"max_iteration": 5})

    with self.assertRaisesRegex(
        KeyError, r"Unknown config field 'learning_rat'.*Did you mean:"
    ):
      train.update_from_dotted_keys(cfg, {"algorithm.learning_rat": 1e-4})

    with self.assertRaisesRegex(
        KeyError, r"Unknown config field 'actr'.*Did you mean: 'actor'"
    ):
      train.update_from_dotted_keys(cfg, {"obs_groups.actr": ["policy"]})


if __name__ == "__main__":
  absltest.main()
