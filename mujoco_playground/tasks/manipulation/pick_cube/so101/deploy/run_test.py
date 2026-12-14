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

"""Tests the SO-101 pick-cube deploy script."""

import tempfile
from unittest import mock

from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
from mujoco_playground.tasks.manipulation.pick_cube.so101.deploy import run as deploy_run


class MainTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    flags.FLAGS.mark_as_parsed()
    log_dir = self.enterContext(tempfile.TemporaryDirectory())
    self.enterContext(flagsaver.flagsaver(mcap_log_dir=log_dir))

  def test_closes_the_env_when_the_policy_fails_to_load(self):
    env = mock.Mock()
    with (
        mock.patch.object(deploy_run, "create_env", return_value=env),
        mock.patch.object(
            deploy_run,
            "create_policy",
            side_effect=ValueError("bad checkpoint"),
        ),
    ):
      with self.assertRaisesRegex(ValueError, "bad checkpoint"):
        deploy_run.main([])
    env.close.assert_called_once()

  @parameterized.product(viewer=(True, False), error=(None, KeyboardInterrupt))
  def test_closes_the_logger_and_then_the_env(self, viewer, error):
    calls = mock.Mock()
    calls.launch.side_effect = error
    calls.Runloop.return_value.run.side_effect = error
    calls.logger.close.side_effect = OSError("disk full")
    with (
        flagsaver.flagsaver(viewer=viewer),
        mock.patch.object(deploy_run, "create_env", return_value=calls.env),
        mock.patch.object(deploy_run, "create_policy"),
        mock.patch.object(
            deploy_run, "create_logger", return_value=calls.logger
        ),
        mock.patch.object(deploy_run.deploy_viewer, "launch", calls.launch),
        mock.patch.object(deploy_run.runloop_lib, "Runloop", calls.Runloop),
    ):
      with self.assertRaisesRegex(BaseException, "disk full"):
        deploy_run.main([])

    run = ["launch"] if viewer else ["Runloop", "Runloop().run"]
    names = [name for name, _, _ in calls.mock_calls]
    self.assertEqual(names, [*run, "logger.close", "env.close"])
    self.assertEqual(calls.mock_calls[0].kwargs["loggers"], [calls.logger])


if __name__ == "__main__":
  absltest.main()
