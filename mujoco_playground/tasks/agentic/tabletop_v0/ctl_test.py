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

"""Tests for the tabletop_v0 bridge CLI client."""

from unittest import mock

from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from mujoco_playground.tasks.agentic.tabletop_v0 import ctl


class CtlMainTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls) -> None:
    super().setUpClass()
    flags.FLAGS.mark_as_parsed()

  def test_move_until_contact_with_explicit_speed(self) -> None:
    recorded: dict[str, object] = {}

    class _FakeRobot:

      def __init__(self, url: str, bridge_dir: str):
        del url, bridge_dir

      def move_until_contact(self, **kwargs):
        recorded.update(kwargs)
        return {"ok": True, **kwargs}

    with (
        mock.patch.object(ctl, "Robot", _FakeRobot),
        mock.patch("builtins.print"),
        flagsaver.flagsaver(speed=0.05, dz=-0.04, dx=0.01),
    ):
      ctl.main(["ctl", "move_until_contact"])

    self.assertEqual(recorded["speed"], 0.05)
    self.assertEqual(recorded["dz"], -0.04)
    self.assertEqual(recorded["dx"], 0.01)

  def test_move_until_contact_default_speed(self) -> None:
    recorded: dict[str, object] = {}

    class _FakeRobot:

      def __init__(self, url: str, bridge_dir: str):
        del url, bridge_dir

      def move_until_contact(self, **kwargs):
        recorded.update(kwargs)
        return {"ok": True, **kwargs}

    with (
        mock.patch.object(ctl, "Robot", _FakeRobot),
        mock.patch("builtins.print"),
        flagsaver.flagsaver(speed=None),
    ):
      ctl.main(["ctl", "move_until_contact"])

    self.assertEqual(recorded["speed"], 0.03)
    self.assertEqual(recorded["dz"], -0.06)


if __name__ == "__main__":
  absltest.main()
