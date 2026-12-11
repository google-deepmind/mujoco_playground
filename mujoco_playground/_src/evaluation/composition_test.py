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

from unittest import mock

from absl.testing import absltest
import mujoco
from mujoco_playground._src.evaluation import composition
from reaf.simulation.torch import flat_scene


def _scene_config() -> tuple[flat_scene.Environment, str]:
  return (
      flat_scene.Environment(
          base_scene=mujoco.MjSpec(),
          sim=flat_scene.Sim(nworld=1, xpu_device="cpu", impl="cpp"),
      ),
      "scene_payload",
  )


class ComposeTest(absltest.TestCase):

  def test_runs_scene_embodiments_then_task(self) -> None:
    calls: list[str] = []

    def embodiment(name: str) -> composition.EmbodimentFn[str]:
      def attach(
          env_config: flat_scene.Environment,
      ) -> tuple[flat_scene.Environment, str]:
        calls.append(name)
        assert isinstance(env_config.base_scene, mujoco.MjSpec)
        env_config.base_scene.worldbody.add_body(name=name)
        return env_config, name

      return attach

    final_config = _scene_config()[0]

    def task(
        env_config: flat_scene.Environment,
        scene_info: str,
        robots: tuple[str, ...],
    ) -> flat_scene.Environment:
      calls.append(f"task:{scene_info}:{','.join(robots)}")
      assert isinstance(env_config.base_scene, mujoco.MjSpec)
      self.assertIsNotNone(env_config.base_scene.body("first"))
      self.assertIsNotNone(env_config.base_scene.body("second"))
      return final_config

    result = composition.compose(
        _scene_config, [embodiment("first"), embodiment("second")], task
    )
    self.assertIs(result, final_config)
    self.assertEqual(
        calls, ["first", "second", "task:scene_payload:first,second"]
    )

  def test_rejects_non_mjspec_base_scene(self) -> None:
    def bad_scene() -> tuple[flat_scene.Environment, str]:
      env_config, payload = _scene_config()
      env_config.base_scene = "scene.xml"  # pyrefly: ignore[bad-assignment]
      return env_config, payload

    embodiment = mock.Mock()
    task = mock.Mock()
    with self.assertRaisesRegex(ValueError, "MjSpec"):
      composition.compose(bad_scene, [embodiment], task)
    embodiment.assert_not_called()
    task.assert_not_called()


if __name__ == "__main__":
  absltest.main()
