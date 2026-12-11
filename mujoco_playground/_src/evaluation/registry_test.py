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
import types
from unittest import mock

from absl.testing import absltest
from mujoco_playground import evaluation
from mujoco_playground._src.evaluation import registry
from mujoco_playground.evaluation import registry as eval_registry


class RegistryTest(absltest.TestCase):

  def test_register_lookup_and_duplicates(self) -> None:
    custom = evaluation.EvalSpec(
        id="custom/task", config_fn=mock.Mock(), description="Custom."
    )
    reg = eval_registry.EvalRegistry([custom])
    self.assertEqual(reg.list_ids(), ["custom/task"])
    self.assertIs(reg.eval_spec("custom/task"), custom)

    with self.assertRaisesRegex(ValueError, "already registered"):
      reg.register(evaluation.EvalSpec(id="custom/task", config_fn=mock.Mock()))
    with self.assertRaisesRegex(KeyError, "Unknown eval id"):
      reg.eval_spec("missing")

  def test_registries_are_isolated_from_default_global(self) -> None:
    local = eval_registry.EvalRegistry(
        [evaluation.EvalSpec(id="isolated/task", config_fn=mock.Mock())]
    )
    self.assertEqual(local.list_ids(), ["isolated/task"])
    self.assertNotIn("isolated/task", eval_registry.list_ids())

  def test_load_resolves_default_and_module_attr(self) -> None:
    self.assertIs(eval_registry.load(""), eval_registry.registry)

    default_reg = eval_registry.EvalRegistry()
    custom_reg = eval_registry.EvalRegistry()
    fake_mod = types.ModuleType("pkg.evals")
    fake_mod.REGISTRY = default_reg  # pyrefly: ignore[missing-attribute]
    fake_mod.OTHER = custom_reg  # pyrefly: ignore[missing-attribute]
    fake_mod.NOT_A_REG = 123  # pyrefly: ignore[missing-attribute]

    with mock.patch.object(
        registry.importlib, "import_module", return_value=fake_mod
    ) as import_mock:
      self.assertIs(eval_registry.load("pkg.evals"), default_reg)
      self.assertIs(eval_registry.load("pkg.evals:OTHER"), custom_reg)
      with self.assertRaisesRegex(ValueError, "must be an EvalRegistry"):
        eval_registry.load("pkg.evals:NOT_A_REG")
      with self.assertRaises(AttributeError):
        eval_registry.load("pkg.evals:MISSING")
    self.assertEqual(
        import_mock.call_args_list,
        [mock.call("pkg.evals")] * 4,
    )


if __name__ == "__main__":
  absltest.main()
