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
"""Evaluation spec registry."""

from collections.abc import Iterable
import importlib
import threading

from mujoco_playground._src.evaluation import evaluation


class EvalRegistry:
  """Thread-safe registry mapping eval ids to `EvalSpec` instances."""

  def __init__(self, specs: Iterable[evaluation.EvalSpec] = ()) -> None:
    self._lock = threading.RLock()
    self._specs: dict[str, evaluation.EvalSpec] = {}
    for entry in specs:
      self.register(entry)

  def register(self, entry: evaluation.EvalSpec) -> None:
    """Registers an `EvalSpec`."""
    with self._lock:
      if entry.id in self._specs:
        raise ValueError(f"EvalSpec {entry.id!r} is already registered.")
      self._specs[entry.id] = entry

  def eval_spec(self, eval_id: str) -> evaluation.EvalSpec:
    """Returns the `EvalSpec` registered under `eval_id`."""
    with self._lock:
      if eval_id not in self._specs:
        raise KeyError(
            f"Unknown eval id: {eval_id!r}. Registered: {sorted(self._specs)}"
        )
      return self._specs[eval_id]

  def list_ids(self) -> list[str]:
    """Returns sorted registered eval ids."""
    with self._lock:
      return sorted(self._specs)


# Default global registry and module-level convenience functions.
registry = EvalRegistry()
register = registry.register
eval_spec = registry.eval_spec
list_ids = registry.list_ids


def load(target: str = "") -> EvalRegistry:
  """Loads an `EvalRegistry` from `module[:attr]`, or returns the global one."""
  if not target:
    return registry
  module_name, _, attr = target.partition(":")
  attr_name = attr or "REGISTRY"
  module = importlib.import_module(module_name)
  reg = getattr(module, attr_name)
  if not isinstance(reg, EvalRegistry):
    raise ValueError(
        f"{module_name}:{attr_name} must be an EvalRegistry, got"
        f" {type(reg).__name__}."
    )
  return reg
