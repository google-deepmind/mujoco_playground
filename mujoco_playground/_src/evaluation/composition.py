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

"""Scene, embodiment, and task composition contract for evaluation environments.

Environments are assembled in three stages:

    env_config = composition.compose(scene_fn, [embodiment_fn, ...], task_fn)

A `SceneFn[S]` builds the robot-free world and returns `(env_config, scene)`.
Each `EmbodimentFn[E]` attaches a robot and returns `(env_config, robot)`.
The `TaskFn[S, E]` runs last over `(env_config, scene, robots)` to add
scene-specific and robot-specific task logic, metrics, and episode length.
"""

from collections.abc import Callable
from collections.abc import Sequence
from typing import TypeVar

import mujoco
from reaf.simulation.torch import flat_scene

S = TypeVar("S")
E = TypeVar("E")

# Returns the robot-free world config and typed scene payload `S`.
SceneFn = Callable[[], tuple[flat_scene.Environment, S]]
# Attaches an embodiment (one or more robots) to a config and returns `(config, E)`.
EmbodimentFn = Callable[
    [flat_scene.Environment], tuple[flat_scene.Environment, E]
]
# Joins the robot-populated config with `S` and `tuple[E, ...]`.
TaskFn = Callable[
    [flat_scene.Environment, S, tuple[E, ...]], flat_scene.Environment
]


def compose(
    scene_fn: SceneFn[S],
    embodiment_fns: Sequence[EmbodimentFn[E]],
    task_fn: TaskFn[S, E],
) -> flat_scene.Environment:
  """Builds a complete environment config from scene, embodiments, and task."""
  env_config, scene = scene_fn()
  if not isinstance(env_config.base_scene, mujoco.MjSpec):
    raise ValueError(
        "base_scene must be an MjSpec, got"
        f" {type(env_config.base_scene).__name__}."
    )
  embodiments: list[E] = []
  for embodiment_fn in embodiment_fns:
    env_config, embodiment = embodiment_fn(env_config)
    embodiments.append(embodiment)
  env_config = task_fn(env_config, scene, tuple(embodiments))
  return env_config
