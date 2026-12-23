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
"""Evaluation registry for deformable box taping with dual YAM arms."""

from collections.abc import Sequence
import functools
from typing import Unpack

from mujoco_playground import evaluation
from mujoco_playground.evaluation import registry as eval_registry
from mujoco_playground.robots.yam.sim import constant as yam_sim
from mujoco_playground.tasks.evaluation.mujoco.box_taping import config as cfg_mod
from mujoco_playground.tasks.evaluation.mujoco.box_taping import scene as scene_lib
from mujoco_playground.tasks.evaluation.mujoco.box_taping import task as task_lib
from mujoco_playground.tasks.evaluation.mujoco.box_taping import yam as yam_embodiment
from reaf.simulation.torch import flat_scene

ROBOTS: tuple[str, ...] = ("dual_yam",)

_DESCRIPTIONS: dict[cfg_mod.DifficultyPreset, str] = {
    "easy": (
        "seal an empty hollow 20x18x14 cm cardboard box with a full H-tape"
        " closure using three pre-loaded single-strip dispensers, then finish"
        " hands-off with all three dispensers reholstered."
    ),
    "hard": (
        "seal an overstuffed 20x18x14 cm cardboard box with all four flaps"
        " open around a compressible foam insert, keeping the payload inside"
        " with a full H-tape closure and all three dispensers reholstered."
    ),
}


def eval_id(preset: cfg_mod.DifficultyPreset, robot: str = "dual_yam") -> str:
  """Returns the canonical eval id for `(preset, robot)`."""
  return f"box_taping/{preset}/{robot}"


def _yam_embodiment(
    name: str,
    *,
    frame: str,
    pos: Sequence[float] = (0.0, 0.0, 0.0),
    include_cameras: bool = True,
    image_size: tuple[int, int] = scene_lib.IMAGE_SIZE,
    camera_rate_hz: float = scene_lib.CAMERA_RATE_HZ,
) -> evaluation.EmbodimentFn[task_lib.BoxTapingRobot]:
  """Returns an `EmbodimentFn` attaching one YAM arm (on a riser) onto `frame`."""

  def _attach(
      env_config: flat_scene.Environment,
  ) -> tuple[flat_scene.Environment, task_lib.BoxTapingRobot]:
    prefix = yam_embodiment.attach(
        env_config,
        name=name,
        frame=frame,
        pos=pos,
        image_size=image_size if include_cameras else None,
        render_rate_hz=camera_rate_hz,
    )
    return env_config, task_lib.BoxTapingRobot(
        name=name,
        root_bodies=(f"{prefix}{yam_sim.BASE_BODY}",),
        grasp_sites=(f"{prefix}{yam_sim.EE_SITE_NAME}",),
    )

  return _attach


def make_eval(
    preset: cfg_mod.DifficultyPreset = "easy",
    robot: str = "dual_yam",
    *,
    fixture: cfg_mod.FixtureSpec | None = None,
    image_size: tuple[int, int] = scene_lib.IMAGE_SIZE,
    camera_rate_hz: float = scene_lib.CAMERA_RATE_HZ,
    include_cameras: bool = True,
    include_home_key: bool = True,
    episode_length_secs: float | None = None,
    embodiments: (
        Sequence[evaluation.EmbodimentFn[task_lib.BoxTapingRobot]] | None
    ) = None,
    **overrides: Unpack[cfg_mod.BoxTapingEvalOverrides],
) -> flat_scene.Environment:
  """Builds a composed `flat_scene.Environment` config for `(preset, robot)`."""
  if embodiments is None:
    if robot != "dual_yam":
      raise KeyError(f"Unknown robot {robot!r}; expected one of {ROBOTS!r}.")
    attached: Sequence[evaluation.EmbodimentFn[task_lib.BoxTapingRobot]] = (
        _yam_embodiment(
            "left",
            frame=scene_lib.BENCH_SLOT,
            pos=yam_embodiment.LEFT_OFFSET,
            include_cameras=include_cameras,
            image_size=image_size,
            camera_rate_hz=camera_rate_hz,
        ),
        _yam_embodiment(
            "right",
            frame=scene_lib.BENCH_SLOT,
            pos=yam_embodiment.RIGHT_OFFSET,
            include_cameras=include_cameras,
            image_size=image_size,
            camera_rate_hz=camera_rate_hz,
        ),
    )
  else:
    attached = embodiments
  scene_fn = scene_lib.box_taping_scene(
      preset,
      fixture=fixture,
      image_size=image_size,
      camera_rate_hz=camera_rate_hz,
      include_cameras=include_cameras,
      include_home_key=include_home_key,
      **overrides,
  )
  return evaluation.compose(
      scene_fn,
      attached,
      task_lib.BoxTapingTask(episode_length_secs=episode_length_secs),
  )


def eval_specs(
    *, theme: cfg_mod.VisualTheme = "default"
) -> list[evaluation.EvalSpec]:
  """Returns eval specs for every `(preset, robot)` pair."""
  return [
      evaluation.EvalSpec(
          id=eval_id(preset, robot),
          config_fn=functools.partial(make_eval, preset, robot, theme=theme),
          description=f"{robot}: {_DESCRIPTIONS[preset]}",
      )
      for preset in cfg_mod.ALL_PRESETS
      for robot in ROBOTS
  ]


REGISTRY = eval_registry.EvalRegistry(eval_specs())
HOLIDAY_REGISTRY = eval_registry.EvalRegistry(eval_specs(theme="holiday"))
