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

"""Evaluation registry for relief block carving with a Franka FR3 arm.

Assembles a robot-free carving workbench, a Franka FR3 gouge embodiment, and
the `PrintmakingTask` grading and camera configuration using only public
`mujoco_playground` and `reaf.simulation.torch` facades. Exposes `REGISTRY` so
the suite runs on CPU MuJoCo (`impl="cpp"`, `nworld=1`).
"""

from __future__ import annotations

from collections.abc import Sequence
import functools

from mujoco_playground import evaluation
from mujoco_playground.evaluation import registry as eval_registry
from mujoco_playground.tasks.evaluation.mujoco.printmaking import config
from mujoco_playground.tasks.evaluation.mujoco.printmaking import fr3
from mujoco_playground.tasks.evaluation.mujoco.printmaking import scene as scene_mod
from mujoco_playground.tasks.evaluation.mujoco.printmaking import targets
from mujoco_playground.tasks.evaluation.mujoco.printmaking import task as task_mod
from reaf.simulation.torch import flat_scene

DEFAULT_SUBSTRATE_NAME = task_mod.DEFAULT_SUBSTRATE_NAME
SUBSTRATE_NAMES: tuple[str, ...] = (
    'hinodewashi_hankeshikun_stained',
    'essdee_softcut_stained',
    'essdee_traditional_lino',
)
ROBOTS: tuple[str, ...] = ('fr3',)


def eval_id(
    target_name: str,
    robot: str = 'fr3',
    substrate_name: str = DEFAULT_SUBSTRATE_NAME,
) -> str:
  """Returns the canonical eval ID for `(substrate, target, robot)`."""
  if substrate_name == DEFAULT_SUBSTRATE_NAME:
    return f'printmaking/{target_name}/{robot}'
  short_sub = substrate_name.removeprefix('essdee_')
  return f'printmaking/{short_sub}/{target_name}/{robot}'


def fr3_embodiment(
    *,
    gouge: config.GougeSpec,
    name: str = 'arm',
    frame: str | None = scene_mod.BENCH_SLOT,
    arm_kp: Sequence[float] = config.DEFAULT_ARM_KP,
    arm_kv: Sequence[float] = config.DEFAULT_ARM_KV,
    home_qpos: Sequence[float] = fr3.FR3_READY_QPOS,
    tcp_offset_tool_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    include_wrist_cam: bool = True,
) -> evaluation.EmbodimentFn[task_mod.PrintmakingRobot]:
  """Returns an `EmbodimentFn` attaching Franka FR3 + keyed gouge collet."""

  def _attach(
      env_config: flat_scene.Environment,
  ) -> tuple[flat_scene.Environment, task_mod.PrintmakingRobot]:
    prefix = fr3.attach(
        env_config,
        gouge=gouge,
        name=name,
        frame=frame,
        arm_kp=arm_kp,
        arm_kv=arm_kv,
        home_qpos=home_qpos,
        tcp_offset_tool_m=tcp_offset_tool_m,
        include_wrist_cam=include_wrist_cam,
    )
    cams = (f'{prefix}{fr3.WRIST_CAM}',) if include_wrist_cam else ()
    return env_config, task_mod.PrintmakingRobot(
        name=name,
        tool_body=f'{prefix}{fr3.TOOL_BODY}',
        tip_site=f'{prefix}{fr3.TIP_SITE}',
        cameras=cams,
    )

  return _attach


def make_eval(
    target_name: str = 'straight_line',
    robot: str = 'fr3',
    substrate_name: str = DEFAULT_SUBSTRATE_NAME,
    *,
    include_cameras: bool = True,
    image_size: tuple[int, int] = task_mod.DEFAULT_IMAGE_SIZE,
    render_rate_hz: float | None = task_mod.DEFAULT_CAMERA_RATE_HZ,
    include_dense_reward: bool = True,
    terminate_on_failure: bool = True,
    seed: int = 0,
    embodiments: (
        Sequence[evaluation.EmbodimentFn[task_mod.PrintmakingRobot]] | None
    ) = None,
) -> flat_scene.Environment:
  """Builds a composed `flat_scene.Environment` config for a carving eval."""
  if embodiments is None and robot != 'fr3':
    raise KeyError(f'Unknown robot {robot!r}; expected one of {ROBOTS!r}.')
  target_spec = targets.get_target(target_name)
  cfg = config.make_config(substrate_name, target_spec.default_gouge)
  if embodiments is None:
    attached: Sequence[evaluation.EmbodimentFn[task_mod.PrintmakingRobot]] = (
        fr3_embodiment(
            gouge=cfg.gouge,
            arm_kp=cfg.arm_kp,
            arm_kv=cfg.arm_kv,
            tcp_offset_tool_m=cfg.tcp_offset_tool_m,
        ),
    )
  else:
    attached = embodiments
  scene_fn = task_mod.printmaking_scene(
      target_name=target_name,
      carving_config=cfg,
  )
  return evaluation.compose(
      scene_fn,
      attached,
      task_mod.PrintmakingTask(
          include_cameras=include_cameras,
          image_size=image_size,
          render_rate_hz=render_rate_hz,
          include_dense_reward=include_dense_reward,
          terminate_on_failure=terminate_on_failure,
          seed=seed,
      ),
  )


def eval_specs() -> list[evaluation.EvalSpec]:
  """Returns `EvalSpec` entries for registered `(substrate, target, robot)`s."""
  result: list[evaluation.EvalSpec] = []
  for substrate_name in SUBSTRATE_NAMES:
    for target_name, target_spec in targets.TARGETS.items():
      for robot in ROBOTS:
        result.append(
            evaluation.EvalSpec(
                id=eval_id(target_name, robot, substrate_name),
                config_fn=functools.partial(
                    make_eval,
                    target_name,
                    robot,
                    substrate_name,
                ),
                description=(
                    f'{robot} ({substrate_name}, {target_spec.default_gouge}):'
                    f' {target_spec.description} The `target_print_rgb`'
                    ' observation shows the desired drawing in block'
                    ' orientation (white = carve to print un-inked, dark ='
                    ' keep proud); it is also transferred onto the uncarved'
                    ' block surface as a guide.'
                ),
            )
        )
  return result


# TODO(b/601586746): Aggregate all tasks/evaluation/mujoco/* suites
# (box_taping, printmaking, etc.) into a lazy top-level registry.
REGISTRY = eval_registry.EvalRegistry(eval_specs())
