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

"""Composable scene factory and task wrapper for relief block carving."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses

from mujoco_playground import evaluation
from mujoco_playground.tasks.evaluation.mujoco.printmaking import carving_device
from mujoco_playground.tasks.evaluation.mujoco.printmaking import carving_physics
from mujoco_playground.tasks.evaluation.mujoco.printmaking import config
from mujoco_playground.tasks.evaluation.mujoco.printmaking import scene as scene_mod
from mujoco_playground.tasks.evaluation.mujoco.printmaking import targets
from reaf.simulation import torch as reaf_sim
from reaf.simulation.torch import flat_scene
import torch

DEFAULT_IMAGE_SIZE: tuple[int, int] = (640, 480)
DEFAULT_CAMERA_RATE_HZ: float = 10.0
DEFAULT_CONTROL_TIMESTEP_S: float = 0.02
DEFAULT_SUBSTRATE_NAME = 'hinodewashi_hankeshikun_stained'
CARVING_DEVICE_NAME = carving_device.DEFAULT_CARVING_DEVICE_NAME


@dataclasses.dataclass(frozen=True)
class PrintmakingScene:
  """Scene payload passed from `printmaking_scene` to `PrintmakingTask`."""

  carving_config: config.CarvingConfig
  target: targets.CarvingTargetSpec
  scene_cameras: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class PrintmakingRobot:
  """Attached robot metadata required by `PrintmakingTask`."""

  name: str
  tool_body: str
  tip_site: str
  cameras: tuple[str, ...] = ()


def printmaking_scene(
    *,
    substrate_name: str = DEFAULT_SUBSTRATE_NAME,
    target_name: str = 'straight_line',
    carving_config: config.CarvingConfig | None = None,
) -> evaluation.SceneFn[PrintmakingScene]:
  """Returns a robot-free scene factory for the carving workbench and block."""
  target_spec = targets.get_target(target_name)
  cfg = (
      config.make_config(substrate_name, target_spec.default_gouge)
      if carving_config is None
      else carving_config
  )

  def _build() -> tuple[flat_scene.Environment, PrintmakingScene]:
    block = carving_physics.BlockState(cfg.substrate, cfg.tile_cells)
    arena = scene_mod.build_arena_spec(
        cfg,
        block,
        include_shaving_pool=True,
        include_camera_arm=False,
    )
    env_config = flat_scene.Environment(
        base_scene=arena,
        sim=flat_scene.Sim(
            nworld=1,
            xpu_device='cpu',
            impl='cpp',
            simulation_timestep=cfg.timestep_s,
            control_timestep=DEFAULT_CONTROL_TIMESTEP_S,
        ),
    )
    payload = PrintmakingScene(
        carving_config=cfg,
        target=target_spec,
        scene_cameras=('overhead', 'closeup_side'),
    )
    return env_config, payload

  return _build


def _read_feature(
    features: Mapping[str, torch.Tensor], *, key: str
) -> torch.Tensor:
  return features[key].reshape(-1).to(torch.float32)


def _excess_force_penalty(
    features: Mapping[str, torch.Tensor],
    *,
    key: str,
    soft_limit_n: float,
) -> torch.Tensor:
  force = features[key].reshape(-1).to(torch.float32)
  return torch.clamp_min((force - soft_limit_n) / max(soft_limit_n, 1e-6), 0.0)


def _terminate_on_flag(
    features: Mapping[str, torch.Tensor], *, key: str
) -> torch.Tensor:
  return torch.where(
      features[key].reshape(-1).to(torch.bool),
      int(reaf_sim.TerminationResult.TERMINATE),
      int(reaf_sim.TerminationResult.DO_NOT_TERMINATE),
  ).to(torch.int32)


def _add_carving_cameras(
    env_config: flat_scene.Environment,
    device_name: str,
    camera_specs: Sequence[tuple[str, str]],
    *,
    visual_bridge: carving_device.CarvingVisualBridge,
    image_size: tuple[int, int],
    render_rate_hz: float | None,
) -> None:
  """Registers `CarvingCameraDevice` and matching RGB observation groups."""
  if not camera_specs:
    return
  seen: set[str] = set()
  for _, out_name in camera_specs:
    if out_name in seen:
      raise ValueError(f'Duplicate camera output name {out_name!r}.')
    seen.add(out_name)
  width, height = image_size
  env_config.device_layer.devices[device_name] = flat_scene.Component(
      carving_device.CarvingCameraDevice,
      visual_bridge=visual_bridge,
      camera_configs=[
          {'camera_name': cam_name, 'output_name': out_name}
          for cam_name, out_name in camera_specs
      ],
      width=width,
      height=height,
      render_rate_hz=render_rate_hz,
  )
  for _, out_name in camera_specs:
    key = f'{out_name}_rgb'
    obs = flat_scene.Obs(key).configure(
        output_shape=(height, width, 3), dtype='uint8'
    )
    env_config.observation_adapter[key] = flat_scene.ObsGroup(terms={key: obs})


@dataclasses.dataclass(frozen=True)
class PrintmakingTask:
  """Task attaching `CarvingDevice`, target print, cameras, metrics, rewards."""

  include_cameras: bool = True
  image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE
  render_rate_hz: float | None = DEFAULT_CAMERA_RATE_HZ
  include_dense_reward: bool = True
  terminate_on_failure: bool = True
  seed: int = 0

  def __call__(
      self,
      env_config: flat_scene.Environment,
      scene_info: PrintmakingScene,
      robots: tuple[PrintmakingRobot, ...],
  ) -> flat_scene.Environment:
    if len(robots) != 1:
      raise ValueError(
          f'PrintmakingTask expects exactly 1 robot, got {len(robots)}.'
      )
    robot = robots[0]
    bridge = carving_device.CarvingVisualBridge()

    # Register `CarvingDevice` before cameras so `on_substep` and
    # `on_begin_stepping` update hfields and textures before rendering.
    env_config.device_layer.devices[CARVING_DEVICE_NAME] = flat_scene.Component(
        carving_device.CarvingDevice,
        carving_config=scene_info.carving_config,
        target=scene_info.target,
        tool_body_name=robot.tool_body,
        tip_site_name=robot.tip_site,
        visual_bridge=bridge,
        seed=self.seed,
    )

    p = CARVING_DEVICE_NAME
    env_config.observation_adapter['ft_wrench'] = flat_scene.ObsGroup(
        terms={
            'ft_wrench': (
                flat_scene.Obs(f'{p}/ft_wrench').configure(
                    output_shape=(6,), dtype='float32'
                )
            )
        }
    )

    tp_w, tp_h = targets.DEFAULT_TARGET_PRINT_SIZE
    env_config.observation_adapter['target_print_rgb'] = flat_scene.ObsGroup(
        terms={
            'target_print_rgb': (
                flat_scene.Obs(f'{p}/target_print_rgb').configure(
                    output_shape=(tp_h, tp_w, 3), dtype='uint8'
                )
            )
        }
    )

    if self.include_cameras:
      cam_specs: list[tuple[str, str]] = [
          (c, c) for c in scene_info.scene_cameras
      ]
      for c in robot.cameras:
        cam_specs.append((c, c.rsplit('/', 1)[-1]))
      _add_carving_cameras(
          env_config,
          'cameras',
          cam_specs,
          visual_bridge=bridge,
          image_size=self.image_size,
          render_rate_hz=self.render_rate_hz,
      )

    env_config.episode_length_secs = scene_info.target.episode_length_s
    env_config.nan_termination = True

    evaluation.add_eval_metrics(env_config, feature_prefix=p)
    for metric_name, reduce_mode in (
        ('recall', 'last'),
        ('precision', 'last'),
        ('f1', 'last'),
        ('outside_carved_ratio', 'last'),
        ('chatter_fraction', 'last'),
        ('removed_volume_mm3', 'last'),
        ('pierced_area_mm2', 'last'),
        ('max_force_n', 'max'),
    ):
      env_config.task_layer.metrics[f'{p}/{metric_name}'] = flat_scene.Metric(
          f'{p}/{metric_name}', reduce=reduce_mode
      )

    env_config.task_layer.terminations['success'] = flat_scene.Term(
        _terminate_on_flag, key=f'{p}/success'
    )
    if self.terminate_on_failure:
      env_config.task_layer.terminations['failure'] = flat_scene.Term(
          _terminate_on_flag, key=f'{p}/failure'
      )

    if self.include_dense_reward:
      # `FunctionalRewardProvider` multiplies every weighted term by
      # `control_timestep`, so delta and one-shot terms are scaled by `1 / dt`.
      inv_dt = 1.0 / max(env_config.sim.control_timestep, 1e-6)
      rewards = env_config.task_layer.rewards
      rewards['progress_delta'] = flat_scene.Reward(
          _read_feature, weight=10.0 * inv_dt, key=f'{p}/delta_f1'
      )
      rewards['retract_delta'] = flat_scene.Reward(
          _read_feature, weight=1.0 * inv_dt, key=f'{p}/delta_retract'
      )
      rewards['forbidden_carve'] = flat_scene.Reward(
          _read_feature, weight=-8.0 * inv_dt, key=f'{p}/delta_outside_ratio'
      )
      rewards['excess_force'] = flat_scene.Reward(
          _excess_force_penalty,
          weight=-0.1,
          key=f'{p}/max_force_n',
          soft_limit_n=scene_info.target.force_soft_limit_n,
      )
      rewards['backing_contact'] = flat_scene.Reward(
          _read_feature, weight=-5.0, key=f'{p}/hitting_backing'
      )
      rewards['terminal_success'] = flat_scene.Reward(
          _read_feature, weight=5.0 * inv_dt, key=f'{p}/just_succeeded'
      )
      rewards['terminal_failure'] = flat_scene.Reward(
          _read_feature, weight=-10.0 * inv_dt, key=f'{p}/just_failed'
      )
    return env_config


def find_carving_device(
    env: reaf_sim.Environment,
) -> carving_device.CarvingDevice:
  """Returns the `CarvingDevice` attached to `env.device_layer`."""
  if env.device_layer.has_device(CARVING_DEVICE_NAME):
    dev = env.device_layer.get_device(CARVING_DEVICE_NAME)
    if isinstance(dev, carving_device.CarvingDevice):
      return dev
  raise ValueError('Environment does not contain a CarvingDevice.')
