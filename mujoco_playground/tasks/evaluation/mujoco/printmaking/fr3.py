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

"""Composable Franka FR3 embodiment for the printmaking evaluation suite."""

from __future__ import annotations

from collections.abc import Sequence

import mujoco
from mujoco_playground import asset
from mujoco_playground.tasks.evaluation import reset as eval_reset
from mujoco_playground.tasks.evaluation import scene_utils
from mujoco_playground.tasks.evaluation.mujoco.printmaking import config
from mujoco_playground.tasks.evaluation.mujoco.printmaking import scene as scene_mod
from reaf.simulation import torch as reaf_sim
from reaf.simulation.torch import flat_scene

FR3_MENAGERIE_URI = 'github:google-deepmind/mujoco_menagerie/franka_fr3/fr3.xml'

# Default starting pose placing the angled collet comfortably above the block.
FR3_READY_QPOS: tuple[float, ...] = (
    0.0,
    -0.35,
    0.0,
    -2.20,
    0.0,
    1.85,
    0.0,
)

TOOL_BODY = 'tool_body'
TIP_SITE = 'blade_tip'
WRIST_CAM = 'wrist_cam'
_ARM_JOINTS: tuple[str, ...] = tuple(f'fr3_joint{i + 1}' for i in range(7))


def _name_unnamed_geoms(spec: mujoco.MjSpec) -> mujoco.MjSpec:
  """Ensures every geom carries a name so `scene_utils.attach` prefixes it."""
  for body in spec.bodies:
    for idx, geom in enumerate(body.geoms):
      if not geom.name:
        geom.name = f'{body.name}_geom_{idx}'
  return spec


def _load_fr3_spec(
    gouge: config.GougeSpec,
    *,
    arm_kp: Sequence[float],
    arm_kv: Sequence[float],
    tcp_offset_tool_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    include_wrist_cam: bool = True,
) -> mujoco.MjSpec:
  """Loads Franka FR3 from Menagerie and mounts the keyed gouge collet."""
  fr3_spec = _name_unnamed_geoms(asset.get(FR3_MENAGERIE_URI).spec())
  for body in fr3_spec.bodies:
    if body.name.startswith('fr3_link') and body.name != 'fr3_link0':
      body.gravcomp = 1.0
    for geom in body.geoms:
      if geom.name.endswith('_collision'):
        geom.contype = scene_mod.BIT_ROBOT
        geom.conaffinity = scene_mod.ROBOT_AFFINITY
  for idx, act_name in enumerate(_ARM_JOINTS):
    act = fr3_spec.actuator(act_name)
    if act is None:
      act = next((a for a in fr3_spec.actuators if a.name == act_name), None)
    if act is None:
      raise ValueError(f'FR3 actuator {act_name!r} not found in menagerie XML.')
    # Menagerie fr3.xml defines `<position kp=... kv=...>` alongside small
    # passive `<joint damping="0.21"/>`; replace the actuator's own PD gains.
    kp = float(arm_kp[idx])
    kv = float(arm_kv[idx])
    act.gainprm[0] = kp
    act.biasprm[1] = -kp
    act.biasprm[2] = -kv
  link7 = fr3_spec.body('fr3_link7')
  if link7 is None:
    raise ValueError('FR3 body fr3_link7 not found in menagerie XML.')
  scene_mod.attach_gouge_tool(
      fr3_spec,
      link7,
      gouge,
      pos=(0.0, 0.0, 0.107),
      tcp_offset_tool_m=tcp_offset_tool_m,
      gravcomp=1.0,
      add_wrist_cam=include_wrist_cam,
  )
  return fr3_spec


def attach(
    env_config: flat_scene.Environment,
    *,
    gouge: config.GougeSpec,
    name: str = 'arm',
    frame: str | None = scene_mod.BENCH_SLOT,
    pos: Sequence[float] = (0.0, 0.0, 0.0),
    quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    arm_kp: Sequence[float] = config.DEFAULT_ARM_KP,
    arm_kv: Sequence[float] = config.DEFAULT_ARM_KV,
    home_qpos: Sequence[float] = FR3_READY_QPOS,
    tcp_offset_tool_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    include_wrist_cam: bool = True,
) -> str:
  """Attaches a Franka FR3 with a keyed gouge collet and returns its prefix."""
  fr3_spec = _load_fr3_spec(
      gouge,
      arm_kp=arm_kp,
      arm_kv=arm_kv,
      tcp_offset_tool_m=tcp_offset_tool_m,
      include_wrist_cam=include_wrist_cam,
  )
  prefix = scene_utils.attach(
      env_config, fr3_spec, name=name, frame=frame, pos=pos, quat=quat
  )
  joint_names = [f'{prefix}{j}' for j in _ARM_JOINTS]
  home = tuple(float(v) for v in home_qpos)

  state_name = f'{name}_state'
  env_config.device_layer.devices[state_name] = flat_scene.Component(
      reaf_sim.ArticulatedDevice,
      joint_names=joint_names,
      home_qpos=list(home),
      measurements=['joint_pos', 'joint_vel'],
  )
  env_config.device_layer.devices[name] = flat_scene.Component(
      reaf_sim.ActuatorDevice,
      targets=list(joint_names),
      home_ctrl=list(home),
  )
  for channel in ('joint_pos', 'joint_vel'):
    env_config.observation_adapter[f'{name}_{channel}'] = flat_scene.ObsGroup(
        terms={
            channel: (
                flat_scene.Obs(f'{state_name}/{channel}').configure(
                    output_shape=(len(home),), dtype='float32'
                )
            )
        }
    )
  env_config.resetters[f'{name}_home'] = flat_scene.Component(
      eval_reset.HomeResetter,
      joint_names=list(joint_names),
      qpos_poses=[home],
      actuator_names=list(joint_names),
      ctrl_poses=[home],
  )
  return prefix
