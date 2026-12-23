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
"""Composable YAM embodiment for the box taping evaluation task."""

from collections.abc import Sequence

import mujoco
from mujoco_playground.robots.yam.real import constant as yam_real
from mujoco_playground.robots.yam.sim import constant as yam_sim
from mujoco_playground.robots.yam.sim import scene as yam_scene
from mujoco_playground.tasks.evaluation import reset
from mujoco_playground.tasks.evaluation import scene_utils
from mujoco_playground.tasks.evaluation.mujoco.box_taping import config as cfg_mod
import numpy as np
from reaf.simulation import torch as reaf_sim
from reaf.simulation.torch import flat_scene

# YAM's origin sits 1 cm above the bottom of its base plate.
BASE_OFFSET_Z: float = (
    yam_scene.ALOHA_TABLE_ATTACHMENT_POS[2] - yam_scene.TABLE_HEIGHT
)
RISER_HEIGHT: float = 0.32
RISER_RADIUS: float = 0.042
RISER_GAP: float = 0.005
# Offsets relative to `scene.BENCH_SLOT` ([0.66, 0.0, 0.74]) for dual-YAM.
LEFT_OFFSET: tuple[float, float, float] = (0.24, 0.36, 0.0)
RIGHT_OFFSET: tuple[float, float, float] = (0.24, -0.16, 0.0)
HOME_ARM_QPOS: tuple[float, ...] = (0.0, 1.15, 1.95, -1.35, 0.0, 0.0)
HOME_GRIP_M: float = 0.044


def yam_on_riser(
    arm_spec: mujoco.MjSpec | None = None,
    *,
    height: float = RISER_HEIGHT,
    radius: float = RISER_RADIUS,
    gap: float = RISER_GAP,
) -> mujoco.MjSpec:
  """Returns `arm_spec` (default `yam_linear_4310()`) atop a static riser."""
  if height <= gap:
    raise ValueError(f"Riser height ({height}) must exceed gap ({gap}).")
  spec = (yam_scene.yam_linear_4310() if arm_spec is None else arm_spec).copy()
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
  arm_body = spec.worldbody.first_body()
  if arm_body is None:
    raise ValueError("Expected at least one body in YAM spec.")
  arm_body.pos = [
      arm_body.pos[0],
      arm_body.pos[1],
      arm_body.pos[2] + height + BASE_OFFSET_Z,
  ]
  half_h = 0.5 * (height - gap)
  spec.worldbody.add_geom(
      name="riser",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, half_h],
      size=[radius, half_h, 0.0],
      rgba=[0.30, 0.32, 0.36, 1.0],
      contype=cfg_mod.BIT_STATIC,
      conaffinity=cfg_mod.CA_STATIC,
  )
  return spec


def _gravity_ff_ctrl(
    spec: mujoco.MjSpec, home_arm_qpos: Sequence[float]
) -> tuple[float, ...]:
  """Computes position-actuator home targets compensating wrist camera load."""
  probe = spec.copy()
  probe.option.gravity = [0.0, 0.0, -9.81]
  model = probe.compile()
  data = mujoco.MjData(model)
  q_home = np.asarray(home_arm_qpos, dtype=np.float64)
  dads = np.empty(len(yam_real.ARM_JOINTS), dtype=np.int32)
  aids = np.empty(len(yam_real.ARM_JOINTS), dtype=np.int32)
  kp = np.empty(len(yam_real.ARM_JOINTS), dtype=np.float64)
  for i, jname in enumerate(yam_real.ARM_JOINTS):
    jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname))
    aid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jname))
    data.qpos[int(model.jnt_qposadr[jid])] = q_home[i]
    dads[i] = int(model.jnt_dofadr[jid])
    aids[i] = aid
    kp[i] = float(yam_sim.STIFFNESS[jname])
  for fname in yam_sim.FINGER_JOINTS:
    jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, fname))
    data.qpos[int(model.jnt_qposadr[jid])] = HOME_GRIP_M
  mujoco.mj_forward(model, data)
  tau_cam = data.qfrc_bias[dads] - data.qfrc_gravcomp[dads]
  ctrl = np.clip(
      q_home + tau_cam / kp,
      model.actuator_ctrlrange[aids, 0],
      model.actuator_ctrlrange[aids, 1],
  )
  return tuple(float(v) for v in ctrl)


def attach(
    env_config: flat_scene.Environment,
    *,
    name: str,
    frame: str | None = None,
    pos: Sequence[float] = (0.0, 0.0, 0.0),
    quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    riser_height: float = RISER_HEIGHT,
    image_size: tuple[int, int] | None = None,
    render_rate_hz: float | None = None,
) -> str:
  """Attaches one `yam_linear_4310` arm (optionally on a riser) and returns prefix."""
  arm_spec = yam_scene.yam_linear_4310()
  arm_spec.option.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
  arm_ctrl = _gravity_ff_ctrl(arm_spec, HOME_ARM_QPOS)
  if riser_height > 0.0:
    child_spec = yam_on_riser(arm_spec, height=riser_height)
    mount_pos = tuple(float(v) for v in pos)
  else:
    child_spec = arm_spec
    mount_pos = (float(pos[0]), float(pos[1]), float(pos[2]) + BASE_OFFSET_Z)
  prefix = scene_utils.attach(
      env_config, child_spec, name=name, frame=frame, pos=mount_pos, quat=quat
  )
  all_joints = [
      f"{prefix}{j}" for j in (*yam_real.ARM_JOINTS, *yam_sim.FINGER_JOINTS)
  ]
  actuator_targets = [f"{prefix}{j}" for j in yam_real.JOINTS]
  home_qpos = (*HOME_ARM_QPOS, HOME_GRIP_M, HOME_GRIP_M)
  home_ctrl = (*arm_ctrl, HOME_GRIP_M)
  state_name = f"{name}_state"
  env_config.device_layer.devices[state_name] = flat_scene.Component(
      reaf_sim.ArticulatedDevice,
      joint_names=all_joints,
      home_qpos=list(home_qpos),
      measurements=["joint_pos", "joint_vel"],
  )
  env_config.device_layer.devices[name] = flat_scene.Component(
      reaf_sim.ActuatorDevice,
      targets=actuator_targets,
      home_ctrl=list(home_ctrl),
  )
  num_joints = len(all_joints)
  for channel in ("joint_pos", "joint_vel"):
    obs_key = f"{name}_{channel}"
    env_config.observation_adapter[obs_key] = flat_scene.ObsGroup(
        terms={
            channel: (
                flat_scene.Obs(f"{state_name}/{channel}").configure(
                    output_shape=(num_joints,), dtype="float32"
                )
            )
        }
    )
  env_config.resetters[f"{name}_home"] = flat_scene.Component(
      reset.HomeResetter,
      joint_names=all_joints,
      qpos_poses=[home_qpos],
      actuator_names=actuator_targets,
      ctrl_poses=[home_ctrl],
  )
  if image_size is not None:
    scene_utils.add_cameras(
        env_config,
        f"{name}_cameras",
        [f"{prefix}{yam_sim.WRIST_CAM_NAME}"],
        image_size=image_size,
        render_rate_hz=render_rate_hz,
    )
  return prefix
