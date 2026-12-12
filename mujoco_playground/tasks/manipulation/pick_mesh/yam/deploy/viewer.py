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

"""An interactive view of a running deployment, in simulation or on hardware."""

from collections.abc import Iterable

from gdm_robotics.interfaces import episodic_logger as gdmr_logger
from gdm_robotics.interfaces import policy as gdmr_policy
from gdm_robotics.interfaces import types as gdmr_types
from mujoco_playground.robots.yam.real import constant
from mujoco_playground.robots.yam.sim import constant as sim_constant
from mujoco_playground.tasks.manipulation.pick_cube import task as pick_task
from mujoco_playground.tasks.manipulation.pick_mesh.yam import task as yam_task
from mujoco_playground.tasks.manipulation.pick_mesh.yam.deploy import env as pick_mesh_env
import numpy as np
from reaf.simulation import torch as reaf_sim
from reaf.simulation.torch import viewer as reaf_viewer
from typing_extensions import override

# The goal marker, as `yam_pick_mesh_pixels_env` attaches it. Geom group 1 is
# visible in the MuJoCo viewer by default while staying hidden from the wrist
# camera (which only renders geom groups 0 and 2).
_TARGET_BODY = f"{pick_task.TARGET}/{pick_task.TARGET}"
_TARGET_GEOM_GROUP = 1


class RealSimulator(reaf_sim.Simulator):
  """Poses the arm from joint measurements, and moves the target device."""

  def __init__(self, device_layer: reaf_sim.TorchDeviceLayer) -> None:
    cfg = yam_task.yam_pick_mesh_pixels_env(impl="cpp")
    deploy_cfg = reaf_sim.flat_scene.make_deployment_config(
        cfg, observation_groups=pick_mesh_env.OBSERVATION_GROUPS
    )
    spec = reaf_sim.flat_scene.build_scene(deploy_cfg)
    # Hides the simulation cube since it's not tracked in real mode.
    spec.delete(spec.body("cube/cube"))

    self._device_layer = device_layer
    self._target_device = device_layer.get_device(pick_task.TARGET)
    spec.geom(_TARGET_BODY).group = _TARGET_GEOM_GROUP
    super().__init__(mj_spec=spec, impl="cpp", xpu_device="cpu")

    self._qpos_adr = np.array([
        self.mj_model.joint(f"{sim_constant.ATTACHMENT_PREFIX}{j}").qposadr[0]
        for j in (*constant.ARM_JOINTS, *sim_constant.FINGER_JOINTS)
    ])
    self._mocap_id = int(
        self.mj_model.body_mocapid[self.mj_model.body(_TARGET_BODY).id]
    )
    self.mj_data.mocap_pos[self._mocap_id] = self._target_device.target_pos

  @property
  @override
  def data(self) -> reaf_sim.Data:
    joint_pos = self._device_layer.get_measurements().get(
        f"{constant.ROBOT_STATE}/{constant.JOINT_POS}"
    )
    if joint_pos is not None:
      q = joint_pos[0].cpu().numpy()
      self.mj_data.qpos[self._qpos_adr] = np.append(q, q[-1])
    self._target_device.target_pos = self.mj_data.mocap_pos[self._mocap_id]
    return super().data


def launch(
    env: reaf_sim.Environment,
    policy: gdmr_policy.Policy[gdmr_types.PolicyDataType],
    *,
    loggers: Iterable[gdmr_logger.EpisodicLogger] = (),
    gfx: str = "web",
    private: bool = True,
) -> None:
  """Launches the deployment viewer for a simulated or hardware environment."""
  sim = env.device_layer.sim
  if sim is not None:
    sim.mj_spec.geom(_TARGET_BODY).group = _TARGET_GEOM_GROUP
    step_duration = env.device_layer.control_timestep
  else:
    sim = RealSimulator(env.device_layer)
    step_duration = None
  loggers = tuple(loggers)
  reaf_viewer.launch(
      env,
      policy=policy,
      simulator=sim,
      step_duration=step_duration,
      reward_plot_keys=(),
      loggers=loggers,
      gfx=gfx,
      private=private,
  )
  for logger in loggers:
    logger.write()
