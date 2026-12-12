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

"""MDP functions, per-object floor height, and resetter for YAM pick tasks."""

from collections.abc import Mapping
from collections.abc import Sequence

from dm_env import specs
from gdm_robotics.interfaces import environment as gdmr_env
from mujoco_playground.robots.yam.sim import constant as yam_sim
from mujoco_playground.tasks.manipulation.pick_cube import mdp as pick_cube_mdp
from mujoco_playground.tasks.manipulation.pick_cube import reset as pick_cube_reset
import numpy as np
from reaf.simulation import torch as sim_device
from reaf.simulation.torch import noise
import torch
from typing_extensions import override


class YamPickResetter(pick_cube_reset.PickCubeResetter):
  """Resetter that sets per-object spawn height and symmetric YAM fingers."""

  def __init__(
      self, *, table_z_table: Sequence[float] | None = None, **kwargs
  ) -> None:
    super().__init__(**kwargs)
    self._table_z_values = (
        tuple(float(z) for z in table_z_table)
        if table_z_table is not None
        else None
    )
    self._table_z_table: torch.Tensor | None = None

  _finger_qpos_ids: torch.Tensor | None = None
  _finger_dof_ids: torch.Tensor | None = None
  _object_z_qpos_id: int = 0

  @override
  def on_startup(self) -> None:
    """Caches YAM finger joint and object z qpos indices."""
    super().on_startup()
    mj_model = self._env.device_layer.sim.mj_model
    if self._table_z_values is not None:
      self._table_z_table = torch.tensor(
          self._table_z_values, device=self._env.xpu_device, dtype=torch.float32
      )
      self._object_z_qpos_id = (
          int(mj_model.joint("cube/cube_freejoint").qposadr.item()) + 2
      )
    joints = [
        mj_model.joint(f"{yam_sim.ATTACHMENT_PREFIX}{j}")
        for j in yam_sim.FINGER_JOINTS
    ]
    self._finger_qpos_ids = torch.tensor(
        [int(j.qposadr.item()) for j in joints],
        device=self._env.xpu_device,
        dtype=torch.long,
    )
    self._finger_dof_ids = torch.tensor(
        [int(j.dofadr.item()) for j in joints],
        device=self._env.xpu_device,
        dtype=torch.long,
    )

  @override
  def on_reset(
      self, config: gdmr_env.ResetOptions, env_mask: torch.Tensor
  ) -> None:
    """Resets per-object spawn z-height and YAM coupled slide fingers."""
    super().on_reset(config, env_mask)
    assert self._finger_qpos_ids is not None
    assert self._finger_dof_ids is not None
    sim = self._env.device_layer.sim
    sim_data = sim.data
    if self._table_z_table is not None:
      shape_dev = self._env.device_layer.get_device("shape")
      asset_idx = shape_dev.get_measurements(sim)[
          f"{shape_dev.name}/asset_index"
      ]
      table_z = self._table_z_table[asset_idx].to(dtype=sim_data.qpos.dtype)
      sim_data.qpos[:, self._object_z_qpos_id] = torch.where(
          env_mask, table_z, sim_data.qpos[:, self._object_z_qpos_id]
      )
    open_pos = noise.sample_uniform(
        (self._env.nworld, 1),
        self._env.xpu_device,
        low=yam_sim.GRIPPER_M_RANGE[1] - 0.005,
        high=yam_sim.GRIPPER_M_RANGE[1],
    ).to(dtype=sim_data.qpos.dtype)
    finger_mask = env_mask.unsqueeze(-1)
    sim_data.qpos[:, self._finger_qpos_ids] = torch.where(
        finger_mask, open_pos, sim_data.qpos[:, self._finger_qpos_ids]
    )
    sim_data.qvel[:, self._finger_dof_ids] = torch.where(
        finger_mask, 0.0, sim_data.qvel[:, self._finger_dof_ids]
    )


class ObjectTableZ(sim_device.FeatureProducer):
  """Maps per-world `asset_index` to precomputed `table_z = rest_z + margin`."""

  def __init__(
      self,
      name: str = "object_table_z",
      nworld: int = 1,
      xpu_device: str = "cpu",
      *,
      table_z_table: Sequence[float],
      asset_index_key: str = "shape/asset_index",
  ) -> None:
    del nworld
    self._name = name
    self._asset_index_key = asset_index_key
    self._table_z = torch.tensor(
        table_z_table, device=xpu_device, dtype=torch.float32
    )

  @property
  @override
  def name(self) -> str:
    return self._name

  @override
  def required_features_keys(self) -> set[str]:
    return {self._asset_index_key}

  @override
  def produced_features_spec(self) -> Mapping[str, specs.Array]:
    return {f"{self._name}/table_z": specs.Array(shape=(), dtype=np.float32)}

  @override
  def produce_features(
      self, required_features: Mapping[str, torch.Tensor]
  ) -> Mapping[str, torch.Tensor]:
    return {
        f"{self._name}/table_z": self._table_z[
            required_features[self._asset_index_key]
        ]
    }


def reward_arm_pos_limits(
    features: Mapping[str, torch.Tensor],
    qpos_key: str = "robot_state/joint_pos",
    joint_range_key: str = "robot_state/joint_range",
    num_arm_joints: int = 6,
    penalty_scale: float = -10.0,
    margin: float = 0.9,
) -> torch.Tensor:
  """Penalizes arm joints near limits without penalizing an open gripper."""
  arm_features = {
      qpos_key: features[qpos_key][..., :num_arm_joints],
      joint_range_key: features[joint_range_key][..., :num_arm_joints, :],
  }
  return pick_cube_mdp.reward_joint_pos_limits(
      arm_features,
      qpos_key=qpos_key,
      joint_range_key=joint_range_key,
      penalty_scale=penalty_scale,
      margin=margin,
  )


def reward_object_reaching(
    features: Mapping[str, torch.Tensor],
    ee_xpos_key: str = "ee/xpos",
    cube_xpos_key: str = "object/xpos",
    std: float = 0.15,
    fine_std: float = 0.04,
) -> torch.Tensor:
  """Coarse-to-fine reaching reward from hover pose into grasp range."""
  dist_sq = torch.sum(
      torch.square(features[ee_xpos_key] - features[cube_xpos_key]), dim=-1
  )
  return 0.5 * (
      torch.exp(-dist_sq / std**2) + torch.exp(-dist_sq / fine_std**2)
  )


def reward_object_lift(
    features: Mapping[str, torch.Tensor],
    cube_xpos_key: str = "object/xpos",
    table_z_key: str = "object_table_z/table_z",
    lift_height: float = 0.05,
) -> torch.Tensor:
  """Per-object lift reward up to `lift_height` above per-world `table_z`."""
  cube_z = features[cube_xpos_key][..., 2]
  table_z = features[table_z_key]
  return torch.clamp((cube_z - table_z) / lift_height, 0.0, 1.0)


def reward_object_to_target(
    features: Mapping[str, torch.Tensor],
    cube_xpos_key: str = "object/xpos",
    target_xpos_key: str = "target/mocap_pos",
    table_z_key: str = "object_table_z/table_z",
    coarse_std: float = 0.40,
    std: float = 0.12,
    fine_std: float = 0.035,
    lift_ramp: float = 0.02,
) -> torch.Tensor:
  """Global-to-fine target-bringing reward ramped in above `table_z`."""
  cube_pos = features[cube_xpos_key]
  target_pos = features[target_xpos_key]
  lifted = torch.clamp(
      (cube_pos[..., 2] - features[table_z_key]) / lift_ramp, 0.0, 1.0
  )
  dist_sq = torch.sum(torch.square(target_pos - cube_pos), dim=-1)
  coarse = torch.exp(-dist_sq / coarse_std**2)
  medium = torch.exp(-dist_sq / std**2)
  fine = torch.exp(-dist_sq / fine_std**2)
  return lifted * (0.25 * coarse + 0.35 * medium + 0.40 * fine)


def metric_object_lifted(
    features: Mapping[str, torch.Tensor],
    cube_xpos_key: str = "object/xpos",
    table_z_key: str = "object_table_z/table_z",
    lift_clearance: float = 0.02,
) -> torch.Tensor:
  """True (1.0) when the object is lifted `lift_clearance` above `table_z`."""
  return (
      features[cube_xpos_key][..., 2] > features[table_z_key] + lift_clearance
  ).float()


def reward_object_success(
    features: Mapping[str, torch.Tensor],
    cube_xpos_key: str = "object/xpos",
    target_xpos_key: str = "target/mocap_pos",
    table_z_key: str = "object_table_z/table_z",
    distance_threshold: float = 0.05,
    lift_clearance: float = 0.02,
) -> torch.Tensor:
  """Returns 1.0 when lifted past `table_z + lift_clearance` near target."""
  dist = torch.linalg.norm(
      features[target_xpos_key] - features[cube_xpos_key], dim=-1
  )
  lifted = metric_object_lifted(
      features,
      cube_xpos_key=cube_xpos_key,
      table_z_key=table_z_key,
      lift_clearance=lift_clearance,
  )
  return lifted * (dist < distance_threshold).float()
