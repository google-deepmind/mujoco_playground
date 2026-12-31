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

"""Trossen WXAI robot configuration for pick task."""

import mujoco
from mujoco_playground.robots.trossen_wxai.sim import constant as trossen_constant
from mujoco_playground.robots.trossen_wxai.sim import scene as trossen_scene
from mujoco_playground.tasks.manipulation.pick_cube import mdp
from mujoco_playground.tasks.manipulation.pick_cube import task as pick_task
from mujoco_playground.tasks.manipulation.pick_cube.trossen_wxai import mdp as trossen_mdp
import numpy as np
from reaf.simulation import torch as reaf_sim
from reaf.simulation.torch import flat_scene as config
from reaf.simulation.torch import noise
from reaf.simulation.torch import processors
import torch


def _prioritize_finger_geoms(spec: mujoco.MjSpec) -> None:
  """Makes the finger collision geoms set the friction of their contacts.

  At equal priority, MuJoCo takes the larger friction of the two geoms, so the
  cube's friction would override any smaller value randomized on a finger.
  """
  for side in ("left", "right"):
    body = spec.body(f"right/gripper_{side}")
    for i, geom in enumerate(body.geoms):
      if geom.contype:
        geom.name = geom.name or f"{body.name}_geom_{i}"
        geom.priority = 1


def right_arm_pick_cube_env() -> config.Environment:
  """Pick cube env using only the right arm (left arm is passive)."""
  cfg = pick_task.pick_cube_env()
  cfg.sim.njmax = 450

  cfg.base_scene = trossen_scene.trossen_wxai_biarm_table()
  for actuator in list(cfg.base_scene.actuators):
    if actuator.name.startswith("left/"):
      cfg.base_scene.delete(actuator)
  _prioritize_finger_geoms(cfg.base_scene)

  # Split robot_state into arm and gripper
  cfg.device_layer.devices["arm_state"] = config.Component(
      reaf_sim.ArticulatedDevice,
      home_qpos=trossen_constant.PICKUP_QPOS[:6],
      measurements=["home_qpos", "joint_pos", "joint_vel", "joint_range"],
      joint_names=trossen_constant.RIGHT_ARM_JOINTS[:6],
  )
  cfg.device_layer.devices["gripper_state"] = config.Component(
      reaf_sim.ArticulatedDevice,
      home_qpos=trossen_constant.PICKUP_QPOS[6:],
      measurements=["home_qpos", "joint_pos", "joint_vel", "joint_range"],
      joint_names=[
          "right/right_carriage_joint",
          "right/left_carriage_joint",
      ],
  )

  # Update robot actuator
  cfg.device_layer.devices["robot"] = config.Component(
      reaf_sim.ActuatorDevice,
      targets=trossen_constant.RIGHT_ARM_JOINTS,
      home_ctrl=trossen_constant.PICKUP_CTRL,
  )

  # Update ee site
  cfg.device_layer.devices["ee"] = config.Component(
      reaf_sim.SiteDevice,
      site_name="right/ee_gripper_link",
  )

  # Configure floor_contact to use table_collision instead of floor
  if "floor_contact" in cfg.device_layer.devices:
    cfg.device_layer.devices["floor_contact"].configure_spec(
        refname="table/table_collision",
        objname=("right/gripper_right", "right/gripper_left"),
    )

  # Action processing.
  action_scale_val = trossen_constant.RIGHT_ARM_ACTION_SCALE
  action_offset = trossen_constant.RIGHT_ARM_ACTION_OFFSET

  cfg.task_layer.command_processors = {
      "action_scale": config.Component(
          processors.TransformActions,
          output_key="robot/ctrl",
          scale=action_scale_val,
          offset=action_offset,
      ),
  }

  # Action history.
  ctrl_shape = (len(trossen_constant.PICKUP_CTRL),)
  cfg.task_layer.command_feature_producers["action_history"].runtime_params[
      "feature_shape"
  ] = ctrl_shape

  # serial bus latency: 5–10 ms ≈ 1–2 substeps @ 5 ms dt.
  usb_delay = (0.005, 0.010)
  cfg.device_layer.command_processors = {
      "usb_command_delay": config.Component(
          processors.StochasticSubstepCommands,
          keys="robot/ctrl",
          delay=usb_delay,
          noise=noise.uniform(
              torch.tensor([-np.deg2rad(1.0)] * 6 + [-0.002]),
              torch.tensor([np.deg2rad(1.0)] * 6 + [0.002]),
          ),
      ),
  }

  # Measurement latency.
  cfg.device_layer.substep_measurement_processors = {
      "usb_measurement_delay": config.Component(
          processors.StochasticSubstepMeasurements,
          keys=(
              "arm_state/joint_pos",
              "arm_state/joint_vel",
              "gripper_state/joint_pos",
              "gripper_state/joint_vel",
              "ee/xpos",
              "ee/xmat",
          ),
          delay=usb_delay,
      ),
  }

  # Observations
  base_policy_terms = cfg.observation_adapter["policy"].terms
  assert isinstance(base_policy_terms, dict)
  trossen_obs = {
      "arm_pos": (
          config.Obs(
              mdp.obs_joint_pos_rel,
              qpos_key="arm_state/joint_pos",
              home_qpos_key="arm_state/home_qpos",
          ).configure(
              noise=noise.uniform(-np.deg2rad(1.0), np.deg2rad(1.0)),
              output_shape=(6,),
          )
      ),
      "arm_vel": (
          config.Obs("arm_state/joint_vel").configure(
              noise=noise.uniform(-0.05, 0.05),
              output_shape=(6,),
          )
      ),
      "gripper_pos": (
          config.Obs(
              mdp.obs_joint_pos_rel,
              qpos_key="gripper_state/joint_pos",
              home_qpos_key="gripper_state/home_qpos",
          ).configure(
              noise=noise.uniform(-0.0015, 0.0015),
              output_shape=(2,),
          )
      ),
      "gripper_vel": (
          config.Obs("gripper_state/joint_vel").configure(
              noise=noise.uniform(-0.01, 0.01),
              output_shape=(2,),
          )
      ),
      "ee_to_object": base_policy_terms["ee_to_object"],
      "object_to_goal": base_policy_terms["object_to_goal"],
      "last_action": config.Obs("actions").configure(output_shape=ctrl_shape),
  }

  cfg.observation_adapter = {
      "policy": config.ObsGroup(terms=trossen_obs, enable_noise=True),
      "critic": config.ObsGroup(terms=trossen_obs, enable_noise=False),
  }

  # Ground rewards in grasping, lifting, bringing the cube to target, and
  # hardware safety.
  table_z = trossen_scene.TABLE_HEIGHT + 0.020
  lift_height_threshold = trossen_scene.TABLE_HEIGHT + 0.04
  rewards = cfg.task_layer.rewards
  rewards["reaching"].params["reaching_std"] = 0.1
  rewards["grasp"] = config.Reward(
      mdp.reward_gripper_close,
      ee_xpos_key="ee/xpos",
      cube_xpos_key="object/xpos",
      qpos_key="gripper_state/joint_pos",
      gripper_joint_idx=0,
      open_pos=0.044,
      closed_pos=0.024,
      reaching_std=0.025,
      weight=1.5,
  )
  rewards["lift"].params["table_z"] = table_z
  rewards["bringing"].params["table_z"] = table_z
  rewards["bringing"].params["std"] = 0.08
  rewards["success"].params["distance_threshold"] = 0.05
  rewards["success"].params["lift_height_threshold"] = lift_height_threshold
  rewards["floor_contact"].params["penalty_scale"] = -1.0
  rewards["action_rate"].params["penalty_scale"] = -0.02
  # fmt: off
  rewards["joint_vel_hinge"].params["qvel_key"] = "arm_state/joint_vel"
  rewards["joint_vel_hinge"].params["max_vel"] = 0.4
  rewards["joint_vel_hinge"].params["penalty_scale"] = -0.015
  rewards["joint_pos_limits"].params["qpos_key"] = "arm_state/joint_pos"
  rewards["joint_pos_limits"].params["joint_range_key"] = "arm_state/joint_range"
  # fmt: on
  rewards["arm_nominal_pose"] = config.Reward(
      mdp.reward_arm_nominal_pose,
      qpos_key="arm_state/joint_pos",
      home_qpos_key="arm_state/home_qpos",
      num_joints=6,
      std=1.0,
      weight=0.05,
  )
  rewards["ee_nominal_orientation"] = config.Reward(
      mdp.reward_ee_nominal_orientation,
      xmat_key="ee/xmat",
      nominal_xmat=(
          # fmt: off
          -0.70738825, 0.0, -0.7068252, 0.0, -1.0, 0.0, -0.7068252, 0.0, 0.70738825,
          # fmt: on
      ),
      std=0.5,
      weight=0.05,
  )

  metrics = cfg.task_layer.metrics
  metrics["cube_lifted"].params["lift_height_threshold"] = lift_height_threshold
  metrics["success"].params["distance_threshold"] = 0.05
  metrics["success"].params["lift_height_threshold"] = lift_height_threshold

  # Reset logic
  cfg.resetters["pick_cube"] = config.Component(
      trossen_mdp.TrossenPickCubeResetter,
      object_pos_range=(
          (0.10, 0.25),
          (-0.1, 0.1),
          # TABLE_HEIGHT (0.75) + max_DR_cube_half_size (0.025).
          (
              trossen_scene.TABLE_HEIGHT + 0.025,
              trossen_scene.TABLE_HEIGHT + 0.025,
          ),
      ),
      target_pos_range=((0.10, 0.20), (-0.1, 0.1), (0.85, 1.0)),
      resampling_time_range=(4.0, 7.0),
      joint_perturbation=0.1,
  )

  # Domain randomization
  dr_terms = cfg.resetters["domain_randomization"].runtime_params["terms"]
  assert isinstance(dr_terms, dict)
  gripper_pattern = r"right/gripper_(left|right)_(pad|geom_\d+)"
  dr_terms["geom_friction"].params["pattern"] = gripper_pattern
  dr_terms["geom_size"].params["pattern"] = r"cube/cube"
  dr_terms["geom_size"].params["noise"] = noise.uniform(
      0.020, 0.025, op="replace"
  )
  dr_terms["actuator_gains"].params["pattern"] = r"right/joint_\d+"
  dr_terms["dof_damping"].params["pattern"] = r"right/joint_\d+"

  return cfg


def right_arm_pick_cube_pixels_env() -> config.Environment:
  """Pick cube env with camera observations."""
  cfg = right_arm_pick_cube_env()

  cfg.device_layer.devices["camera"] = config.Component(
      reaf_sim.CameraDevice,
      cam_name=["right/wrist_cam"],
      cam_resolution=[(32, 32)],
      render_rate_hz=1.0 / cfg.sim.control_timestep,
      render_rgb=True,
      render_depth=False,
      enabled_geom_groups=(0, 2, 3),
      use_precomputed_rays=False,
      use_shadows=False,
      use_textures=False,
  )

  base_obs = cfg.observation_adapter["policy"].terms
  policy_obs = {
      "arm_pos": base_obs["arm_pos"],
      "arm_vel": base_obs["arm_vel"],
      "gripper_pos": base_obs["gripper_pos"],
      "gripper_vel": base_obs["gripper_vel"],
      "ee_pos": config.Obs("ee/xpos").configure(output_shape=(3,)),
      "ee_orientation": config.Obs("ee/xmat").configure(output_shape=(9,)),
      "goal_position": (
          config.Obs(
              mdp.obs_goal_position_ee_frame,
              ee_xpos_key="ee/xpos",
              ee_xmat_key="ee/xmat",
              target_xpos_key="target/mocap_pos",
          ).configure(output_shape=(3,))
      ),
      "last_action": base_obs["last_action"],
  }

  base_critic_obs = cfg.observation_adapter["critic"].terms
  assert isinstance(base_critic_obs, dict)
  critic_obs = {
      **base_critic_obs,
      "ee_pos": policy_obs["ee_pos"],
      "ee_orientation": policy_obs["ee_orientation"],
      "goal_position": policy_obs["goal_position"],
  }

  cfg.observation_adapter = {
      "policy": config.ObsGroup(terms=policy_obs, enable_noise=True),
      "critic": config.ObsGroup(terms=critic_obs, enable_noise=False),
      "camera": config.ObsGroup(
          terms={
              "camera": (
                  config.Obs(
                      mdp.obs_camera,
                      camera_key="right/wrist_cam_rgb",
                  ).configure(output_shape=(3, 32, 32))
              )
          },
          enable_noise=False,
      ),
  }

  # Add visual domain randomization terms
  visual_dr_terms = {
      "override_flat_materials": config.Term(
          mdp.override_flat_materials,
          patterns=("cube/cube", "table/tabletop", "floor"),
      ),
  }
  dr_terms = cfg.resetters["domain_randomization"].runtime_params["terms"]
  assert isinstance(dr_terms, dict)
  dr_terms.update(visual_dr_terms)

  return cfg
