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

"""YAM robot configuration for multi-object pick tasks."""

from collections.abc import Sequence
import functools
from typing import Any
from typing import Literal

import mujoco
from mujoco_playground._src.objects import primitive
from mujoco_playground.robots.yam.real import constant as yam_real
from mujoco_playground.robots.yam.sim import constant as yam_sim
from mujoco_playground.robots.yam.sim import scene as yam_scene
from mujoco_playground.tasks.manipulation.pick_cube import mdp
from mujoco_playground.tasks.manipulation.pick_cube import task as pick_task
from mujoco_playground.tasks.manipulation.pick_mesh.yam import mdp as yam_mdp
from mujoco_playground.tasks.manipulation.pick_mesh.yam import mesh as yam_mesh
from reaf.simulation import torch as sim_device
from reaf.simulation.torch import flat_scene as config
from reaf.simulation.torch import model_randomization
from reaf.simulation.torch import noise
from reaf.simulation.torch import processors
import torch

_YAM_HOME_QPOS = (
    *map(float, yam_real.HOVER_POSE[:6]),
    yam_sim.GRIPPER_M_RANGE[1],
)
_YAM_HOME_CTRL = (
    *map(float, yam_real.HOVER_POSE[:6]),
    yam_sim.gripper_norm_to_ctrl(float(yam_real.GRIPPER_OPEN)),
)


def _yam_spec() -> mujoco.MjSpec:
  """YAM `linear_4310` spec without standalone keyframes."""
  spec = yam_scene.yam_linear_4310()
  for key in list(spec.keys):
    spec.delete(key)
  return spec


def _target_spec() -> mujoco.MjSpec:
  """Mocap target marker in geom group 1 (hidden from the wrist camera)."""
  spec = primitive.cube(pick_task.TARGET, mocap=True)
  spec.geom(pick_task.TARGET).group = 1
  return spec


@functools.cache
def _hover_ee_xmat() -> tuple[float, ...]:
  """Computes YAM `grasp_site` rotation matrix at the nominal `HOVER_POSE`."""
  model = yam_scene.yam_linear_4310().compile()
  mj_data = mujoco.MjData(model)
  for joint_name, target_qpos in zip(
      yam_real.ARM_JOINTS, yam_real.HOVER_POSE[:6], strict=True
  ):
    mj_data.joint(joint_name).qpos = target_qpos
  for finger in yam_sim.FINGER_JOINTS:
    mj_data.joint(finger).qpos = yam_sim.GRIPPER_M_RANGE[1]
  mujoco.mj_forward(model, mj_data)
  return tuple(float(elem) for elem in mj_data.site(yam_sim.EE_SITE_NAME).xmat)


def _sample_floor_rgb(n: int, device: torch.device) -> torch.Tensor:
  """Samples floor colors covering wood desks, gray mats, and general tables."""
  u = functools.partial(noise.sample_uniform, device=device)
  # Gray mats and desks.
  gray = u((n, 1), low=0.12, high=0.87) + u((n, 3), low=-0.02, high=0.02)
  # Wood desks.
  red = u((n, 1), low=0.30, high=0.95) * u((n, 1), low=0.80, high=1.00)
  green = red * u((n, 1), low=0.60, high=0.75)
  blue = green * u((n, 1), low=0.45, high=0.65)
  wood = torch.cat([red, green, blue], dim=-1).clamp(0.08, 0.92)
  # Anything else like white and black table tops.
  other = u((n, 3), low=0.10, high=0.90)
  p = u((n, 1), low=0.0, high=1.0)
  return torch.where(p < 0.40, gray, torch.where(p < 0.75, wood, other))


def randomize_floor_geom_rgba(
    model: Any,
    spec: mujoco.MjSpec,
    device: torch.device,
    *,
    floor_pattern: str = "floor",
    env_mask: torch.Tensor | None = None,
) -> None:
  """Randomizes the table/floor RGB while preserving textured mesh assets."""
  floor_rgb = _sample_floor_rgb(model.nworld, device)
  floor_bound = model.bind_pattern(
      spec, mujoco.mjtObj.mjOBJ_GEOM, floor_pattern
  )
  new_rgba = floor_bound.geom_rgba.clone()
  rgb = floor_rgb.unsqueeze(1)
  if new_rgba[..., :3].ndim < rgb.ndim:
    rgb = rgb.squeeze(1)
  new_rgba[..., :3] = rgb
  floor_bound.set("geom_rgba", new_rgba, env_mask=env_mask)


def yam_pick_mesh_pixels_env(
    meshes: Sequence[str] = yam_mesh.DEFAULT_MESHES,
    impl: Literal["cpp", "warp"] = "warp",
) -> config.Environment:
  """Vision YAM multi-object pick task configuration.

  Args:
    meshes: Relative XML paths under `aloha_sim/assets` to sample across worlds
      when `impl="warp"`.
    impl: `"warp"` (GPU multi-mesh pool + OptiX) or `"cpp"` (CPU base cube +
      `MujocoCameraDevice`).

  Returns:
    Layered REAF environment configuration for `YamPickMeshVision`.
  """
  cfg = pick_task.pick_cube_pixels_env()
  floor_geom = cfg.base_scene.geom("floor")
  if floor_geom is not None:
    floor_geom.material = ""
    floor_geom.rgba = [0.25, 0.25, 0.25, 1.0]

  mj_joints = (*yam_real.ARM_JOINTS, yam_sim.FINGER_JOINTS[0])
  robot_joints = [f"{yam_sim.ATTACHMENT_PREFIX}{j}" for j in mj_joints]
  actuator_targets = [
      f"{yam_sim.ATTACHMENT_PREFIX}{j}" for j in yam_real.JOINTS
  ]
  cfg.device_layer.devices["robot_state"] = config.Component(
      sim_device.ArticulatedDevice,
      joint_names=robot_joints,
      home_qpos=list(_YAM_HOME_QPOS),
      measurements=[
          yam_real.HOME_QPOS,
          yam_real.JOINT_POS,
          yam_real.JOINT_VEL,
          "joint_range",
      ],
  ).attach(
      _yam_spec,
      prefix=yam_sim.ATTACHMENT_PREFIX,
      pos=(0.0, 0.0, 0.01),
  )

  cfg.device_layer.devices["robot"] = config.Component(
      sim_device.ActuatorDevice,
      targets=actuator_targets,
      home_ctrl=list(_YAM_HOME_CTRL),
  )

  cfg.device_layer.devices["ee"] = config.Component(
      sim_device.SiteDevice,
      site_name=yam_sim.EE_SITE,
  )

  cfg.device_layer.devices["floor_contact"].configure_spec(
      objname=(
          f"{yam_sim.ATTACHMENT_PREFIX}left_finger",
          f"{yam_sim.ATTACHMENT_PREFIX}left_pad",
          f"{yam_sim.ATTACHMENT_PREFIX}right_finger",
          f"{yam_sim.ATTACHMENT_PREFIX}right_pad",
          f"{yam_sim.ATTACHMENT_PREFIX}wrist_camera",
      )
  )

  cfg.device_layer.devices[pick_task.TARGET].attach(
      _target_spec, prefix=pick_task.TARGET
  )

  num_joints = len(yam_real.JOINTS)
  cfg.task_layer.command_feature_producers["action_history"].runtime_params[
      "feature_shape"
  ] = (num_joints,)
  for group in ("policy", "critic"):
    terms = cfg.observation_adapter[group].terms
    for key in ("joint_pos", "joint_vel", "last_action"):
      terms[key].configure(output_shape=(num_joints,))

  policy_terms = cfg.observation_adapter["policy"].terms
  policy_terms["joint_pos"].configure(bias=noise.uniform(-0.01, 0.01))
  policy_terms["ee_pos"].configure(
      bias=noise.uniform(-0.0025, 0.0025),
      noise=noise.uniform(-0.001, 0.001),
  )
  policy_terms["ee_orientation"].configure(
      noise=noise.uniform(-0.02, 0.02),
  )

  cfg.resetters["pick_cube"] = config.Component(
      yam_mdp.YamPickResetter,
      table_z_table=None,
      object_pos_range=((0.22, 0.38), (-0.12, 0.12), (0.022, 0.022)),
      target_pos_range=((0.22, 0.36), (-0.12, 0.12), (0.10, 0.24)),
      resampling_time_range=(4.0, 7.0),
      joint_perturbation=0.05,
  )

  dr_terms = cfg.resetters["domain_randomization"].runtime_params["terms"]
  assert isinstance(dr_terms, dict)
  dr_terms["geom_friction"].params[
      "pattern"
  ] = rf"^{yam_sim.ATTACHMENT_PREFIX}(?:left|right)_pad$"
  dr_terms["actuator_gains"].params[
      "pattern"
  ] = rf"^{yam_sim.ATTACHMENT_PREFIX}.*"
  dr_terms["dof_damping"].params["pattern"] = rf"^{yam_sim.ATTACHMENT_PREFIX}.*"
  del dr_terms["geom_size"]

  cfg.sim.control_timestep = 0.04
  arm_delta = 0.03
  gripper_delta = 0.008
  joint_clip_min = [
      *(float(yam_real.JOINT_LIMITS[j][0]) for j in yam_real.ARM_JOINTS),
      yam_sim.GRIPPER_CTRL_M_RANGE[0],
  ]
  joint_clip_max = [
      *(float(yam_real.JOINT_LIMITS[j][1]) for j in yam_real.ARM_JOINTS),
      yam_sim.GRIPPER_CTRL_M_RANGE[1],
  ]
  cfg.task_layer.command_processors = {
      "delta_action": config.Component(
          processors.DeltaActions,
          output_key="robot/ctrl",
          scale=[*([arm_delta] * yam_real.NUM_ARM_JOINTS), gripper_delta],
          offset=list(_YAM_HOME_CTRL),
          action_clip=(-1.0, 1.0),
          smoothing=0.4,
          clip=(joint_clip_min, joint_clip_max),
      ),
  }

  cfg.device_layer.command_processors = {
      "control_delay": config.Component(
          processors.StochasticSubstepCommands,
          keys="robot/ctrl",
          delay=(0.000, 0.004),
      ),
  }

  cfg.sim.impl = impl
  cfg.sim.nconmax = 512
  cfg.sim.nccdmax = 256
  cfg.sim.njmax = 2048

  rewards = cfg.task_layer.rewards
  rewards["reaching"] = config.Reward(
      yam_mdp.reward_object_reaching, weight=1.5
  )
  rewards["grasp"] = config.Reward(
      mdp.reward_gripper_close,
      qpos_key=f"robot_state/{yam_real.JOINT_POS}",
      open_pos=yam_sim.GRIPPER_M_RANGE[1],
      closed_pos=0.008,
      reaching_std=0.025,
      weight=1.5,
  )
  rewards["floor_contact"].params["penalty_scale"] = -0.25
  rewards["action_rate"].params["penalty_scale"] = -0.02
  rewards["joint_vel_hinge"].params["max_vel"] = 1.5
  rewards["joint_pos_limits"] = config.Reward(
      yam_mdp.reward_arm_pos_limits,
      qpos_key=f"robot_state/{yam_real.JOINT_POS}",
      num_arm_joints=yam_real.NUM_ARM_JOINTS,
      weight=1.0,
  )
  rewards["arm_nominal_pose"] = config.Reward(
      mdp.reward_arm_nominal_pose,
      qpos_key=f"robot_state/{yam_real.JOINT_POS}",
      home_qpos_key=f"robot_state/{yam_real.HOME_QPOS}",
      num_arm_joints=yam_real.NUM_ARM_JOINTS,
      std=1.0,
      weight=0.5,
  )
  rewards["ee_nominal_orientation"] = config.Reward(
      mdp.reward_ee_nominal_orientation,
      xmat_key="ee/xmat",
      nominal_xmat=_hover_ee_xmat(),
      std=1.0,
      weight=0.5,
  )

  # Static workspace center for overhead room lights and realistic shadows.
  cfg.base_scene.worldbody.add_body(
      name="workspace_center", pos=[0.28, 0.0, 0.0]
  )

  # Dim headlight so shadows cast onto the desk under the arm stay visible and
  # total diffuse exposure covers dimmer indoor lighting without clipping.
  headlight = cfg.base_scene.visual.headlight
  if headlight is not None:
    headlight.diffuse = [0.08, 0.08, 0.08]
    headlight.ambient = [0.12, 0.12, 0.12]

  # Overhead key light above the arm/workspace casting realistic shadows.
  key_light = cfg.base_scene.light("light")
  key_light.pos = [0.28, 0.0, 1.8]
  key_light.mode = mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY
  key_light.targetbody = "workspace_center"
  key_light.diffuse = [0.48, 0.48, 0.48]
  key_light.castshadow = True

  # Front fill light casts directional shadow across table for arm/wrist shadow.
  fill_light = cfg.base_scene.light("front_fill")
  fill_light.pos = [0.1, -1.0, 1.2]
  fill_light.diffuse = [0.20, 0.20, 0.20]
  fill_light.castshadow = True

  # Left and right room fill lights targeting fixed workspace center.
  left_light = cfg.base_scene.worldbody.add_light(name="left_room_light")
  left_light.pos = [-0.7, 0.1, 1.2]
  left_light.mode = mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY
  left_light.targetbody = "workspace_center"
  left_light.diffuse = [0.16, 0.16, 0.16]
  left_light.specular = [0.05, 0.05, 0.05]
  left_light.castshadow = False

  right_light = cfg.base_scene.worldbody.add_light(name="right_room_light")
  right_light.pos = [0.7, 0.1, 1.2]
  right_light.mode = mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY
  right_light.targetbody = "workspace_center"
  right_light.diffuse = [0.16, 0.16, 0.16]
  right_light.specular = [0.05, 0.05, 0.05]
  right_light.castshadow = False

  cfg.observation_adapter["camera"] = config.ObsGroup(
      terms={
          "camera": (
              config.Obs(
                  mdp.obs_camera,
                  camera_key=yam_sim.WRIST_CAM_RGB,
                  downsample_size=(64, 64),
              ).configure(
                  output_shape=(3, 64, 64),
                  noise=noise.Noise(
                      dist=noise.Gaussian(mean=0.0, std=0.02),
                      op="add",
                  ),
                  clip={"min": 0.0, "max": 1.0},
              )
          )
      },
      enable_noise=True,
  )

  visual_dr_terms = {
      # Strip textures from the floor geom for flat RGBA colors while
      # preserving robot materials and the 110 scanned mesh textures.
      "override_flat_materials": config.Term(
          mdp.override_flat_materials,
          patterns=("floor",),
      ),
      # Randomize robot base z-height at startup for mounting height offsets.
      "robot_base_pos": config.Term(
          model_randomization.randomize_field,
          field="body_pos",
          pattern=f"{yam_sim.ATTACHMENT_PREFIX}{yam_sim.BASE_BODY}",
          noise={
              2: noise.Noise(
                  dist=noise.Uniform(low=-0.0025, high=0.0025),
                  op="add",
              ),
          },
      ),
      # Randomize table/floor RGB (wood desks, gray mats, tables) on reset.
      "geom_rgba_floor": config.Term(
          randomize_floor_geom_rgba,
          floor_pattern="floor",
          trigger="reset",
      ),
      # Perturb 3D light positions to vary shadow angles and highlights.
      "light_pos": config.Term(
          model_randomization.randomize_field,
          field="light_pos",
          pattern=".*",
          noise=noise.uniform(-0.25, 0.25, op="add"),
      ),
      # Perturb aiming directions of all scene lights.
      "light_dir": config.Term(
          model_randomization.randomize_field,
          field="light_dir",
          pattern=".*",
          noise=noise.uniform(-0.35, 0.35, op="add"),
      ),
      # Scale diffuse brightness of all scene lights for varying illumination.
      "light_diffuse": config.Term(
          model_randomization.randomize_field,
          field="light_diffuse",
          pattern=".*",
          noise=noise.uniform(0.40, 1.35, op="scale"),
      ),
      # Perturb wrist camera 3D mounting position relative to the wrist link.
      "cam_pos": config.Term(
          model_randomization.randomize_field,
          field="cam_pos",
          pattern=yam_sim.WRIST_CAM_FULLNAME,
          noise={
              0: noise.uniform(-0.005, 0.005, op="add"),
              1: noise.uniform(-0.005, 0.005, op="add"),
              2: noise.uniform(-0.005, 0.005, op="add"),
          },
      ),
      # Perturb wrist camera mounting orientation.
      "cam_quat": config.Term(
          model_randomization.randomize_quat,
          field="cam_quat",
          pattern=yam_sim.WRIST_CAM_FULLNAME,
          max_angle_degrees=4.0,
      ),
      # Scale wrist camera vertical FOV for lens intrinsics variance.
      "cam_fovy": config.Term(
          model_randomization.randomize_field,
          field="cam_fovy",
          pattern=yam_sim.WRIST_CAM_FULLNAME,
          noise=noise.uniform(0.9, 1.1, op="scale"),
      ),
  }
  dr_terms.update(visual_dr_terms)

  render_rate_hz = 1.0 / cfg.sim.control_timestep
  if impl == "warp":
    assets, rest_z_table = yam_mesh.make_assets(meshes=meshes)
    table_z_table = tuple(z + 0.005 for z in rest_z_table)
    cfg.device_layer.devices["shape"] = config.Component(
        sim_device.MultiAssetDevice,
        body_name="cube/cube",
        assets=assets,
        resample_on_reset=True,
    )
    cfg.task_layer.feature_producers["object_table_z"] = config.Component(
        yam_mdp.ObjectTableZ,
        table_z_table=table_z_table,
    ).mark_privileged()
    cfg.resetters["pick_cube"].runtime_params["table_z_table"] = table_z_table
    rewards["lift"] = config.Reward(yam_mdp.reward_object_lift, weight=2.0)
    rewards["bringing"] = config.Reward(
        yam_mdp.reward_object_to_target, weight=8.0
    )
    rewards["success"] = config.Reward(
        yam_mdp.reward_object_success, weight=4.0
    )
    metrics = cfg.task_layer.metrics
    del metrics["cube_lifted"]
    metrics["object_lifted"] = config.Metric(
        yam_mdp.metric_object_lifted, reduce="max"
    )
    metrics["success"] = config.Metric(
        yam_mdp.reward_object_success, reduce="last"
    )
    cfg.device_layer.devices["camera"] = config.Component(
        sim_device.CameraDevice,
        cam_name=[yam_sim.WRIST_CAM_FULLNAME],
        cam_resolution=[(64, 64)],
        render_rate_hz=render_rate_hz,
        render_rgb=True,
        render_depth=False,
        enabled_geom_groups=(0, 2),
        # Activates camera domain randomization.
        use_precomputed_rays=False,
        use_shadows=True,
        backend="optix",
    )
  elif impl == "cpp":
    cfg.sim.xpu_device = "cpu"
    scene_option = mujoco.MjvOption()
    # Hide the mocap target marker (group 1) from the wrist camera, matching
    # `CameraDevice(enabled_geom_groups=(0, 2))` above.
    scene_option.geomgroup[1] = 0
    cfg.device_layer.devices["camera"] = config.Component(
        sim_device.MujocoCameraDevice,
        camera_name=yam_sim.WRIST_CAM_FULLNAME,
        width=64,
        height=64,
        render_rate_hz=render_rate_hz,
        scene_option=scene_option,
        image_output_name_prefix=yam_sim.WRIST_CAM_FULLNAME,
        rgb_output_name_suffix="_rgb",
    )
  else:
    raise ValueError(f"Unsupported impl {impl!r}; expected 'cpp' or 'warp'.")
  return cfg
