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

"""Mesh catalog and preprocessing helpers for YAM multi-object pick tasks."""

from collections.abc import Sequence
import functools

import mujoco
from mujoco_playground import asset
import numpy as np
from reaf.simulation import torch as sim_device

_ALOHA_ASSETS = "github:google-deepmind/aloha_sim/aloha_sim/assets"
_MAX_OBJECT_HEIGHT = 0.09

# 110 single-body YCB, GSO, EDR, and MuJoCo scanned meshes under `aloha_sim`.
DEFAULT_MESHES = (
    "edr/pen/model.xml",
    "mujoco/Marker/cap.xml",
    "mujoco/Marker/marker.xml",
    "ycb/003_cracker_box/google_64k/model.xml",
    "ycb/004_sugar_box/google_64k/model.xml",
    "ycb/005_tomato_soup_can/google_64k/model.xml",
    "ycb/006_mustard_bottle/google_64k/model.xml",
    "ycb/007_tuna_fish_can/google_64k/model.xml",
    "ycb/008_pudding_box/google_64k/model.xml",
    "ycb/009_gelatin_box/google_64k/model.xml",
    "ycb/010_potted_meat_can/google_64k/model.xml",
    "ycb/011_banana/google_64k/model.xml",
    "ycb/012_strawberry/google_64k/model.xml",
    "ycb/013_apple/google_64k/model.xml",
    "ycb/014_lemon/google_64k/model.xml",
    "ycb/015_peach/google_64k/model.xml",
    "ycb/016_pear/google_64k/model.xml",
    "ycb/017_orange/google_64k/model.xml",
    "ycb/018_plum/google_64k/model.xml",
    "ycb/021_bleach_cleanser/google_64k/model.xml",
    "ycb/022_windex_bottle/google_64k/model.xml",
    "ycb/024_bowl/google_64k/model.xml",
    "ycb/025_mug/google_64k/model.xml",
    "ycb/026_sponge/google_64k/model.xml",
    "ycb/030_fork/google_64k/model.xml",
    "ycb/031_spoon/google_64k/model.xml",
    "ycb/032_knife/google_64k/model.xml",
    "ycb/033_spatula/google_64k/model.xml",
    "ycb/035_power_drill/google_64k/model.xml",
    "ycb/037_scissors/google_64k/model.xml",
    "ycb/038_padlock/google_64k/model.xml",
    "ycb/040_large_marker/google_64k/model.xml",
    "ycb/042_adjustable_wrench/google_64k/model.xml",
    "ycb/043_phillips_screwdriver/google_64k/model.xml",
    "ycb/044_flat_screwdriver/google_64k/model.xml",
    "ycb/048_hammer/google_64k/model.xml",
    "ycb/050_medium_clamp/google_64k/model.xml",
    "ycb/051_large_clamp/google_64k/model.xml",
    "ycb/052_extra_large_clamp/google_64k/model.xml",
    "ycb/055_baseball/google_64k/model.xml",
    "ycb/056_tennis_ball/google_64k/model.xml",
    "ycb/057_racquetball/google_64k/model.xml",
    "ycb/058_golf_ball/google_64k/model.xml",
    "ycb/061_foam_brick/google_64k/model.xml",
    "ycb/062_dice/google_64k/model.xml",
    "ycb/063-a_marbles/google_64k/model.xml",
    "ycb/063-b_marbles/google_64k/model.xml",
    "ycb/065-a_cups/google_64k/model.xml",
    "ycb/065-b_cups/google_64k/model.xml",
    "ycb/065-c_cups/google_64k/model.xml",
    "ycb/065-d_cups/google_64k/model.xml",
    "ycb/065-e_cups/google_64k/model.xml",
    "ycb/065-f_cups/google_64k/model.xml",
    "ycb/065-g_cups/google_64k/model.xml",
    "ycb/065-h_cups/google_64k/model.xml",
    "ycb/065-i_cups/google_64k/model.xml",
    "ycb/065-j_cups/google_64k/model.xml",
    "ycb/070-b_colored_wood_blocks/google_64k/model.xml",
    "gso/3M_Vinyl_Tape_Green_1_x_36_yd/model.xml",
    "gso/ACE_Coffee_Mug_Kristen_16_oz_cup/model.xml",
    "gso/Android_Figure_Orange/model.xml",
    "gso/Android_Figure_Panda/model.xml",
    "gso/BABY_CAR/model.xml",
    "gso/BIA_Porcelain_Ramekin_With_Glazed_Rim_35_45_oz_cup/model.xml",
    "gso/Big_Dot_Aqua_Pencil_Case/model.xml",
    "gso/Brother_Printing_Cartridge_PC501/model.xml",
    "gso/COAST_GUARD_BOAT/model.xml",
    "gso/Central_Garden_Flower_Pot_Goo_425/model.xml",
    "gso/Cole_Hardware_Bowl_Scirocco_YellowBlue/model.xml",
    "gso/Cole_Hardware_Butter_Dish_Square_Red/model.xml",
    "gso/Cole_Hardware_Hammer_Black/model.xml",
    "gso/Cole_Hardware_Mini_Honey_Dipper/model.xml",
    "gso/Cole_Hardware_School_Bell_Solid_Brass_38/model.xml",
    "gso/Craftsman_Grip_Screwdriver_Phillips_Cushion/model.xml",
    "gso/Crayola_Crayons_24_count/model.xml",
    "gso/Crosley_Alarm_Clock_Vintage_Metal/model.xml",
    "gso/Diamond_Visions_Scissors_Red/model.xml",
    "gso/Ecoforms_Cup_B4_SAN/model.xml",
    (
        "gso/Epson_LabelWorks_LC4WBN9_Tape_reel_labels_047_x_295_Roll"
        "_Black_on_White/model.xml"
    ),
    "gso/Granimals_20_Wooden_ABC_Blocks_Wagon/model.xml",
    "gso/HELICOPTER/model.xml",
    "gso/HeavyDuty_Flashlight/model.xml",
    "gso/JBL_Charge_Speaker_portable_wireless_wired_Green/model.xml",
    "gso/Kingston_DT4000MR_G2_Management_Ready_USB_64GB/model.xml",
    "gso/Kotobuki_Saucer_Dragon_Fly/model.xml",
    "gso/MINI_EXCAVATOR/model.xml",
    "gso/MINI_ROLLER/model.xml",
    "gso/Magnifying_Glassassrt/model.xml",
    (
        "gso/Nescafe_Tasters_Choice_Instant_Coffee_Decaf_House_Blend_"
        "Light_7_oz/model.xml"
    ),
    (
        "gso/Nestle_Nesquik_Chocolate_Powder_Flavored_Milk_Additive_1"
        "09_Oz_Canister/model.xml"
    ),
    "gso/Nikon_1_AW1_w11275mm_Lens_Silver/model.xml",
    "gso/Nintendo_Mario_Action_Figure/model.xml",
    "gso/OXO_Cookie_Spatula/model.xml",
    "gso/OXO_Soft_Works_Can_Opener_SnapLock/model.xml",
    "gso/Polar_Herring_Fillets_Smoked_Peppered_705_oz_total/model.xml",
    "gso/Razer_Abyssus_Ambidextrous_Gaming_Mouse/model.xml",
    "gso/Razer_Taipan_White_Ambidextrous_Gaming_Mouse/model.xml",
    "gso/Room_Essentials_Mug_White_Yellow/model.xml",
    "gso/SCHOOL_BUS/model.xml",
    "gso/SNAIL_MEASURING_TAPE/model.xml",
    "gso/Schleich_Allosaurus/model.xml",
    "gso/Seagate_1TB_Backup_Plus_portable_drive_Blue/model.xml",
    "gso/Shurtape_30_Day_Removal_UV_Delct_15/model.xml",
    "gso/Snack_Catcher_Snack_Dispenser/model.xml",
    "gso/Star_Wars_Rogue_Squadron_Nintendo_64/model.xml",
    "gso/TURBOPROP_AIRPLANE_WITH_PILOT/model.xml",
    "gso/Threshold_Bamboo_Ceramic_Soap_Dish/model.xml",
    "gso/Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White/model.xml",
    "gso/Threshold_Ramekin_White_Porcelain/model.xml",
    "gso/Wilton_Pearlized_Sugar_Sprinkles_525_oz_Gold/model.xml",
)


def _collision_aabb(
    model: mujoco.MjModel,
) -> tuple[np.ndarray, np.ndarray] | None:
  """Returns `(min_xyz, max_xyz)` across collision geoms, or None if none."""
  mj_data = mujoco.MjData(model)
  mujoco.mj_forward(model, mj_data)
  mins: list[np.ndarray] = []
  maxs: list[np.ndarray] = []
  for gid in range(model.ngeom):
    if model.geom_contype[gid] == 0 and model.geom_conaffinity[gid] == 0:
      continue
    rot = mj_data.geom_xmat[gid].reshape(3, 3)
    center = mj_data.geom_xpos[gid] + rot @ model.geom_aabb[gid, :3]
    half = np.abs(rot) @ model.geom_aabb[gid, 3:]
    mins.append(center - half)
    maxs.append(center + half)
  if not mins:
    return None
  return np.min(mins, axis=0), np.max(maxs, axis=0)


def _lay_flat_and_recenter(spec: mujoco.MjSpec) -> float:
  """Rotates tall models, recenters CoM, and returns resting height `rest_z`."""
  body = spec.worldbody.first_body()
  if body.explicitinertial:
    raise ValueError(
        f"Body {body.name!r} uses explicit <inertial>; unsupported."
    )
  if body.frames:
    raise ValueError(f"Body {body.name!r} has nested <frame>s; unsupported.")
  body.pos = [0.0, 0.0, 0.0]
  body.quat = [1.0, 0.0, 0.0, 0.0]
  body.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
  model = spec.copy().compile()
  center = np.asarray(model.body_ipos[1], dtype=np.float64).copy()
  aabb = _collision_aabb(model)
  rot_quat = np.array([1.0, 0.0, 0.0, 0.0])
  if aabb is not None:
    mins, maxs = aabb
    spans = maxs - mins
    if spans[2] > _MAX_OBJECT_HEIGHT and min(spans[0], spans[1]) < spans[2]:
      half_sqrt2 = float(np.sqrt(0.5))
      rot_quat = (
          np.array([half_sqrt2, 0.0, half_sqrt2, 0.0])
          if spans[0] <= spans[1]
          else np.array([half_sqrt2, half_sqrt2, 0.0, 0.0])
      )
      rot_center = np.zeros(3)
      mujoco.mju_rotVecQuat(rot_center, center, rot_quat)
      center = rot_center
      for geom in body.geoms:
        if geom.alt.type != mujoco.mjtOrientation.mjORIENTATION_QUAT:
          geom_quat = np.array(
              mujoco.MjSpec.resolve_orientation(
                  spec.compiler.degree, spec.compiler.eulerseq, geom.alt
              ),
              dtype=np.float64,
          )
          geom.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
        else:
          geom_quat = np.asarray(geom.quat, dtype=np.float64).copy()
        mujoco.mju_normalize4(geom_quat)
        new_pos = np.zeros(3)
        new_quat = np.zeros(4)
        mujoco.mju_rotVecQuat(
            new_pos, np.asarray(geom.pos, dtype=np.float64), rot_quat
        )
        mujoco.mju_mulQuat(new_quat, rot_quat, geom_quat)
        geom.pos = list(new_pos)
        geom.quat = list(new_quat)
  for geom in body.geoms:
    geom.pos = list(np.asarray(geom.pos) - center)
  if aabb is None:
    return 0.0
  mins, maxs = aabb
  rot_mat = np.zeros(9)
  mujoco.mju_quat2Mat(rot_mat, rot_quat)
  r2 = rot_mat.reshape(3, 3)[2]
  z_min = float(
      r2 @ (0.5 * (mins + maxs))
      - np.abs(r2) @ (0.5 * (maxs - mins))
      - center[2]
  )
  return max(-z_min, 0.0)


@functools.cache
def _aloha_asset(rel_path: str) -> tuple[sim_device.MultiAsset, float]:
  """Loads an `aloha_sim` XML, strips joints/sites, returns `(asset, rest_z)`."""
  spec = asset.get(f"{_ALOHA_ASSETS}/{rel_path}").spec()
  for elem in [*spec.joints, *spec.sites]:
    spec.delete(elem)
  rest_z = _lay_flat_and_recenter(spec)
  return sim_device.MultiAsset(spec=spec), rest_z


def make_assets(
    meshes: Sequence[str] = DEFAULT_MESHES,
) -> tuple[Sequence[sim_device.MultiAsset], tuple[float, ...]]:
  """Builds `(assets, rest_z_table)` for `MultiAssetDevice`."""
  loaded = [_aloha_asset(mesh_path) for mesh_path in meshes]
  if not loaded:
    raise ValueError("At least one object asset must be enabled.")
  assets, rest_zs = zip(*loaded, strict=True)
  return assets, rest_zs
