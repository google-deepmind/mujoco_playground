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

"""Taku example scene with two front-loading appliances."""

import math

import mujoco
from mujoco_playground.robots.dyna_taku.sim import constant
from mujoco_playground.robots.dyna_taku.sim import scene

_STEEL = (0.56, 0.59, 0.61, 1)
_TRIM = (0.07, 0.09, 0.11, 1)
_DRUM_RADIUS = 0.25
_OPEN_ANGLE = math.radians(105)


def _add_appliance(
    spec: mujoco.MjSpec,
    name: str,
    y: float,
    side: int,
    color: tuple[float, float, float, float],
) -> None:
  """Builds a drum facing -X with a door hinged on the outer edge."""
  case = spec.worldbody.add_body(name=name, pos=[0.8, y, 0.64])
  box = mujoco.mjtGeom.mjGEOM_BOX
  cylinder = mujoco.mjtGeom.mjGEOM_CYLINDER
  along_x = [math.sqrt(0.5), 0, math.sqrt(0.5), 0]
  for sign in (-1, 1):
    case.add_geom(
        type=box,
        pos=[0.34, sign * 0.33, -0.12],
        size=[0.34, 0.05, 0.52],
        rgba=color,
    )
  case.add_geom(
      type=box, pos=[0.34, 0, -0.46], size=[0.34, 0.28, 0.18], rgba=color
  )
  case.add_geom(
      type=box, pos=[0.34, 0, 0.34], size=[0.34, 0.28, 0.06], rgba=color
  )
  case.add_geom(
      type=box, pos=[0.34, 0, 0.47], size=[0.34, 0.38, 0.07], rgba=_TRIM
  )
  case.add_geom(
      type=cylinder,
      pos=[-0.016, 0.22, 0.47],
      quat=along_x,
      size=[0.042, 0.016, 0],
      rgba=_STEEL,
  )
  case.add_geom(
      name=f"{name}_back",
      type=cylinder,
      pos=[0.66, 0, 0],
      quat=along_x,
      size=[0.28, 0.02, 0],
      rgba=_STEEL,
  )
  # Each convex sector extends from the drum opening to the square case.
  # A multiple of eight puts sector boundaries at all four corners.
  segments = 24
  for j in range(segments):
    vertices = []
    for edge in (j, j + 1):
      angle = math.tau * edge / segments
      dy, dz = math.cos(angle), math.sin(angle)
      for radius in (_DRUM_RADIUS, 0.28 / max(abs(dy), abs(dz))):
        for x in (0.0, 0.64):
          vertices.extend((x, radius * dy, radius * dz))
    mesh = f"{name}_sector_{j}"
    spec.add_mesh(name=mesh, uservert=vertices)
    case.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, rgba=_STEEL)

  door = case.add_body(name=f"{name}_door", pos=[-0.04, side * 0.30, 0])
  door.add_joint(
      name=f"{name}_hinge",
      type=mujoco.mjtJoint.mjJNT_HINGE,
      axis=[0, 0, -side],
      range=[0, math.radians(115)],
      limited=True,
      damping=0.45,
  )
  door.add_geom(
      type=cylinder,
      pos=[0, -side * 0.30, 0],
      quat=along_x,
      size=[0.3, 0.022, 0],
      mass=3,
      rgba=[0.21, 0.35, 0.43, 0.48],
  )
  door.add_geom(
      name=f"{name}_handle",
      type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      pos=[-0.053, -side * 0.56, 0],
      size=[0.019, 0.083, 0],
      mass=0.15,
      rgba=_TRIM,
  )
  for sign in (-1, 1):
    door.add_geom(
        type=cylinder,
        pos=[-0.034, -side * 0.56, sign * 0.083],
        quat=along_x,
        size=[0.018, 0.02, 0],
        mass=0.03,
        rgba=_STEEL,
    )


def laundry_scene() -> mujoco.MjSpec:
  """Returns Taku between two front loaders with both doors open at home."""
  spec = scene.taku()
  world = spec.worldbody
  world.add_light(
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
      pos=[-1, -1, 3],
      dir=[0.4, 0.4, -1],
      diffuse=[0.46, 0.45, 0.42],
      ambient=[0.23, 0.23, 0.24],
  )
  world.add_geom(
      name="floor",
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      size=[0, 0, 0.05],
      rgba=[0.74, 0.73, 0.70, 1],
  )
  _add_appliance(spec, "washer", 0.44, 1, (0.9, 0.89, 0.85, 1))
  _add_appliance(spec, "dryer", -0.44, -1, (0.20, 0.24, 0.28, 1))
  # Preserve all robot positions and controls in the Menagerie keyframe.
  home = spec.key(constant.HOME_KEYFRAME)
  home.qpos = [*home.qpos, _OPEN_ANGLE, _OPEN_ANGLE]
  return spec
