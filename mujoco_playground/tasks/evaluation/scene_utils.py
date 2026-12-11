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

"""Device-agnostic MjSpec and camera attachment helpers for flat_scene."""

from collections.abc import Sequence

import mujoco
from reaf.simulation import torch as sim_device
from reaf.simulation.torch import flat_scene


def add_cameras(
    env_config: flat_scene.Environment,
    device_name: str,
    camera_names: Sequence[str],
    *,
    image_size: tuple[int, int] = (320, 180),
    render_rate_hz: float | None = None,
    render_mode: sim_device.RenderMode = sim_device.RenderMode.RGB,
    scene_option: mujoco.MjvOption | None = None,
) -> None:
  """Binds `BatchedMujocoCameraDevice` and matching observations."""
  if isinstance(camera_names, str):
    raise ValueError(
        "camera_names must be a sequence of camera names, not a bare str."
    )
  if not camera_names:
    return
  width, height = image_size
  env_config.device_layer.devices[device_name] = flat_scene.Component(
      sim_device.BatchedMujocoCameraDevice,
      camera_configs=[
          {"camera_name": c, "output_name": c} for c in camera_names
      ],
      width=width,
      height=height,
      render_rate_hz=render_rate_hz,
      render_mode=render_mode,
      scene_option=scene_option,
  )
  mode_specs = (
      (sim_device.RenderMode.RGB, "rgb", (height, width, 3), "uint8"),
      (sim_device.RenderMode.DEPTH, "depth", (height, width), "float32"),
      (
          sim_device.RenderMode.SEGMENTATION,
          "segmentation",
          (height, width, 2),
          "int32",
      ),
  )
  for camera in camera_names:
    for mode, suffix, shape, dtype in mode_specs:
      if mode in render_mode:
        key = f"{camera}_{suffix}"
        obs = flat_scene.Obs(key).configure(output_shape=shape, dtype=dtype)
        env_config.observation_adapter[key] = flat_scene.ObsGroup(
            terms={key: obs}
        )


def attach(
    env_config: flat_scene.Environment,
    child: mujoco.MjSpec,
    *,
    name: str = "robot",
    frame: str | None = None,
    pos: Sequence[float] = (0.0, 0.0, 0.0),
    quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
) -> str:
  """Attaches `child` to `env_config.base_scene` and returns `f"{name}/"`."""
  if not name or "/" in name:
    raise ValueError(f"name must be non-empty without '/', got {name!r}.")
  base = env_config.base_scene
  if not isinstance(base, mujoco.MjSpec):
    raise ValueError(
        "env_config.base_scene must be a mujoco.MjSpec, got"
        f" {type(base).__name__}."
    )
  parent = base.frame(frame) if frame is not None else base.worldbody
  if parent is None:
    raise ValueError(f"Frame {frame!r} not found in scene.")

  child = child.copy()
  for joint in child.worldbody.find_all("joint"):
    if not joint.name and joint.type == mujoco.mjtJoint.mjJNT_FREE:
      joint.name = f"{joint.parent.name}_freejoint"

  while child.keys:
    child.delete(child.keys[0])

  # TODO(shaves): Replace prefix-string payloads with MjSpec element.custom
  # tags once MJEP #37 lands.
  prefix = f"{name}/"
  mount = parent.add_frame(pos=pos, quat=quat)
  base.attach(child, prefix=prefix, frame=mount)
  return prefix
