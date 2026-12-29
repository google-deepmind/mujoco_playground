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

"""Scene builders and attachment helpers for the Robotiq 2F-85 gripper."""

import mujoco
from mujoco_playground import asset
from mujoco_playground.robots.robotiq_2f85.sim import constant


# TODO(b/601519912): Deduplicate with robots/so101 and robots/yam.
def _name_unnamed_geoms(spec: mujoco.MjSpec) -> mujoco.MjSpec:
  """Ensures all geoms have names so they receive prefixes when attached."""
  for body in spec.bodies:
    for i, geom in enumerate(body.geoms):
      if not geom.name:
        geom.name = f"{body.name}_geom_{i}"
  return spec


def robotiq_2f85(
    *,
    tcp_offset_z: float = constant.DEFAULT_TCP_OFFSET_Z,
) -> mujoco.MjSpec:
  """Loads the Menagerie Robotiq 2F-85 gripper spec prepared for composition."""
  spec = _name_unnamed_geoms(asset.get(constant.ROBOTIQ_2F85_XML_URI).spec())
  pinch = spec.site("pinch")
  if pinch is None:
    raise ValueError("Gripper site not found: pinch")
  pinch.name = constant.PINCH_SITE_NAME
  pinch.pos = [0.0, 0.0, tcp_offset_z]
  return spec


def attach_robotiq_2f85(
    spec: mujoco.MjSpec,
    site: mujoco.MjsSite,
    *,
    prefix: str = "",
    tcp_offset_z: float = constant.DEFAULT_TCP_OFFSET_Z,
) -> None:
  """Attaches a Robotiq 2F-85 gripper to `site` on `spec` with `prefix`.

  `spec.attach` keeps the parent's `<option>` settings, so callers should set
  `cone=mujoco.mjtCone.mjCONE_ELLIPTIC` and `impratio=10` on `spec` to match
  Menagerie's `2f85.xml`.
  """
  spec.attach(
      robotiq_2f85(tcp_offset_z=tcp_offset_z),
      prefix=prefix,
      site=site,
  )
