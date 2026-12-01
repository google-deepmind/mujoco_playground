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

"""Scene configuration for the Dyna Robotics Taku mobile manipulator.

Loads the Taku MJCF model from MuJoCo Menagerie.
"""

import mujoco
from mujoco_playground import asset
from mujoco_playground.robots.dyna_taku.sim import constant


def taku() -> mujoco.MjSpec:
  """Returns the Dyna Taku MjSpec from MuJoCo Menagerie.

  Preserves the upstream Menagerie joints, 31 actuators, DynaClaw gripper
  coupling constraints, cameras, sensor sites, solver options, and ``home``
  keyframe.

  Returns:
    The Dyna Taku robot ``MjSpec``.
  """
  return asset.get(constant.TAKU_XML_URI).spec()
