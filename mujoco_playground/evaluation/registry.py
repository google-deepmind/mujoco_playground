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
"""Evaluation spec registry for MuJoCo Playground."""

# pylint: disable=unused-import,useless-import-alias

from mujoco_playground._src.evaluation.registry import eval_spec as eval_spec
from mujoco_playground._src.evaluation.registry import EvalRegistry as EvalRegistry
from mujoco_playground._src.evaluation.registry import list_ids as list_ids
from mujoco_playground._src.evaluation.registry import load as load
from mujoco_playground._src.evaluation.registry import register as register
from mujoco_playground._src.evaluation.registry import registry as registry
