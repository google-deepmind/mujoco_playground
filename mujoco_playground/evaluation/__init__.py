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

"""Public evaluation contract for MuJoCo Playground."""

# pylint: disable=unused-import,useless-import-alias

from mujoco_playground._src.evaluation.composition import compose as compose
from mujoco_playground._src.evaluation.composition import EmbodimentFn as EmbodimentFn
from mujoco_playground._src.evaluation.composition import SceneFn as SceneFn
from mujoco_playground._src.evaluation.composition import TaskFn as TaskFn
from mujoco_playground._src.evaluation.evaluation import add_eval_metrics as add_eval_metrics
from mujoco_playground._src.evaluation.evaluation import build_env as build_env
from mujoco_playground._src.evaluation.evaluation import ConfigFn as ConfigFn
from mujoco_playground._src.evaluation.evaluation import EVAL_KEY_BASENAME as EVAL_KEY_BASENAME
from mujoco_playground._src.evaluation.evaluation import EvalContractError as EvalContractError
from mujoco_playground._src.evaluation.evaluation import EvalMetrics as EvalMetrics
from mujoco_playground._src.evaluation.evaluation import EvalSpec as EvalSpec
from mujoco_playground._src.evaluation.evaluation import FAILURE_KEY as FAILURE_KEY
from mujoco_playground._src.evaluation.evaluation import get_episode_metrics as get_episode_metrics
from mujoco_playground._src.evaluation.evaluation import get_feature_keys as get_feature_keys
from mujoco_playground._src.evaluation.evaluation import MAX_PROGRESS_KEY as MAX_PROGRESS_KEY
from mujoco_playground._src.evaluation.evaluation import MetricFn as MetricFn
from mujoco_playground._src.evaluation.evaluation import MetricSource as MetricSource
from mujoco_playground._src.evaluation.evaluation import PROGRESS_KEY as PROGRESS_KEY
from mujoco_playground._src.evaluation.evaluation import SUCCESS_KEY as SUCCESS_KEY
from mujoco_playground._src.evaluation.evaluation import validate_eval_env as validate_eval_env
