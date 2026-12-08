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

"""Evaluation contract for reaf-sim environments backed by `TaskLayer.metrics`.

The contract is one rule: `EvalSpec.config_fn()` returns a
`flat_scene.Environment` whose `task_layer.metrics` defines `"eval/success"`
(plus optional `"eval/failure"`, `"eval/progress"`, and `"eval/max_progress"`).

Callers own the rollout loop (RL, VLA RPC servers, agentic tools, or Studio)
and pull reduced episode outcomes via `get_episode_metrics()` on
`StepType.LAST` before reset.
"""

from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
from typing import Literal

from reaf.simulation.torch import environment
from reaf.simulation.torch import flat_scene
import torch

# Lazy factory returning an eval-ready `flat_scene.Environment` config.
ConfigFn = Callable[[], flat_scene.Environment]

# Per-step metric function over `TaskLayer` features returning a `(nworld,)`
# bool or float tensor.
MetricFn = Callable[[Mapping[str, torch.Tensor]], torch.Tensor]

# Either a feature-key string or a `MetricFn` callable (matching
# `flat_scene.Metric`).
MetricSource = str | MetricFn

# Standard metric keys read by evaluation consumers.
EVAL_KEY_BASENAME = "eval"
SUCCESS_KEY = f"{EVAL_KEY_BASENAME}/success"
FAILURE_KEY = f"{EVAL_KEY_BASENAME}/failure"
PROGRESS_KEY = f"{EVAL_KEY_BASENAME}/progress"
MAX_PROGRESS_KEY = f"{EVAL_KEY_BASENAME}/max_progress"


class EvalContractError(ValueError):
  """A built environment breaks the evaluation contract."""


@dataclasses.dataclass(frozen=True)
class EvalSpec:
  """Registrable specification of one evaluatable environment.

  `config_fn` is the single source of truth for both `eval/*` metrics and eval
  conditions (such as clean vs. noisy observations). It is called lazily only
  when the environment is built.

  Attributes:
    id: Unique identifier for this eval (e.g. `"SO101PickCube"`).
    config_fn: Zero-arg factory returning an eval-ready `flat_scene.Environment`
      config whose `task_layer.metrics` defines `"eval/success"`.
    description: Human-readable summary of the eval (never fed to policies).
  """

  id: str
  config_fn: ConfigFn
  description: str = ""


@dataclasses.dataclass(frozen=True)
class EvalMetrics:
  """Summary of one completed evaluation episode.

  Attributes:
    success: Whether the episode ended in a successful state without failure.
    failure: Whether an unrecoverable failure occurred at any point.
    final_progress: Progress in `[0, 1]` at the final step.
    max_progress: Peak progress in `[0, 1]` reached during the episode.
  """

  success: bool
  failure: bool
  final_progress: float
  max_progress: float


def _resolve_source(
    features: Mapping[str, torch.Tensor], source: MetricSource
) -> torch.Tensor:
  val = features[source] if isinstance(source, str) else source(features)
  return val.reshape(-1)


def _eval_binary(
    features: Mapping[str, torch.Tensor], *, source: MetricSource
) -> torch.Tensor:
  return (_resolve_source(features, source) > 0).to(torch.float32)


def _eval_progress(
    features: Mapping[str, torch.Tensor], *, source: MetricSource
) -> torch.Tensor:
  return _resolve_source(features, source).to(torch.float32)


def add_eval_metrics(
    cfg: flat_scene.Environment,
    *,
    success: MetricSource | None = None,
    failure: MetricSource | None = None,
    progress: MetricSource | None = None,
    feature_prefix: str | None = None,
) -> flat_scene.Environment:
  """Wires standard `eval/*` metrics onto `cfg.task_layer.metrics`.

  Only the provided signals are registered; every string feature key is
  required and validated by `build_env()`. Passing `feature_prefix="foo"`
  defaults any omitted signal to `"foo/success"`, `"foo/failure"`, and
  `"foo/progress"`, all three of which must exist on the built environment.

  `eval/success` uses `reduce="last"` (terminal success; tasks wanting anytime
  success should add a success termination) and `eval/failure` latches via
  `reduce="max"`. `get_episode_metrics()` enforces `failure => not success` and
  defaults omitted progress metrics to `float(success)`.

  Args:
    cfg: Environment config to mutate and return.
    success: Feature key or callable deciding boolean success (`> 0`).
    failure: Optional feature key or callable deciding unrecoverable failure (`>
      0`, latched via `reduce="max"`).
    progress: Optional feature key or callable giving scalar progress in `[0,
      1]`. Wires both `eval/progress` and `eval/max_progress` when set.
    feature_prefix: Optional feature-key prefix supplying required
      `"<feature_prefix>/{success,failure,progress}"` defaults for any omitted
      signal.

  Returns:
    `cfg`, with `eval/*` metrics wired into `cfg.task_layer.metrics`.

  Raises:
    ValueError: If `eval/success` already exists on `cfg`, or neither `success`
      nor `feature_prefix` is provided.
  """
  metrics = cfg.task_layer.metrics
  if SUCCESS_KEY in metrics:
    raise ValueError(
        f"Config already defines {SUCCESS_KEY!r}; refusing to overwrite it."
    )
  if success is None and feature_prefix is None:
    raise ValueError(
        "Provide either `success` or `feature_prefix` to add_eval_metrics."
    )

  if feature_prefix is not None:
    success = f"{feature_prefix}/success" if success is None else success
    failure = f"{feature_prefix}/failure" if failure is None else failure
    progress = f"{feature_prefix}/progress" if progress is None else progress

  assert success is not None
  metrics[SUCCESS_KEY] = flat_scene.Metric(
      _eval_binary, reduce="last", source=success
  )
  if failure is not None and FAILURE_KEY not in metrics:
    metrics[FAILURE_KEY] = flat_scene.Metric(
        _eval_binary, reduce="max", source=failure
    )
  if progress is not None:
    if PROGRESS_KEY not in metrics:
      metrics[PROGRESS_KEY] = flat_scene.Metric(
          _eval_progress, reduce="last", source=progress
      )
    if MAX_PROGRESS_KEY not in metrics:
      metrics[MAX_PROGRESS_KEY] = flat_scene.Metric(
          _eval_progress, reduce="max", source=progress
      )
  return cfg


def get_feature_keys(env: environment.Environment) -> set[str]:
  """Returns all feature keys exposed by `env` (devices and task layer)."""
  return set(
      env.task_layer.features_spec(env.device_layer.measurements_spec()).keys()
  )


def validate_eval_env(env: environment.Environment) -> None:
  """Checks that `env.task_layer` exposes the required `eval/success` metric."""
  mask = torch.ones(env.nworld, dtype=torch.bool, device=env.xpu_device)
  metrics = env.task_layer.get_episode_metrics(mask)
  if SUCCESS_KEY not in metrics:
    raise EvalContractError(
        f"Environment is missing required eval metric {SUCCESS_KEY!r}. Define"
        " it in `cfg.task_layer.metrics` (e.g. via `add_eval_metrics()`)."
        f" Available metrics: {sorted(metrics)}."
    )


def _required_feature_keys(cfg: flat_scene.Environment) -> list[str]:
  """Collects required string feature keys declared on `eval/*` metrics."""
  required_keys: list[str] = []
  for metric_key in (SUCCESS_KEY, FAILURE_KEY, PROGRESS_KEY, MAX_PROGRESS_KEY):
    term = cfg.task_layer.metrics.get(metric_key)
    if term is None or term.func not in (_eval_binary, _eval_progress):
      continue
    source = term.params.get("source")
    if isinstance(source, str) and source not in required_keys:
      required_keys.append(source)
  return required_keys


def build_env(
    eval_spec: EvalSpec,
    *,
    nworld: int | None = None,
    device: str | None = None,
    impl: Literal["warp", "cpp"] | None = None,
) -> environment.Environment:
  """Builds and validates the reaf-sim environment for `eval_spec`.

  Applies only the explicit `Sim` overrides (`nworld`, `device`, `impl`),
  leaving observation noise, domain randomization, and eval metrics owned by
  `eval_spec.config_fn`.

  Args:
    eval_spec: Specification whose `config_fn` builds the eval config.
    nworld: Optional override for `cfg.sim.nworld`.
    device: Optional override for `cfg.sim.xpu_device` (e.g. `"cpu"`, `"cuda"`).
    impl: Optional override for `cfg.sim.impl` (`"cpp"` or `"warp"`).

  Returns:
    The built reaf-sim environment with validated `eval/*` metrics.

  Raises:
    EvalContractError: If the built environment lacks a required eval feature
      or `eval/success` metric.
  """
  cfg = eval_spec.config_fn()
  if nworld is not None:
    cfg.sim.nworld = nworld
  if device is not None:
    cfg.sim.xpu_device = device
  if impl is not None:
    cfg.sim.impl = impl

  required_keys = _required_feature_keys(cfg)
  env = flat_scene.build_env(cfg)
  available = get_feature_keys(env)
  missing = [key for key in required_keys if key not in available]
  if missing:
    raise EvalContractError(
        f"Environment is missing required eval feature(s) {missing!r}."
        f" Available features: {sorted(available)}."
    )
  validate_eval_env(env)
  return env


def get_episode_metrics(
    env: environment.Environment,
    done_mask: torch.Tensor | bool | None = None,
) -> EvalMetrics:
  """Reads reduced single-episode `eval/*` metrics from `env.task_layer`.

  Call on `StepType.LAST` before the world resets. Enforces `failure => not
  success` on the returned `EvalMetrics` and defaults omitted `eval/progress`
  (and `eval/max_progress`) to `float(success)`.

  For multi-world batched rollouts where multiple worlds finish on the same
  step, calling `env.task_layer.get_episode_metrics(done_mask)` directly
  returns raw 0-D batch means without masking `eval/success` by latched
  `eval/failure`. When any finished world failed, read each finished world
  individually with a one-hot mask to enforce `failure => not success`.

  Args:
    env: Built reaf-sim environment exposing `eval/success`.
    done_mask: Boolean mask selecting the single finished world (`bool` or
      `(nworld,)` tensor). Defaults to all worlds when `env.nworld == 1`.

  Returns:
    `EvalMetrics` for the selected finished episode.

  Raises:
    ValueError: If `done_mask` has the wrong shape or does not select exactly
      one world.
    EvalContractError: If `env` does not expose `eval/success`.
  """
  if done_mask is None:
    mask = torch.ones(env.nworld, dtype=torch.bool, device=env.xpu_device)
  elif isinstance(done_mask, bool):
    if env.nworld != 1:
      raise ValueError(
          f"bool done_mask requires env.nworld == 1, got {env.nworld}."
      )
    mask = torch.tensor([done_mask], dtype=torch.bool, device=env.xpu_device)
  else:
    mask = done_mask.reshape(-1).to(device=env.xpu_device, dtype=torch.bool)

  if mask.shape != (env.nworld,):
    raise ValueError(
        f"Expected done_mask of shape ({env.nworld},), got {tuple(mask.shape)}."
    )
  n_selected = int(mask.sum().item())
  if n_selected != 1:
    raise ValueError(
        "get_episode_metrics expects done_mask to select exactly 1 world,"
        f" got {n_selected}."
    )

  ep = env.task_layer.get_episode_metrics(mask)
  if SUCCESS_KEY not in ep:
    raise EvalContractError(
        f"Environment is missing required eval metric {SUCCESS_KEY!r}. Define"
        " it in `cfg.task_layer.metrics` (e.g. via `add_eval_metrics()`)."
        f" Available metrics: {sorted(ep)}."
    )
  succ = float(ep[SUCCESS_KEY].item())
  fail = float(ep[FAILURE_KEY].item()) if FAILURE_KEY in ep else 0.0
  failure = fail > 0.5
  success = (succ > 0.5) and not failure
  prog = (
      float(ep[PROGRESS_KEY].item()) if PROGRESS_KEY in ep else float(success)
  )
  max_prog = (
      float(ep[MAX_PROGRESS_KEY].item()) if MAX_PROGRESS_KEY in ep else prog
  )
  return EvalMetrics(
      success=success,
      failure=failure,
      final_progress=prog,
      max_progress=max_prog,
  )
