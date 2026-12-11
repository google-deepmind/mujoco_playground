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

r"""Evaluation CLI (`playground eval`).

Examples:

  # List registered evals:
  uv run playground eval --registry=my.pkg.evals --list

  # Run an eval with a built-in policy:
  uv run playground eval --registry=my.pkg.evals --eval_id=my_task --episodes=2

  # Run batched GPU evaluation:
  uv run playground eval --registry=my.pkg.evals \
      --eval_id=my_task --episodes=32 --num_envs=16 --device=cuda:0

  # Inspect an eval in MuJoCo Studio:
  uv run playground eval --registry=my.pkg.evals --eval_id=my_task --viewer
"""

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import importlib
import time
from typing import Literal

from absl import app
from absl import flags
import dm_env
from dm_env import specs
from gdm_robotics.interfaces import policy as gdmr_policy
from gdm_robotics.interfaces import types as gdmr_types
from mujoco_playground._src.evaluation import evaluation
from mujoco_playground._src.evaluation import registry as eval_registry
from mujoco_playground._src.evaluation import runner
from mujoco_playground._src.rl import rng
from reaf.simulation import torch as reaf_sim
from reaf.simulation.torch import environment
import torch


class _ActionPolicy(gdmr_policy.Policy[torch.Tensor]):
  """Stateless `gdm_robotics` policy backed by a zero-arg action factory."""

  def __init__(
      self, action_fn: Callable[[], gdmr_types.PyTree[torch.Tensor]]
  ) -> None:
    self._action_fn = action_fn

  def step(
      self,
      timestep: dm_env.TimeStep,
      prev_state: gdmr_types.StateStructure[torch.Tensor] = (),
  ) -> tuple[
      tuple[gdmr_types.PyTree[torch.Tensor], dict[str, torch.Tensor]],
      gdmr_types.StateStructure[torch.Tensor],
  ]:
    del timestep
    return (self._action_fn(), {}), prev_state

  def initial_state(self) -> tuple[()]:
    return ()

  def step_spec(self, timestep_spec: gdmr_types.TimeStepSpec) -> tuple[
      tuple[
          dict[str, gdmr_types.UnboundedArraySpec],
          dict[str, gdmr_types.UnboundedArraySpec],
      ],
      tuple[()],
  ]:
    del timestep_spec
    return (({}, {}), ())


def launch_viewer(
    env: environment.Environment,
    policy: gdmr_policy.Policy[gdmr_types.PolicyDataType],
    *,
    instruction: str = "",
    port: int = 0,
    gfx: str = "web",
) -> None:
  """Launches the MuJoCo Studio viewer for `env` driven by `policy`."""
  viewer = importlib.import_module("reaf.simulation.torch.viewer")
  viewer.launch(
      env,
      policy=policy,
      gfx=gfx,
      http_port=port,
      initial_instruction=instruction,
  )


def _zero_leaf(spec: specs.Array, device: str) -> torch.Tensor:
  dtype = reaf_sim.NUMPY_TO_TORCH_DTYPE[spec.dtype]
  return torch.zeros(spec.shape, dtype=dtype, device=device)


def _random_leaf(
    spec: specs.Array, generator: torch.Generator, device: str
) -> torch.Tensor:
  """Samples a uniform random tensor within `spec` bounds (or `[-1, 1]`)."""
  dtype = reaf_sim.NUMPY_TO_TORCH_DTYPE[spec.dtype]
  sample = torch.rand(
      spec.shape, generator=generator, dtype=torch.float32, device="cpu"
  )
  if isinstance(spec, specs.BoundedArray):
    low = torch.as_tensor(spec.minimum, dtype=torch.float32).broadcast_to(
        spec.shape
    )
    high = torch.as_tensor(spec.maximum, dtype=torch.float32).broadcast_to(
        spec.shape
    )
    low_f = torch.isfinite(low)
    high_f = torch.isfinite(high)
    low = torch.where(low_f, low, torch.where(high_f, high - 1.0, -1.0))
    high = torch.where(high_f, high, torch.where(low_f, low + 1.0, 1.0))
    sample = low + sample * (high - low)
  else:
    sample = sample * 2.0 - 1.0
  return sample.to(device=device, dtype=dtype)


def make_zero_policy(
    env: environment.Environment,
) -> gdmr_policy.Policy[torch.Tensor]:
  """Returns a policy that always outputs zero actions."""
  device = str(env.xpu_device)
  zero_action = gdmr_types.tree_map(
      lambda spec: _zero_leaf(spec, device), env.action_spec()
  )
  return _ActionPolicy(lambda: zero_action)


def make_random_policy(
    env: environment.Environment, *, seed: int = 0
) -> gdmr_policy.Policy[torch.Tensor]:
  """Returns a uniform random policy within `env.action_spec()` bounds."""
  generator = torch.Generator(device="cpu").manual_seed(seed)
  action_spec = env.action_spec()
  device = str(env.xpu_device)

  def _sample() -> gdmr_types.PyTree[torch.Tensor]:
    return gdmr_types.tree_map(
        lambda spec: _random_leaf(spec, generator, device), action_spec
    )

  return _ActionPolicy(_sample)


def format_eval_list(eval_specs: Mapping[str, evaluation.EvalSpec]) -> str:
  """Formats `eval_specs` as an aligned table."""
  ids = sorted(eval_specs)
  if not ids:
    return "(no evaluations registered)"
  id_width = max(len(eval_id) for eval_id in ids)
  return "\n".join(
      f"{eval_id:<{id_width}}  {eval_specs[eval_id].description}".rstrip()
      for eval_id in ids
  )


def format_summary(
    eval_id: str,
    summary: runner.EvalSummary,
    *,
    num_envs: int | None = None,
    wall_time_secs: float | None = None,
) -> str:
  """Formats an `EvalSummary` as aligned `key: value` lines."""
  rows = [
      f"eval_id:             {eval_id}",
      f"episodes:            {summary.episodes}",
  ]
  if num_envs is not None:
    rows.append(f"num_envs:            {num_envs}")
  rows.extend([
      f"success_rate:        {summary.success_rate:.1%}",
      f"failure_rate:        {summary.failure_rate:.1%}",
      f"mean_final_progress: {summary.mean_final_progress:.3f}",
      f"mean_max_progress:   {summary.mean_max_progress:.3f}",
      f"mean_episode_steps:  {summary.mean_episode_steps:.1f}",
  ])
  if wall_time_secs is not None and wall_time_secs > 0:
    total_steps = summary.mean_episode_steps * summary.episodes
    rows.append(
        f"wall_time:           {wall_time_secs:.2f}s"
        f" ({summary.episodes / wall_time_secs:.1f} ep/s,"
        f" {total_steps / wall_time_secs:.0f} steps/s)"
    )
  return "\n".join(rows)


if __name__ == "__main__":
  # Defined here rather than at module scope so that importing this module (as
  # tests do) registers no flags; other CLI modules reuse several flag names.
  _REGISTRY = flags.DEFINE_string(
      "registry",
      "",
      "Optional `module[:attr]` path to an `EvalRegistry` (defaults to"
      " `:REGISTRY` when `:attr` is omitted, or the global registry if empty).",
  )
  _LIST = flags.DEFINE_bool(
      "list", False, "List all registered eval ids and exit."
  )
  _EVAL_ID = flags.DEFINE_string("eval_id", "", "Registered eval id to run.")
  _EPISODES = flags.DEFINE_integer("episodes", 1, "Number of episodes to run.")
  _NUM_ENVS = flags.DEFINE_integer(
      "num_envs",
      1,
      "Number of parallel worlds (`nworld`) to step in a batch. Defaults to"
      " --impl=warp when > 1.",
  )
  _POLICY = flags.DEFINE_enum(
      "policy",
      "zero",
      ["zero", "random"],
      "Dummy policy to run ('zero' or 'random').",
  )
  _SEED = flags.DEFINE_integer("seed", 0, "Global RNG seed for evaluation.")
  _DEVICE = flags.DEFINE_string(
      "device", "cpu", "Torch device override (e.g. 'cpu' or 'cuda:0')."
  )
  _IMPL = flags.DEFINE_enum(
      "impl",
      None,
      ["cpp", "warp"],
      "Optional simulator backend override. Defaults to 'warp' on CUDA or when"
      " --num_envs > 1, and 'cpp' otherwise.",
  )
  _VIEWER = flags.DEFINE_bool(
      "viewer",
      False,
      "Launch the interactive MuJoCo Studio viewer instead of headless"
      " evaluation.",
  )
  _PORT = flags.DEFINE_integer(
      "port", 0, "HTTP port for --viewer (0 picks a free port)."
  )
  _GFX = flags.DEFINE_string(
      "gfx",
      "web",
      'Graphics mode for --viewer ("" for native, "web" for browser).',
  )

  def main(argv: Sequence[str]) -> None:
    del argv  # Unused.
    rng.seed(_SEED.value)
    reg = eval_registry.load(_REGISTRY.value)

    if _LIST.value:
      eval_specs = {
          eval_id: reg.eval_spec(eval_id) for eval_id in reg.list_ids()
      }
      print(format_eval_list(eval_specs))
      return

    eval_id = _EVAL_ID.value
    if not eval_id:
      raise app.UsageError("Pass --list or --eval_id=<id>.")

    num_envs = _NUM_ENVS.value
    if num_envs <= 0:
      raise app.UsageError(f"--num_envs must be positive, got {num_envs}.")
    if _EPISODES.value <= 0:
      raise app.UsageError(
          f"--episodes must be positive, got {_EPISODES.value}."
      )

    eval_spec = reg.eval_spec(eval_id)
    device = _DEVICE.value
    impl_flag = _IMPL.value
    impl: Literal["warp", "cpp"]
    if impl_flag == "cpp":
      impl = "cpp"
    elif impl_flag == "warp":
      impl = "warp"
    elif impl_flag is None:
      impl = "warp" if (device.startswith("cuda") or num_envs > 1) else "cpp"
    else:
      raise ValueError(f"Unsupported impl: {impl_flag!r}.")
    if num_envs > 1 and impl == "cpp":
      raise app.UsageError(
          "--impl=cpp only supports --num_envs=1; pass --impl=warp (or omit"
          " --impl) for batched evaluation."
      )

    print(
        f"Building {eval_spec.id} (nworld={num_envs}, device={device},"
        f" impl={impl})..."
    )
    env = evaluation.build_env(
        eval_spec, nworld=num_envs, device=device, impl=impl
    )
    if _POLICY.value == "random":
      policy = make_random_policy(env, seed=_SEED.value)
    else:
      policy = make_zero_policy(env)

    if _VIEWER.value:
      launch_viewer(
          env,
          policy,
          instruction=eval_spec.description,
          port=_PORT.value,
          gfx=_GFX.value,
      )
      return

    t0 = time.perf_counter()
    summary = runner.run_episodes(
        env,
        policy,
        episodes=_EPISODES.value,
    )
    wall_time_secs = time.perf_counter() - t0
    print()
    print(
        format_summary(
            eval_spec.id,
            summary,
            num_envs=num_envs,
            wall_time_secs=wall_time_secs,
        )
    )

  app.run(main)
