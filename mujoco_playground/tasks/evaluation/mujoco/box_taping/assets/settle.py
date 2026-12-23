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
"""Elastic settling helper and CLI for regenerating `home` keyframe XMLs."""

from collections.abc import Sequence
from typing import Unpack

from absl import app
from absl import flags
from etils import epath
import mujoco
from mujoco_playground.tasks.evaluation.mujoco.box_taping import config as cfg_mod
from mujoco_playground.tasks.evaluation.mujoco.box_taping import scene as scene_mod
import numpy as np


def _validate_settle_steps(settle_steps: int) -> None:
  if (
      isinstance(settle_steps, bool)
      or not isinstance(settle_steps, int)
      or settle_steps <= 0
  ):
    raise ValueError(
        f"settle_steps must be a positive integer, got {settle_steps!r}."
    )


def settle_elastic_home(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    settle_steps: int = 1000,
) -> np.ndarray:
  """Settles with nonzero yield entries inflated, then resets plastic/lambda."""
  _validate_settle_steps(settle_steps)
  saved_yield = np.asarray(model.flex_yield, dtype=np.float64).copy()
  for fid in range(model.nflex):
    if int(model.flex_plasticmode[fid]) != 0:
      for ci in range(model.flex_yield.shape[1]):
        if saved_yield[fid, ci] > 0.0:
          model.flex_yield[fid, ci] = 1.0e6
  damp_until = int(0.75 * settle_steps)
  try:
    for si in range(settle_steps):
      mujoco.mj_step(model, data)
      if si < damp_until and (si + 1) % 50 == 0:
        data.qvel *= 0.5
    qpos = np.asarray(data.qpos, dtype=np.float64).copy()
  finally:
    model.flex_yield[:] = saved_yield
  ctrl_saved = np.asarray(data.ctrl, dtype=np.float64).copy()
  mujoco.mj_resetData(model, data)
  data.qpos[:] = qpos
  if model.nu > 0:
    data.ctrl[:] = ctrl_saved
  mujoco.mj_forward(model, data)
  return qpos


def format_home_key_xml(qpos: np.ndarray) -> str:
  """Formats `qpos` as a standalone MuJoCo `<keyframe>` XML fragment."""
  qpos_str = " ".join(repr(float(v)) for v in qpos)
  return f'<keyframe>\n  <key name="home" qpos="{qpos_str}"/>\n</keyframe>\n'


def save_home_key(
    preset: cfg_mod.DifficultyPreset,
    output_path: epath.PathLike,
    *,
    settle_steps: int = 2000,
    fixture: cfg_mod.FixtureSpec | None = None,
    **overrides: Unpack[cfg_mod.BoxTapingEvalOverrides],
) -> np.ndarray:
  """Settles `preset` from `qpos0` and writes a verified `<keyframe>` XML."""
  _validate_settle_steps(settle_steps)
  cfg = cfg_mod.make_config(preset, fixture=fixture, **overrides)
  model, data, _ = scene_mod.compile_standalone(cfg)
  qpos = settle_elastic_home(model, data, settle_steps=settle_steps)
  warns = scene_mod.collect_warning_counts(data)
  if warns:
    raise RuntimeError(f"Warnings after settling {preset!r}: {warns}")
  if not np.all(np.isfinite(qpos)):
    raise RuntimeError(f"Non-finite qpos after settling {preset!r}.")
  if model.nplastic > 0 and float(np.max(np.abs(data.plastic))) != 0.0:
    raise RuntimeError(f"Plastic nonzero after elastic settle for {preset!r}.")
  if int(np.sum(data.flexvert_lambda < 0.0)) != 0:
    raise RuntimeError(
        f"Pre-bonded tensile lambda at settled home for {preset!r}."
    )
  out = epath.Path(output_path)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(format_home_key_xml(qpos), encoding="utf-8")
  return qpos


def generate_home_keyframes(
    output_dir: epath.PathLike,
    *,
    presets: Sequence[cfg_mod.DifficultyPreset] = cfg_mod.ALL_PRESETS,
    settle_steps: int = 2000,
) -> list[epath.Path]:
  """Generates `home_key_<preset>.xml` files under `output_dir`."""
  root = epath.Path(output_dir)
  written: list[epath.Path] = []
  for preset in presets:
    target = root / f"home_key_{preset}.xml"
    qpos = save_home_key(preset, target, settle_steps=settle_steps)
    print(f"Wrote {target} (nq={len(qpos)}, settle_steps={settle_steps})")
    written.append(target)
  return written


if __name__ == "__main__":
  _OUTPUT_DIR = flags.DEFINE_string(
      "output_dir",
      str(epath.Path(__file__).parent),
      "Directory where `home_key_<preset>.xml` files are written.",
  )
  _PRESETS = flags.DEFINE_list(
      "presets",
      list(cfg_mod.ALL_PRESETS),
      "Comma-separated list of presets to settle (`easy`, `hard`).",
  )
  _SETTLE_STEPS = flags.DEFINE_integer(
      "settle_steps",
      2000,
      "Number of elastic settling physics substeps.",
      lower_bound=1,
  )

  def _main(argv: Sequence[str]) -> None:
    del argv
    selected: list[cfg_mod.DifficultyPreset] = []
    for raw in _PRESETS.value:
      if raw == "easy":
        selected.append("easy")
      elif raw == "hard":
        selected.append("hard")
      else:
        raise app.UsageError(f"Unknown preset {raw!r}.")
    generate_home_keyframes(
        _OUTPUT_DIR.value,
        presets=selected,
        settle_steps=_SETTLE_STEPS.value,
    )

  app.run(_main)
