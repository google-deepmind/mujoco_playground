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

"""Model randomization utilities for domain randomization."""

from collections.abc import Mapping
import math as _math
from typing import Callable
from typing import Sequence
from typing import Union

import mujoco
from reaf.simulation.torch._src.common import math
from reaf.simulation.torch._src.common import noise as noise_module
from reaf.simulation.torch._src.core import mujoco_types
from reaf.simulation.torch._src.core import torch_wrapper
from reaf.simulation.torch._src.core import types as reaf_types
import torch

_PerAxisNoise = (
    Mapping[int, noise_module.Noise]
    | Mapping[tuple[int, ...], noise_module.Noise]
    | Mapping[int | tuple[int, ...], noise_module.Noise]
)


def _validate_per_axis_noise(
    noise_by_axis: _PerAxisNoise,
    last_dim: int,
    field: str,
) -> None:
  """Rejects rotation noise, empty axis groups, and overlapping axes."""
  seen_axes: set[int] = set()
  for axis, axis_noise in noise_by_axis.items():
    if noise_module.resolve_op(axis_noise) == "rotate":
      raise ValueError(
          f"Rotation noise (SO3) cannot be applied per-axis to '{field}';"
          " pass a single Noise object (or use randomize_quat) instead."
      )
    indices = axis if isinstance(axis, tuple) else (axis,)
    if not indices:
      raise ValueError(f"Empty axis group in noise dict for '{field}'.")
    for idx in indices:
      norm_idx = idx + last_dim if idx < 0 else idx
      if norm_idx in seen_axes:
        raise ValueError(
            f"Duplicate or overlapping axis {idx} in noise dict for '{field}'."
        )
      seen_axes.add(norm_idx)


def _apply_per_axis_noise(
    current: torch.Tensor,
    noise_by_axis: _PerAxisNoise,
    device: torch.device,
    *,
    broadcast_axes: tuple[int, ...],
    field: str,
) -> torch.Tensor:
  """Applies per-axis noise specs to a rank-3 tensor."""
  _validate_per_axis_noise(noise_by_axis, current.shape[-1], field)

  result = current.clone()
  for axis, axis_noise in noise_by_axis.items():
    if isinstance(axis, tuple):
      op = noise_module.resolve_op(axis_noise)
      sampler = noise_module.build_sampler(axis_noise, device)
      slice_shape = current[..., axis[0]].shape
      sample_shape = tuple(
          1 if i in broadcast_axes else dim for i, dim in enumerate(slice_shape)
      )
      sample = noise_module.sample_noise(
          sampler, op, sample_shape, current.dtype, current.device
      )
      if broadcast_axes:
        sample = sample.expand(slice_shape)
      for idx in axis:
        result[..., idx] = noise_module.apply_noise(
            current[..., idx], sample, op
        )
    else:
      result[..., axis] = noise_module.build_modifier(
          axis_noise, device, broadcast_axes=broadcast_axes
      )(current[..., axis])
  return result


def randomize_field(
    model: reaf_types.Model,
    spec: mujoco.MjSpec,
    device: torch.device,
    *,
    field: str,
    pattern: str | tuple[str, ...],
    noise: Union[noise_module.Noise, _PerAxisNoise],
    env_mask: torch.Tensor | None = None,
    custom_post_processors: Union[
        None, Callable[..., None], Sequence[Callable[..., None]]
    ] = None,
    use_default_post_processors: bool = True,
    broadcast_axes: int | Sequence[int] = (),
) -> None:
  """Randomize model fields using pattern-based binding.

  Args:
    model: torch_wrapper.TorchWrapper[mjw.Model] from sim_device.model.
    spec: MjSpec for pattern matching.
    device: Torch device.
    field: Full field name (e.g., "geom_friction", "body_mass").
    pattern: Name pattern(s) to match entities (regex supported).
    noise: Noise config, or a per-axis dict. Tuple keys share one random draw
      across the listed axes (e.g. `(0, 1)` for isotropic `pair_friction`).
    env_mask: Optional boolean mask of environments to randomize.
    custom_post_processors: Optional custom post-processors to apply to the
      field after randomization. If None, default post-processors are applied
      when `use_default_post_processors` is True.
    use_default_post_processors: Whether to run default field post-processors
      (e.g., proportional `body_inertia` scaling and preserving massless bodies
      on `body_mass`) when `custom_post_processors` is None. Ignored when
      `custom_post_processors` is provided.
    broadcast_axes: Axis or axes of `getattr(model, field)` along which a single
      random draw is broadcast. Empty by default (independent draws along all
      axes).
  """
  # Parse field name to get obj_type for pattern resolution.
  prefix = field.partition("_")[0]
  obj_type = mujoco_types.PREFIX_TO_OBJ_TYPE.get(prefix + "_")
  if obj_type is None:
    raise ValueError(f"Unknown field prefix in '{field}'")

  # Get bound accessor (caches pattern resolution).
  bound = model.bind_pattern(spec, obj_type, pattern)

  # Get current values using the full field name.
  current = getattr(bound, field)

  full_tensor = getattr(model, field)
  if full_tensor.ndim == 2:
    # field with shape (nworld, dim1)
    if isinstance(noise, Mapping):
      if 0 in noise and len(noise) == 1:
        noise = next(iter(noise.values()))  # convert {0: config} to config
      else:
        raise ValueError(
            f"Field '{field}' does not support per-axis noise dict: {noise}"
        )
    result = noise_module.build_modifier(
        noise, device, broadcast_axes=broadcast_axes
    )(current)
  elif full_tensor.ndim == 3:
    # field with shape (nworld, dim1, dim2)
    if isinstance(noise, Mapping):
      broadcast_axes = tuple(
          noise_module.normalize_axes(broadcast_axes, current.ndim)
      )
      if current.ndim - 1 in broadcast_axes:
        raise ValueError(
            "broadcast_axes cannot include the last axis when noise is a dict."
        )
      result = _apply_per_axis_noise(
          current,
          noise,
          device,
          broadcast_axes=broadcast_axes,
          field=field,
      )
    else:
      # same randomization for all axes
      result = noise_module.build_modifier(
          noise, device, broadcast_axes=broadcast_axes
      )(current)
  else:
    raise ValueError(
        "randomize_field expects fields to have rank 2 or 3."
        f"Field '{field}' has rank: {full_tensor.ndim}"
    )

  # TODO: randomize option fields like gravity and wind.
  processors = custom_post_processors
  if processors is None:
    processors = (
        _FIELD_POST_PROCESSORS.get(field, ())
        if use_default_post_processors
        else ()
    )

  if not isinstance(processors, (list, tuple)):
    processors = [processors]

  for processor in processors:
    processor(  # pyrefly: ignore[not-callable]
        model, spec, bound, env_mask, current, result
    )

  # Write back.
  bound.set(field, result, env_mask=env_mask)


def randomize_actuator_gains(
    model: reaf_types.Model,
    spec: mujoco.MjSpec,
    device: torch.device,
    *,
    pattern: str | tuple[str, ...],
    kp_noise: noise_module.Noise | None = None,
    kd_noise: noise_module.Noise | None = None,
    ki_noise: noise_module.Noise | None = None,
    env_mask: torch.Tensor | None = None,
) -> None:
  """Randomize kp/kd/ki for affine-biastype actuators, maintaining biasprm[1]=-kp."""
  names = mujoco_types.resolve_names(
      spec, mujoco.mjtObj.mjOBJ_ACTUATOR, pattern
  )
  actuators = [spec.actuator(name) for name in names]
  if any(a.biastype != mujoco.mjtBias.mjBIAS_AFFINE for a in actuators):
    raise ValueError(
        "randomize_actuator_gains only supports affine biastype actuators."
    )
  if ki_noise is not None and any(
      a.gaintype != mujoco.mjtGain.mjGAIN_PID or a.gainprm[0] <= 0
      for a in actuators
  ):
    raise ValueError(
        "randomize_actuator_gains ki_noise is only supported for PID actuators"
        " compiled with ki > 0."
    )

  bound = model.bind_pattern(spec, mujoco.mjtObj.mjOBJ_ACTUATOR, pattern)

  gainprm, biasprm = bound.gainprm, bound.biasprm

  new_gainprm, new_biasprm = None, None
  if kp_noise is not None:
    pid_flags = [a.gaintype == mujoco.mjtGain.mjGAIN_PID for a in actuators]
    if all(pid_flags):
      is_pid = None
      current_kp = -biasprm[..., 1]
    elif not any(pid_flags):
      is_pid = None
      current_kp = gainprm[..., 0]
    else:
      # Mixed PID/non-PID pattern: read gaintype on-device to stay sync-free.
      is_pid = bound.gaintype == int(mujoco.mjtGain.mjGAIN_PID)
      current_kp = torch.where(is_pid, -biasprm[..., 1], gainprm[..., 0])
    new_kp = noise_module.build_modifier(kp_noise, device)(current_kp)
    new_biasprm = biasprm.clone()
    new_biasprm[..., 1] = -new_kp
    if not all(pid_flags):
      new_gainprm = gainprm.clone()
      new_gainprm[..., 0] = (
          new_kp
          if is_pid is None
          else torch.where(is_pid, gainprm[..., 0], new_kp)
      )

  if kd_noise is not None:
    new_kd = noise_module.build_modifier(kd_noise, device)(-biasprm[..., 2])
    new_biasprm = biasprm.clone() if new_biasprm is None else new_biasprm
    new_biasprm[..., 2] = -new_kd

  if ki_noise is not None:
    new_ki = noise_module.build_modifier(ki_noise, device)(gainprm[..., 0])
    new_gainprm = gainprm.clone() if new_gainprm is None else new_gainprm
    new_gainprm[..., 0] = new_ki

  if new_gainprm is not None:
    bound.set("gainprm", new_gainprm, env_mask=env_mask)
  if new_biasprm is not None:
    bound.set("biasprm", new_biasprm, env_mask=env_mask)


# MuJoCo `<dcmotor>` `actuator_gainprm` indices (see `user_api.cc`).
_DCMOTOR_KP_COL = 4
_DCMOTOR_KD_COL = 6
_DCMOTOR_VMAX_COL = 7


def randomize_dcmotor(
    model: reaf_types.Model,
    spec: mujoco.MjSpec,
    device: torch.device,
    *,
    pattern: str | tuple[str, ...],
    kp_noise: noise_module.Noise | None = None,
    kd_noise: noise_module.Noise | None = None,
    vmax_noise: noise_module.Noise | None = None,
    shared_vmax: bool = True,
    env_mask: torch.Tensor | None = None,
) -> None:
  """Randomize controller kp, kd, and bus voltage (`vmax`) for `<dcmotor>` actuators.

  Args:
    model: TorchWrapper[mjw.Model] from sim_device.model.
    spec: MjSpec for pattern matching.
    device: Torch device.
    pattern: Name pattern(s) matching `<dcmotor>` (`mjGAIN_DCMOTOR`) actuators.
    kp_noise: Optional noise for `gainprm[..., 4]` (`kp`).
    kd_noise: Optional noise for `gainprm[..., 6]` (`kd`).
    vmax_noise: Optional noise for `gainprm[..., 7]` (DC bus voltage `vmax`).
    shared_vmax: If True, broadcast a single `vmax` draw per world across all
      matched actuators (modeling a shared battery bus).
    env_mask: Optional boolean mask of environments to randomize.
  """
  names = mujoco_types.resolve_names(
      spec, mujoco.mjtObj.mjOBJ_ACTUATOR, pattern
  )
  actuators = [spec.actuator(name) for name in names]
  if any(a.gaintype != mujoco.mjtGain.mjGAIN_DCMOTOR for a in actuators):
    raise ValueError("randomize_dcmotor only supports dcmotor actuators.")

  bound = model.bind_pattern(spec, mujoco.mjtObj.mjOBJ_ACTUATOR, pattern)
  gainprm = bound.gainprm
  new_gainprm = None

  if kp_noise is not None:
    new_gainprm = gainprm.clone()
    new_gainprm[..., _DCMOTOR_KP_COL] = noise_module.build_modifier(
        kp_noise, device
    )(gainprm[..., _DCMOTOR_KP_COL])

  if kd_noise is not None:
    new_gainprm = gainprm.clone() if new_gainprm is None else new_gainprm
    new_gainprm[..., _DCMOTOR_KD_COL] = noise_module.build_modifier(
        kd_noise, device
    )(gainprm[..., _DCMOTOR_KD_COL])

  if vmax_noise is not None:
    new_gainprm = gainprm.clone() if new_gainprm is None else new_gainprm
    vmax_axes = 1 if (shared_vmax and gainprm.ndim == 3) else ()
    new_gainprm[..., _DCMOTOR_VMAX_COL] = noise_module.build_modifier(
        vmax_noise, device, broadcast_axes=vmax_axes
    )(gainprm[..., _DCMOTOR_VMAX_COL])

  if new_gainprm is not None:
    bound.set("gainprm", new_gainprm, env_mask=env_mask)


# Post-processors.
def _recompute_body_inertia(
    model: torch_wrapper.TorchWrapper,
    spec: mujoco.MjSpec,
    bound,
    env_mask: torch.Tensor | None,
    old_value: torch.Tensor | None = None,
    new_value: torch.Tensor | None = None,
) -> None:
  """Recompute and scale body_inertia proportionally with body_mass changes."""
  del model, spec  # Unused.
  if old_value is None or new_value is None:
    raise ValueError(
        "old_value and new_value must be provided for body_mass"
        " post-processing."
    )

  has_mass = old_value > 0
  torch.where(has_mass, new_value, old_value, out=new_value)
  scale = torch.where(has_mass, new_value / old_value, 1.0)
  inertia = bound.inertia  # Shape: (nworld, n_bodies, 3)

  new_inertia = inertia * scale.unsqueeze(-1)
  bound.set("inertia", new_inertia, env_mask=env_mask)


def randomize_quat(
    model: torch_wrapper.TorchWrapper,
    spec: mujoco.MjSpec,
    device: torch.device,
    *,
    field: str,
    pattern: str | tuple[str, ...],
    max_angle_degrees: float = 3.0,
    env_mask: torch.Tensor | None = None,
) -> None:
  """Randomize quaternion orientation.

  Applies a small random rotation perturbation to the matched quaternions.

  Args:
    model: TorchWrapper[mjw.Model].
    spec: mjspec for pattern matching.
    device: torch device.
    field: quaternion field name (e.g., "cam_quat", "body_quat", "geom_quat").
    pattern: name pattern(s) to match entities.
    max_angle_degrees: maximum rotation perturbation range in degrees.
    env_mask: optional boolean mask of environments to randomize.
  """
  prefix = field.partition("_")[0]
  obj_type = mujoco_types.PREFIX_TO_OBJ_TYPE.get(prefix + "_")
  if obj_type is None:
    raise ValueError(f"Unknown field prefix in '{field}'")

  bound = model.bind_pattern(spec, obj_type, pattern)
  quat = getattr(bound, field)

  shape = quat.shape
  axis_shape = shape[:-1] + (3,)
  angle_shape = shape[:-1] + (1,)

  # Small rotation perturbation.
  q_rand_axis = torch.randn(axis_shape, device=device)
  q_rand_axis = q_rand_axis / torch.norm(
      q_rand_axis, dim=-1, keepdim=True
  ).clamp(min=1e-9)
  max_angle_rad = max_angle_degrees * torch.pi / 180.0
  u = torch.rand(angle_shape, device=device)
  # Use cube root to sample uniformly in 3D rotation space.
  q_rand_angle = (u ** (1.0 / 3.0)) * max_angle_rad * 0.5

  delta_q = torch.cat(
      [torch.cos(q_rand_angle), torch.sin(q_rand_angle) * q_rand_axis], dim=-1
  )

  new_quat = math.quat_mul(quat, delta_q)
  new_quat = new_quat / torch.norm(new_quat, dim=-1, keepdim=True)

  bound.set(field, new_quat, env_mask=env_mask)


_FIELD_POST_PROCESSORS: dict[str, list[Callable[..., None]]] = {
    "body_mass": [_recompute_body_inertia],
}
