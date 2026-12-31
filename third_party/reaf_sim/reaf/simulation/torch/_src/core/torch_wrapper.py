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
"""Wraps a mujoco warp simulation to expose the arrays as torch tensors.

When model fields are mutated through the `TorchTensor` wrapper on `TorchModel`,
the wrapper tracks the writes and marks the required `SetConstLevel` on
`model.pending_set_const`. The owning `Environment` should flush
these pending constants via `Simulator.set_const()` before a forward call.
"""

from collections.abc import Mapping
import contextlib
import dataclasses
import enum
import functools
from typing import Any
from typing import Callable
from typing import Generic
from typing import NoReturn
from typing import Optional
from typing import overload
from typing import Sequence
from typing import TYPE_CHECKING
from typing import TypeVar
from typing import Union

import mujoco
from mujoco.introspect import structs as mj_structs
import mujoco_warp as mjw
import numpy as np
from reaf.simulation.torch._src.common import math as reaf_math
from reaf.simulation.torch._src.core import mujoco_types
import torch
import warp as wp

SetConstLevel = mujoco_types.SetConstLevel
T = TypeVar("T", covariant=True)


# pylint: disable=protected-access
def _set_const_output_fields(group: str) -> frozenset[str]:
  """Returns batched Model output fields for a set_const group."""
  idx = mujoco.MjModel._setconst_groups.index(group)
  # mjw.set_const does not recompute tree_sleep_policy.
  excluded = frozenset({"tree_sleep_policy"})
  return frozenset(
      name
      for name, access in mujoco.MjModel._setconst_fields.items()
      if (access[idx] & mujoco.mjSC_OUT)
      and name not in excluded
      and isinstance(ann := mjw.Model.__annotations__.get(name), wp.array)
      and ann.shape[0] in ("*", "nworld")
  )


def _set_const_input_levels() -> dict[str, SetConstLevel]:
  """Returns the mapping from Model input fields to SetConstLevel."""
  # Direct mjSC_IN bits per group suffice for mjwarp: FIXED only writes
  # body_subtreemass and geom bounds (no body_sameframe or ten_J sparsity), and
  # the inputs whose FIXED outputs are read by KIN0/INERT0 in mjwarp
  # (body_mass -> body_subtreemass, geom_size -> cylinder/sphere tendon wrap)
  # already carry direct mjSC_IN bits in KIN0 and INERT0. Taking a group-level
  # closure over FIXED in the C table would over-promote FIXED-only inputs.
  groups = (
      (mujoco.MjModel._setconst_groups.index("fixed"), SetConstLevel.FIXED),
      (mujoco.MjModel._setconst_groups.index("kin0"), SetConstLevel.KIN0),
      (mujoco.MjModel._setconst_groups.index("inert0"), SetConstLevel.INERT0),
  )
  levels: dict[str, SetConstLevel] = {}
  for name in mujoco.MjModel._setconst_inputs:
    access = mujoco.MjModel._setconst_fields[name]
    level = SetConstLevel.NONE
    for idx, group_level in groups:
      if access[idx] & mujoco.mjSC_IN:
        level |= group_level
    if level != SetConstLevel.NONE:
      levels[name] = level
  return levels


# pylint: enable=protected-access


# Model fields that are the outputs of mjw.set_const(..., groups=FIXED).
SET_CONST_FIXED_OUTPUT_FIELDS: frozenset[str] = _set_const_output_fields(
    "fixed"
)
# Model fields that are the outputs of mjw.set_const(..., groups=KIN0).
SET_CONST_KIN0_OUTPUT_FIELDS: frozenset[str] = _set_const_output_fields("kin0")
# Model fields that are the outputs of mjw.set_const(..., groups=INERT0).
SET_CONST_INERT0_OUTPUT_FIELDS: frozenset[str] = _set_const_output_fields(
    "inert0"
)
# Model fields that are the outputs of mjw.set_const.
SET_CONST_OUTPUT_FIELDS: frozenset[str] = (
    SET_CONST_FIXED_OUTPUT_FIELDS
    | SET_CONST_KIN0_OUTPUT_FIELDS
    | SET_CONST_INERT0_OUTPUT_FIELDS
)

SET_CONST_INPUT_LEVELS: dict[str, SetConstLevel] = _set_const_input_levels()


# TODO(reaf-sim): Consider moving model-aware set_const input levels into the
# core MuJoCo engine.
def _maybe_build_set_const_levels(
    obj: object,
    set_const_level_override: Mapping[str, SetConstLevel] | None = None,
) -> dict[str, SetConstLevel]:
  """Returns per-field SetConstLevel masks tailored to the model."""
  # Levels are computed once at wrap time and assume wrap_type, cam_mode,
  # light_mode, and opt.enableflags are not modified afterwards.
  if not isinstance(obj, (mjw.Model, mujoco.MjModel)):
    if set_const_level_override:
      raise ValueError(
          "set_const_level_override is only supported for Model objects."
      )
    return {}

  def has(arr: wp.array | np.ndarray, *vals: int) -> bool:
    if arr.size == 0:
      return False
    host = arr.numpy() if isinstance(arr, wp.array) else arr
    return bool(np.isin(host, vals).any())

  if isinstance(obj, mjw.Model):
    has_geom_wrap = obj.wrap_geom_adr.size > 0
  else:
    has_geom_wrap = has(
        obj.wrap_type,
        int(mujoco.mjtWrap.mjWRAP_SPHERE),
        int(mujoco.mjtWrap.mjWRAP_CYLINDER),
    )
  tracking = (
      int(mujoco.mjtCamLight.mjCAMLIGHT_TRACK),
      int(mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM),
  )
  geom_wrap = (
      SetConstLevel.KIN0 | SetConstLevel.INERT0
      if has_geom_wrap
      else SetConstLevel.NONE
  )
  # KIN0 recomputes dof_length from geom_rbound for sleep velocity scaling.
  geom_sleep = (
      SetConstLevel.KIN0
      if obj.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_SLEEP)
      else SetConstLevel.NONE
  )
  cam = (
      SetConstLevel.KIN0 if has(obj.cam_mode, *tracking) else SetConstLevel.NONE
  )
  light = (
      SetConstLevel.KIN0
      if has(obj.light_mode, *tracking)
      else SetConstLevel.NONE
  )
  levels = SET_CONST_INPUT_LEVELS | {
      "geom_size": SetConstLevel.FIXED | geom_wrap | geom_sleep,
      "cam_pos": cam,
      "cam_quat": cam,
      "light_pos": light,
      "light_dir": light,
  }
  if set_const_level_override:
    fields = _union_mj_fields()["Model"]
    for k, v in set_const_level_override.items():
      if (
          k not in fields
          or not isinstance(v, SetConstLevel)
          or v not in SetConstLevel.FULL
      ):
        raise ValueError(f"Invalid set_const_level_override entry: {k!r}={v!r}")
    levels |= set_const_level_override
  return levels


def _create_set_const_callback(
    wrapper: "TorchWrapper[T]", field_name: str
) -> Callable[[], None] | None:
  """Returns an on_write callback that tracks defaults and set_const for model fields."""
  # pylint: disable=protected-access
  if wrapper._obj_type not in (MjObjType.MJW_MODEL, MjObjType.MJ_MODEL):
    return None
  level = wrapper._set_const_levels.get(field_name, SetConstLevel.NONE)

  def _record():
    # Clone the field once before its first write so restore_defaults() can
    # reset it in-place without re-cloning on subsequent writes or resets.
    if field_name not in wrapper._defaults:
      wrapper._defaults[field_name] = getattr(
          wrapper, field_name
      )._tensor.clone()
    if level != SetConstLevel.NONE:
      object.__setattr__(
          wrapper, "_pending_set_const", wrapper._pending_set_const | level
      )

  # pylint: enable=protected-access
  return _record


# pylint: disable=protected-access
def _add_torch_operators(cls):
  """Adds pytorch operators to a class."""
  two_sided_ops = ("add", "sub", "mul", "div", "pow")
  one_sided_ops = ("eq", "ne", "lt", "le", "gt", "ge")

  for op in one_sided_ops + two_sided_ops:
    torch_fn = getattr(torch, op)
    setattr(cls, f"__{op}__", lambda s, o, func=torch_fn: func(s._tensor, o))
  for op in two_sided_ops:
    torch_fn = getattr(torch, op)
    setattr(cls, f"__r{op}__", lambda s, o, func=torch_fn: func(o, s._tensor))

  setattr(cls, "__pos__", lambda s: +s._tensor)
  setattr(cls, "__neg__", lambda s: -s._tensor)
  setattr(cls, "__abs__", lambda s: torch.abs(s._tensor))
  setattr(cls, "__truediv__", lambda s, o: s._tensor / o)
  setattr(cls, "__rtruediv__", lambda s, o: o / s._tensor)
  return cls


# pylint: enable=protected-access


class NoSetAttr:

  def __setattr__(self, name: str, value: Any) -> None:
    raise AttributeError(
        "This wrapper is read-only so that Warp array pointers are kept"
        " immutable for usage in CUDA graphs. Use `x[...] = value` instead."
    )


def _wp_to_torch(array: wp.array) -> torch.Tensor:
  """Converts a Warp array to a PyTorch tensor."""
  if array.size == 0 and array.device is not None and array.device.is_cpu:
    # handle empty arrays on CPU where wp.to_torch fails
    scalar_type = getattr(array.dtype, "_wp_scalar_type_", array.dtype)
    torch_dtype = wp.dtype_to_torch(scalar_type)
    dtype_shape = getattr(array.dtype, "_shape_", ())
    return torch.empty(
        array.shape + dtype_shape, dtype=torch_dtype, device="cpu"
    )
  return wp.to_torch(array)


@_add_torch_operators
class TorchTensor(NoSetAttr):
  """Wraps a warp/numpy array to expose it as a torch.Tensor.

  If `on_write` is set, it is called before explicit write operations. This is
  typically used to determine when to call `set_const` after modifying Model
  fields.

  Tracked operation on TorchTensor:

  - Subscript assignment: `model.<field>[idx] = val` via `__setitem__`
  - Bound attribute assignment: `bound.set("field", val)` (uses `__setitem__`)

  Write operations that bypass the wrapper are NOT tracked:

  - Direct writes to underlying storage: `t._tensor[idx] = val` or
    `t._array[idx] = val`
  - In-place ops on views from `t[idx]`, e.g. `t[idx] += val`
  - In-place tensor methods: `t.copy_()`, `t.add_()`, `t.mul_()`, `t.zero_()`,
    etc.
  - In-place torch module functions: `torch.add_(t, ...)`,
    `torch.clamp_(t, ...)`
  - Functions writing to `out=` destinations: `torch.add(..., out=t)`, etc.
  - Direct mutation of raw Warp / C++ models: `sim.warp_model.<field>`,
    `sim.mj_model.<field>`.

  Access to underlying storage is private (`_tensor` and `_array`). Do not
  access or mutate `_tensor` or `_array` directly.
  """

  def __init__(
      self,
      array: wp.array | np.ndarray,
      add_batch_dim: bool = False,
      view_shape: tuple[int, ...] | None = None,
      nworld: int | None = None,
      on_write: Callable[[], None] | None = None,
  ):
    if isinstance(array, np.ndarray):
      # Use torch.from_numpy directly for zero-copy.
      tensor = torch.from_numpy(array)
    else:
      tensor = _wp_to_torch(array)

    if add_batch_dim:
      tensor = tensor.unsqueeze(0)

    if view_shape is not None:
      tensor = tensor.view(view_shape)

    object.__setattr__(self, "_array", array)
    object.__setattr__(self, "_torch_tensor", tensor)
    object.__setattr__(self, "_nworld", nworld)
    object.__setattr__(self, "_on_write", on_write)

  @property
  def _tensor(self) -> torch.Tensor:
    return self._torch_tensor

  def _get_torch_stream(self) -> Optional[torch.cuda.Stream]:
    """Creates a torch stream from warp device stream."""
    if (
        isinstance(self._array, np.ndarray)
        or self._array.device is None
        or self._array.device.is_cpu
    ):
      return None
    stream = wp.get_stream(self._array.device)
    return torch.cuda.ExternalStream(
        stream.cuda_stream, device=self._array.device.ordinal
    )

  @property
  def device(self) -> torch.device:
    return self._tensor.device

  def __repr__(self) -> str:
    return repr(self._tensor)

  def __getitem__(self, idx: Any) -> Any:
    return self._tensor[idx]

  def __setitem__(self, idx: Any, value: Any):
    if (
        isinstance(self._array, np.ndarray)
        and isinstance(value, torch.Tensor)
        and value.dtype != self._tensor.dtype
    ):
      # Convert dtype to match the destination only when wrapping numpy arrays.
      value = value.to(self._tensor.dtype)

    if (
        isinstance(self._array, np.ndarray)
        or self._array.device is None
        or self._array.device.is_cpu
    ):
      self._maybe_call_on_write()
      self._tensor[idx] = value
      return

    if (
        _array_has_batched_attr(self._array)
        and self._nworld is not None
        and self._array.shape[0] != self._nworld
    ):
      raise AssertionError(
          "Underlying Warp array is a batched field but does "
          "not have leading dimension of size nworld."
      )

    with torch.cuda.stream(self._get_torch_stream()):
      self._maybe_call_on_write()
      self._tensor[idx] = value

  def _maybe_call_on_write(self) -> None:
    """Calls the `on_write` callback if it exists."""
    if self._on_write is not None:
      self._on_write()

  def _no_augmented_assignment(self, other: Any) -> NoReturn:
    del other
    raise TypeError(
        f"{type(self).__name__} does not support augmented assignment"
        " (`x += v`); use `x[...] = x + v`."
    )

  __iadd__ = __isub__ = __imul__ = __itruediv__ = __ipow__ = (
      _no_augmented_assignment
  )

  def __getattr__(self, name: str) -> Any:
    return getattr(self._tensor, name)

  @classmethod
  def __torch_function__(cls, func, types, args=(), kwargs=None):
    """Allows torch functions to be called on TorchTensor."""
    if kwargs is None:
      kwargs = {}

    if not any(issubclass(t, cls) for t in types):
      return NotImplementedError(
          f"TorchTensor.__torch_function__ called with types {types}"
      )

    def _get_tensor(x: Any) -> Any:
      if isinstance(x, cls):
        return x._tensor  # pylint: disable=protected-access
      elif isinstance(x, (list, tuple)):
        return type(x)(_get_tensor(y) for y in x)
      else:
        return x

    args = tuple(_get_tensor(arg) for arg in args)
    kwargs = {k: _get_tensor(v) for k, v in kwargs.items()}
    return func(*args, **kwargs)

  if TYPE_CHECKING:
    # fmt: off
    def __add__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __sub__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __mul__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __div__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __pow__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __radd__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __rsub__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __rmul__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __rdiv__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __rpow__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __eq__(self, other: Any) -> "TorchTensor": raise NotImplementedError  # pyrefly: ignore[bad-override]
    def __ne__(self, other: Any) -> "TorchTensor": raise NotImplementedError  # pyrefly: ignore[bad-override]
    def __lt__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __le__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __gt__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __ge__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __pos__(self) -> "TorchTensor": raise NotImplementedError
    def __neg__(self) -> "TorchTensor": raise NotImplementedError
    def __abs__(self) -> "TorchTensor": raise NotImplementedError
    def __truediv__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __rtruediv__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    # fmt: on


@_add_torch_operators
class ScalarTensor(TorchTensor):
  """Wraps a scalar field and propagates reads/writes back to the parent object."""

  def __init__(
      self,
      parent: Any,
      field_name: str,
      add_batch_dim: bool = False,
  ):
    value = getattr(parent, field_name)
    if not isinstance(value, (int, float)):
      raise TypeError(f"Expected int or float, got {type(value)}")
    dtype = np.float64 if isinstance(value, float) else np.int32
    array = np.array(value, dtype=dtype)
    super().__init__(array, add_batch_dim=add_batch_dim)
    object.__setattr__(self, "_parent", parent)
    object.__setattr__(self, "_field_name", field_name)

  @property
  def _tensor(self) -> torch.Tensor:
    self._torch_tensor[...] = getattr(self._parent, self._field_name)
    return self._torch_tensor

  def __setitem__(self, idx: Any, value: Any):
    super().__setitem__(idx, value)
    setattr(
        self._parent, self._field_name, self._torch_tensor.flatten()[0].item()
    )

  def __int__(self) -> int:
    return int(self.item())

  def __index__(self) -> int:
    return int(self.item())

  def __float__(self) -> float:
    return float(self.item())

  if TYPE_CHECKING:
    # fmt: off
    def __add__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __sub__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __mul__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __div__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __pow__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __radd__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __rsub__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __rmul__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __rdiv__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __rpow__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __eq__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __ne__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __lt__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __le__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __gt__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __ge__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __pos__(self) -> "TorchTensor": raise NotImplementedError
    def __neg__(self) -> "TorchTensor": raise NotImplementedError
    def __abs__(self) -> "TorchTensor": raise NotImplementedError
    def __truediv__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    def __rtruediv__(self, other: Any) -> "TorchTensor": raise NotImplementedError
    # fmt: on


# Rotation matrices derived from unit quaternions on MuJoCo Warp Data.
_DERIVED_WARP_DATA_QUATS: dict[str, str] = {
    "xmat": "xquat",
    "ximat": "xiquat",
    "geom_xmat": "geom_xquat",
    "site_xmat": "site_xquat",
}


def _is_derived_from_quat(name: str) -> bool:
  """Whether MuJoCo Warp Data stores this rotation matrix only as a quaternion.

  The installed version cannot answer this: the PyPI 4.0.1 wheel keeps the
  matrix fields, while the `deepmind` branch drops them and is also 4.0.1.
  """
  return (
      name in _DERIVED_WARP_DATA_QUATS and name not in mjw.Data.__annotations__
  )


class DerivedQuatMatrixTensor(TorchTensor):
  """Derives 3x3 rotation matrices on read from a wrapped quaternion tensor."""

  def __init__(self, quat_tensor: TorchTensor) -> None:
    object.__setattr__(self, "_quat_tensor", quat_tensor)

  @property
  def _tensor(self) -> torch.Tensor:
    return reaf_math.quat_to_matrix(self._quat_tensor._tensor)  # pylint: disable=protected-access

  @property
  def shape(self) -> torch.Size:
    return torch.Size((*self._quat_tensor._tensor.shape[:-1], 3, 3))  # pylint: disable=protected-access

  @property
  def dtype(self) -> torch.dtype:
    return self._quat_tensor._tensor.dtype  # pylint: disable=protected-access

  @property
  def ndim(self) -> int:
    return self._quat_tensor._tensor.ndim + 1  # pylint: disable=protected-access

  @property
  def device(self) -> torch.device:
    return self._quat_tensor._tensor.device  # pylint: disable=protected-access

  def __setitem__(self, idx: object, value: object) -> NoReturn:
    del idx, value
    raise AttributeError(
        "Derived rotation matrix fields on MuJoCo Warp Data are read-only;"
        " modify the corresponding quaternion field instead."
    )


class MjObjType(enum.Enum):
  """Enum for different types of Mujoco objects."""

  MJW_MODEL = "MJW_MODEL"
  MJW_DATA = "MJW_DATA"
  MJ_DATA = "MJ_DATA"
  MJ_MODEL = "MJ_MODEL"
  MJ_OPTION = "MJ_OPTION"
  MJW_OPTION = "MJW_OPTION"
  OTHER = "OTHER"

  @classmethod
  def from_obj(cls, obj: Any) -> "MjObjType":
    obj_type_map = {
        mjw.Model: MjObjType.MJW_MODEL,
        mjw.Data: MjObjType.MJW_DATA,
        mjw.Option: MjObjType.MJW_OPTION,
        mujoco.MjData: MjObjType.MJ_DATA,
        mujoco.MjModel: MjObjType.MJ_MODEL,
        mujoco.MjOption: MjObjType.MJ_OPTION,
    }
    for cls_, obj_type in obj_type_map.items():
      if isinstance(obj, cls_):
        return obj_type
    return cls.OTHER


class JointType(enum.IntEnum):
  FREE = mujoco.mjtJoint.mjJNT_FREE  # pyrefly: ignore[bad-assignment]
  BALL = mujoco.mjtJoint.mjJNT_BALL  # pyrefly: ignore[bad-assignment]
  SLIDE = mujoco.mjtJoint.mjJNT_SLIDE  # pyrefly: ignore[bad-assignment]
  HINGE = mujoco.mjtJoint.mjJNT_HINGE  # pyrefly: ignore[bad-assignment]

  def dof_width(self) -> int:
    return {0: 6, 1: 3, 2: 1, 3: 1}[self.value]

  def qpos_width(self) -> int:
    return {0: 7, 1: 4, 2: 1, 3: 1}[self.value]


class TorchWrapper(Generic[T], NoSetAttr):
  """Wraps objects that contain Warp/Numpy arrays and exposes them as tensors."""

  def __init__(
      self,
      obj: T,
      nworld: int | None = None,
      set_const_level_override: Mapping[str, SetConstLevel] | None = None,
      mj_model: mujoco.MjModel | None = None,
      mj_data: mujoco.MjData | None = None,
  ) -> None:
    """Initializes a TorchWrapper.

    Args:
      obj: Backend model or data object to wrap.
      nworld: Number of parallel worlds (required for ``mjw.Model``).
      set_const_level_override: Optional override map for ``mj_setConst``.
      mj_model: Optional host ``MjModel`` used for named access on Warp objects.
      mj_data: Optional host ``MjData`` layout template passed solely to
        ``_NameIndexer`` so named data access on ``Impl.WARP`` reuses an
        existing ``MjData`` instead of allocating a duplicate (including
        ``narena``). Not retained directly on ``TorchWrapper``.
    """
    if isinstance(obj, mjw.Data):
      nworld = obj.nworld
    if isinstance(obj, mjw.Model) and nworld is None:
      raise ValueError("nworld must be provided when wrapping a Model object.")
    if isinstance(obj, mujoco.MjData) or isinstance(obj, mujoco.MjModel):
      if nworld is not None and nworld != 1:
        raise ValueError("nworld must be 1 when wrapping MjData or MjModel.")
      nworld = 1

    object.__setattr__(self, "_obj", obj)
    object.__setattr__(self, "_obj_type", MjObjType.from_obj(obj))
    object.__setattr__(self, "_tensor_cache", {})
    object.__setattr__(self, "_nworld", nworld or 1)
    object.__setattr__(self, "_bound_cache", {})
    object.__setattr__(self, "_defaults", {})
    indexer = (
        _NameIndexer(obj, mj_model, mj_data)
        if (
            mj_model is not None
            or isinstance(obj, (mujoco.MjModel, mujoco.MjData))
        )
        else None
    )
    object.__setattr__(self, "_indexer", indexer)
    levels = _maybe_build_set_const_levels(obj, set_const_level_override)
    object.__setattr__(self, "_set_const_levels", levels)
    object.__setattr__(self, "_pending_set_const", SetConstLevel.NONE)

    if isinstance(obj, mjw.Model):
      # Force trigger lazy tiling in __getattr__ for all setconst output fields.
      # This avoids race conditions when calling setconst methods in MuJoCo Warp
      # since mjw.Model fields are nworld==1 by default.
      for name in SET_CONST_OUTPUT_FIELDS:
        getattr(self, name, None)

  @property
  def obj(self) -> T:
    return self._obj

  @property
  def nworld(self) -> int:
    return self._nworld

  def __getattr__(self, name: str) -> Any:
    if name in self._tensor_cache:
      return self._tensor_cache[name]

    _check_mjfield_support(self._obj_type, name)
    if self._obj_type == MjObjType.MJW_DATA and _is_derived_from_quat(name):
      derived_val = DerivedQuatMatrixTensor(
          self.__getattr__(_DERIVED_WARP_DATA_QUATS[name])
      )
      self._tensor_cache[name] = derived_val
      return derived_val

    val = getattr(self._obj, name)

    if (
        isinstance(val, wp.array)
        and _array_has_batched_attr(val)
        and val.shape[0] != self._nworld
        and isinstance(self._obj, (mjw.Model, mjw.Option))
    ):
      val = _tile_field(val, self._nworld)
      setattr(self._obj, name, val)
      graph_recapture_fn = getattr(self, "_graph_recapture_callback", None)
      if graph_recapture_fn is not None:
        graph_recapture_fn()

    if isinstance(val, wp.array):
      view_shape = _get_view_shape(
          self._obj_type, name, val, add_batch_dim=False, nworld=self._nworld
      )
      torch_val = TorchTensor(
          val,
          view_shape=view_shape,
          nworld=self._nworld,
          on_write=_create_set_const_callback(self, name),
      )
      self._tensor_cache[name] = torch_val
      return torch_val

    if isinstance(val, (int, float)):
      # handle scalar values that should be batched (e.g., time on MjData).
      add_batch_dim = _should_add_batch_dim(self._obj_type, name)
      scalar_val = ScalarTensor(self._obj, name, add_batch_dim=add_batch_dim)
      self._tensor_cache[name] = scalar_val
      return scalar_val

    if isinstance(val, np.ndarray):
      add_batch_dim = _should_add_batch_dim(self._obj_type, name)
      view_shape = _get_view_shape(
          self._obj_type, name, val, add_batch_dim, self._nworld
      )
      torch_val = TorchTensor(
          val,
          add_batch_dim=add_batch_dim,
          view_shape=view_shape,
          nworld=self._nworld,
          on_write=_create_set_const_callback(self, name),
      )
      self._tensor_cache[name] = torch_val
      return torch_val

    if _obj_has_array(val):
      wrapped_val = TorchWrapper(val, self._nworld)
      self._tensor_cache[name] = wrapped_val
      return wrapped_val

    self._tensor_cache[name] = val
    return val

  def __repr__(self) -> str:
    return f"TorchWrapper({repr(self._obj)})"

  @property
  def pending_set_const(self) -> SetConstLevel:
    """The `SetConstLevel` recorded since the last `flush_set_const()`."""
    return self._pending_set_const

  def flush_set_const(self) -> SetConstLevel:
    """Returns the pending `SetConstLevel` and resets it to `NONE`."""
    if self._obj_type not in (MjObjType.MJW_MODEL, MjObjType.MJ_MODEL):
      raise TypeError(
          "set_const tracking is only supported for Model objects, got"
          f" '{type(self._obj).__name__}'."
      )
    level = self._pending_set_const
    object.__setattr__(self, "_pending_set_const", SetConstLevel.NONE)
    return level

  def clear_defaults(self) -> None:
    """Clears saved defaults so current model values become the new defaults."""
    if self._obj_type not in (MjObjType.MJW_MODEL, MjObjType.MJ_MODEL):
      raise TypeError(
          "Default tracking is only supported for Model objects, got"
          f" '{type(self._obj).__name__}'."
      )
    self._defaults.clear()

  def restore_defaults(self, env_mask: torch.Tensor) -> None:
    """Restores modified model fields to their defaults in-place for `env_mask`."""
    if self._obj_type not in (MjObjType.MJW_MODEL, MjObjType.MJ_MODEL):
      raise TypeError(
          "Default tracking is only supported for Model objects, got"
          f" '{type(self._obj).__name__}'."
      )
    model_fields = _union_mj_fields()["Model"]
    for field, saved in self._defaults.items():
      tensor = getattr(self, field)
      target = tensor._tensor  # pylint: disable=protected-access
      stream = tensor._get_torch_stream()  # pylint: disable=protected-access
      # Avoid `torch.cuda.stream(None)`, which raises on MPS (macOS) devices.
      ctx = (
          torch.cuda.stream(stream)
          if stream is not None
          else contextlib.nullcontext()
      )
      with ctx:
        if model_fields[field].is_batch:
          mask = env_mask.view(-1, *([1] * (saved.ndim - 1)))
          torch.where(mask, saved, target, out=target)
        else:
          target.copy_(saved)
      level = self._set_const_levels.get(field, SetConstLevel.NONE)
      if level != SetConstLevel.NONE:
        object.__setattr__(
            self, "_pending_set_const", self._pending_set_const | level
        )

  def _named(self, kind: str, key: int | str) -> "NamedAccessor":
    cache_key = ("named", kind, key)
    if cache_key in self._bound_cache:
      return self._bound_cache[cache_key]

    if self._obj_type not in (
        MjObjType.MJW_MODEL,
        MjObjType.MJ_MODEL,
        MjObjType.MJW_DATA,
        MjObjType.MJ_DATA,
    ):
      raise TypeError(
          f"Named access is not supported for wrapped object '{self._obj}'"
      )
    if self._indexer is None:
      raise ValueError(
          "Named access requires mj_model to be passed to TorchWrapper."
      )

    accessor = self._indexer.accessor(self, kind, key)
    self._bound_cache[cache_key] = accessor
    return accessor

  def actuator(self, key: int | str) -> "NamedAccessor":
    return self._named("actuator", key)

  def body(self, key: int | str) -> "NamedAccessor":
    return self._named("body", key)

  def camera(self, key: int | str) -> "NamedAccessor":
    return self._named("camera", key)

  def equality(self, key: int | str) -> "NamedAccessor":
    return self._named("equality", key)

  def geom(self, key: int | str) -> "NamedAccessor":
    return self._named("geom", key)

  def joint(self, key: int | str) -> "NamedAccessor":
    return self._named("joint", key)

  def keyframe(self, key: int | str) -> "NamedAccessor":
    return self._named("keyframe", key)

  def light(self, key: int | str) -> "NamedAccessor":
    return self._named("light", key)

  def material(self, key: int | str) -> "NamedAccessor":
    return self._named("material", key)

  def pair(self, key: int | str) -> "NamedAccessor":
    return self._named("pair", key)

  def sensor(self, key: int | str) -> "NamedAccessor":
    return self._named("sensor", key)

  def site(self, key: int | str) -> "NamedAccessor":
    return self._named("site", key)

  def tendon(self, key: int | str) -> "NamedAccessor":
    return self._named("tendon", key)

  @overload
  def bind(
      self,
      specs: Any,
      /,
  ) -> "BoundModelAccessor":
    ...

  @overload
  def bind(
      self,
      model: Any,
      specs: Any,
      /,
  ) -> "BoundDataAccessor":
    ...

  def bind(self, *args) -> Union["BoundDataAccessor", "BoundModelAccessor"]:
    """Binds a Data or Model object to one or more ``MjStruct`` elements.

    Passing a single ``MjStruct`` omits the element axis (``(nworld, ...)``),
    whereas passing a sequence always preserves it as dim 1
    (``(nworld, n_elements, ...)``, including ``(nworld, 1, ...)``).
    """
    if isinstance(self._obj, (mjw.Data, mujoco.MjData)):
      # Usage: data.bind(model, specs)
      if len(args) != 2:
        raise TypeError(
            "bind() on a Data object takes 2 positional arguments (model,"
            f" specs), but {len(args)} were given."
        )
      model, specs = args
      if not isinstance(model, TorchWrapper) or not isinstance(
          model.obj, (mjw.Model, mujoco.MjModel)
      ):
        raise TypeError(
            "bind on a Data object requires a model wrapper as the first"
            f" argument, got {model}."
        )
      is_single = isinstance(specs, mujoco.MjStruct)
      specs_tuple = (specs,) if is_single else tuple(specs)
      if not specs_tuple:
        raise ValueError("specs must not be empty.")

      # TODO: is this cache key sufficient for all possible specs?
      # TODO: add model signature to the key
      key = (
          "data",
          is_single,
          type(specs_tuple[0]),
          tuple(s.id for s in specs_tuple),
      )
      if key in self._bound_cache:
        return self._bound_cache[key]

      self._bound_cache[key] = BoundDataAccessor(
          self, model, specs if is_single else specs_tuple
      )
      return self._bound_cache[key]

    if isinstance(self._obj, (mjw.Model, mujoco.MjModel)):
      # Usage: model.bind(spec)
      if len(args) != 1:
        raise TypeError(
            "bind() on a Model object takes 1 positional argument (specs), but"
            f" {len(args)} were given."
        )
      (specs,) = args
      is_single = isinstance(specs, mujoco.MjStruct)
      specs_tuple = (specs,) if is_single else tuple(specs)
      if not specs_tuple:
        raise ValueError("specs must not be empty.")

      # TODO: is this cache key sufficient for all possible specs?
      # TODO: add model signature to the key
      key = (
          "model",
          is_single,
          type(specs_tuple[0]),
          tuple(s.id for s in specs_tuple),
      )
      if key in self._bound_cache:
        return self._bound_cache[key]

      self._bound_cache[key] = BoundModelAccessor(
          self, specs if is_single else specs_tuple
      )
      return self._bound_cache[key]

    raise TypeError(f"bind() is not supported for wrapped object '{self._obj}'")

  @overload
  def bind_pattern(
      self,
      spec: mujoco.MjSpec,
      obj_type: mujoco.mjtObj,
      pattern: str | Sequence[str],
      /,
  ) -> "BoundModelAccessor":
    ...

  @overload
  def bind_pattern(
      self,
      model: "TorchWrapper[mjw.Model | mujoco.MjModel]",
      spec: mujoco.MjSpec,
      obj_type: mujoco.mjtObj,
      pattern: str | Sequence[str],
      /,
  ) -> "BoundDataAccessor":
    ...

  def bind_pattern(
      self, *args: object
  ) -> Union["BoundDataAccessor", "BoundModelAccessor"]:
    """Binds Data or Model fields by name pattern.

    Always preserves the element axis as dim 1 (``(nworld, n_elements, ...)``),
    including ``(nworld, 1, ...)`` when a single element matches.

    Usage:
      - ``model.bind_pattern(spec, obj_type, pattern)``
      - ``data.bind_pattern(model, spec, obj_type, pattern)``

    Raises:
      ValueError: If `obj_type` is unsupported, `pattern` is empty, or any
        pattern matches no names.
      TypeError: If called with invalid arguments or on an unsupported object.
    """
    if isinstance(self._obj, (mjw.Data, mujoco.MjData)):
      if len(args) != 4:
        raise TypeError(
            "bind_pattern() on a Data object takes 4 positional arguments"
            f" (model, spec, obj_type, pattern), but {len(args)} were given."
        )
      model, spec, obj_type, pattern = args
      if not isinstance(model, TorchWrapper) or not isinstance(
          model.obj, (mjw.Model, mujoco.MjModel)
      ):
        raise TypeError(
            "bind_pattern() on a Data object requires a model wrapper as the"
            f" first argument, got {model}."
        )
      prefix = "data_pattern"
    elif isinstance(self._obj, (mjw.Model, mujoco.MjModel)):
      if len(args) != 3:
        raise TypeError(
            "bind_pattern() on a Model object takes 3 positional arguments"
            f" (spec, obj_type, pattern), but {len(args)} were given."
        )
      model = None
      spec, obj_type, pattern = args
      prefix = "model_pattern"
    else:
      raise TypeError(
          f"bind_pattern() is not supported for wrapped object '{self._obj}'"
      )

    if not isinstance(spec, mujoco.MjSpec):
      raise TypeError(f"bind_pattern() requires an MjSpec, got {spec}.")
    if not isinstance(obj_type, mujoco.mjtObj):
      raise TypeError(f"bind_pattern() requires a mjtObj, got {obj_type}.")
    cache_pattern = pattern if isinstance(pattern, str) else tuple(pattern)  # pyrefly: ignore[bad-argument-type]
    key = (prefix, obj_type, cache_pattern)
    if key in self._bound_cache:
      return self._bound_cache[key]

    names = mujoco_types.resolve_names(spec, obj_type, cache_pattern)
    specs = [
        mujoco_types.get_spec_by_obj_type(spec, obj_type, n) for n in names
    ]
    bound = self.bind(specs) if model is None else self.bind(model, specs)
    self._bound_cache[key] = bound
    return bound

  def bind_tree(
      self,
      model: "TorchWrapper[mjw.Model | mujoco.MjModel]",
      body: mujoco.MjsBody | str,
  ) -> "BoundTreeAccessor":
    """Binds a Data object to the kinematic subtree rooted at ``body``.

    Args:
      model: Wrapped ``Model`` paired with this ``Data``.
      body: Root ``MjsBody`` or body name of the kinematic subtree to bind.

    Returns:
      A cached :class:`BoundTreeAccessor` with ``root``, ``joints``, and
      ``bodies`` handles for the subtree.
    """
    if not isinstance(self._obj, (mjw.Data, mujoco.MjData)):
      raise TypeError("bind_tree() is only supported for Data objects")
    if not isinstance(model, TorchWrapper) or not isinstance(
        model.obj, (mjw.Model, mujoco.MjModel)
    ):
      raise TypeError(
          "bind_tree() requires a model wrapper as the first argument,"
          f" got {model}."
      )
    mj_model = (
        model._indexer._ref_model  # pylint: disable=protected-access
        if model._indexer is not None  # pylint: disable=protected-access
        else None
    )
    if mj_model is None:
      raise ValueError(
          "bind_tree() requires mj_model to be passed to TorchWrapper."
      )
    if isinstance(body, str):
      body_id = int(mj_model.body(body).id)
    elif isinstance(body, mujoco.MjsBody):
      if body.id < 0 or body.id >= mj_model.nbody:
        raise ValueError(f"Invalid body ID: {body.id}.")
      body_id = body.id
    else:
      raise TypeError(
          f"bind_tree() requires an MjsBody or str body, got {body}."
      )

    if body_id == 0:
      raise ValueError("bind_tree() cannot be called on worldbody.")

    key = ("data_tree", body_id)
    if key in self._bound_cache:
      return self._bound_cache[key]

    body_ids = [body_id]
    in_tree = {body_id}
    for b in range(body_id + 1, mj_model.nbody):
      if int(mj_model.body_parentid[b]) in in_tree:
        in_tree.add(b)
        body_ids.append(b)
    root_free: list[int] = []
    non_free: list[int] = []
    for j in range(mj_model.njnt):
      j_body = int(mj_model.jnt_bodyid[j])
      if j_body not in in_tree:
        continue
      if mj_model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
        root_free.append(j)
      else:
        non_free.append(j)

    assert len(root_free) <= 1
    # pylint: disable=protected-access
    tree = BoundTreeAccessor(
        root=(
            BoundDataAccessor._from_ids(self, model, "jnt_", root_free[0])
            if root_free
            else None
        ),
        joints=(
            BoundDataAccessor._from_ids(self, model, "jnt_", non_free)
            if non_free
            else None
        ),
        bodies=BoundDataAccessor._from_ids(self, model, "", body_ids),
    )
    # pylint: enable=protected-access
    self._bound_cache[key] = tree
    return tree

  def register_graph_capture_callback(
      self, callback: Callable[[], None]
  ) -> None:
    """Registers a CUDA graph capture callback if TorchWrapper invalidates memory."""
    # If TorchWrapper modifies an underlying Warp array, a downstream graph
    # capture will become invalid. This callback mechanism triggers a downstream
    # graph capture after a graph invalidating TorchWrapper modification.
    existing = getattr(self, "_graph_recapture_callback", None)
    if existing is None:
      object.__setattr__(self, "_graph_recapture_callback", callback)
      return

    new_callback = lambda: (existing(), callback())
    object.__setattr__(self, "_graph_recapture_callback", new_callback)


_MODEL_INDEXER_FIELDS: Mapping[tuple[str, str], str] = (
    mujoco.MjModel._indexer_fields  # pylint: disable=protected-access
)
_DATA_INDEXER_FIELDS: Mapping[tuple[str, str], str] = (
    mujoco.MjData._indexer_fields  # pylint: disable=protected-access
)


class _NameIndexer:
  """Resolves MuJoCo element names/IDs to field slices using C++ indexers.

  Encapsulates the CPU ``MjModel`` / lazy ``MjData`` layout templates so
  ``TorchWrapper`` never holds direct references to host MuJoCo arrays.
  """

  def __init__(
      self,
      obj: object,
      mj_model: mujoco.MjModel | None,
      mj_data: mujoco.MjData | None = None,
  ) -> None:
    self._is_model = isinstance(obj, (mjw.Model, mujoco.MjModel))
    self._ref_model: mujoco.MjModel | None = (
        obj if isinstance(obj, mujoco.MjModel) else mj_model
    )
    self._ref_data: mujoco.MjData | None = (
        obj if isinstance(obj, mujoco.MjData) else mj_data
    )

  def _ref_obj(self) -> mujoco.MjModel | mujoco.MjData:
    if self._is_model:
      assert self._ref_model is not None
      return self._ref_model
    if self._ref_data is None:
      assert self._ref_model is not None
      self._ref_data = mujoco.MjData(self._ref_model)
    return self._ref_data

  def accessor(
      self, wrapper: "TorchWrapper", kind: str, key: int | str
  ) -> "NamedAccessor":
    view = getattr(self._ref_obj(), kind)(key)
    return NamedAccessor(
        wrapper, self, kind, view, int(view.id), str(view.name)
    )

  def resolve(
      self,
      kind: str,
      view: object,
      elem_id: int,
      attr: str,
  ) -> tuple[str, bool, int | slice]:
    named_fields = (
        _MODEL_INDEXER_FIELDS if self._is_model else _DATA_INDEXER_FIELDS
    )
    field = named_fields.get((kind, attr))
    fields = _union_mj_fields()["Model" if self._is_model else "Data"]
    if field is None or field not in fields:
      raise AttributeError(
          f"{kind} attribute {attr!r} does not map to a wrapped"
          f" {'Model' if self._is_model else 'Data'} field."
      )

    part = getattr(view, attr)
    full = getattr(self._ref_obj(), field)
    if not part.size:
      idx: int | slice = (
          elem_id if part.shape == full.shape[1:] else slice(0, 0)
      )
      return (field, fields[field].is_batch, idx)

    start = (part.ctypes.data - full.ctypes.data) // full.itemsize
    stride = full.size // full.shape[0]
    if start % stride != 0 or part.size % stride != 0:
      raise AttributeError(
          f"{kind} attribute {attr!r} is not row-aligned in {field!r}."
      )
    row_start = start // stride
    row_count = part.size // stride
    idx = (
        row_start
        if (row_count == 1 and part.shape == full.shape[1:])
        else slice(row_start, row_start + row_count)
    )
    return (field, fields[field].is_batch, idx)


class NamedAccessor:
  """Named/ID view of a single MuJoCo element on a wrapped Model or Data.

  Delegates offset and shape lookup to :class:`_NameIndexer` and caches the
  resolved field slice for zero-sync batched reads and writes via :meth:`set`.
  """

  def __setattr__(self, name: str, value: object) -> None:
    raise AttributeError(
        f"Cannot assign '{name}' on NamedAccessor directly; use"
        f" .set('{name}', value, env_mask=...) instead."
    )

  def __init__(
      self,
      wrapper: "TorchWrapper",
      indexer: _NameIndexer,
      kind: str,
      view: object,
      elem_id: int,
      elem_name: str,
  ) -> None:
    object.__setattr__(self, "_wrapper", wrapper)
    object.__setattr__(self, "_indexer", indexer)
    object.__setattr__(self, "_kind", kind)
    object.__setattr__(self, "_view", view)
    object.__setattr__(self, "_slice_cache", {})
    object.__setattr__(self, "id", elem_id)
    object.__setattr__(self, "name", elem_name)

  def _resolve(self, attr: str) -> tuple[str, bool, int | slice]:
    if attr in self._slice_cache:
      return self._slice_cache[attr]
    resolved = self._indexer.resolve(self._kind, self._view, self.id, attr)
    self._slice_cache[attr] = resolved
    return resolved

  def __getattr__(self, attr: str) -> torch.Tensor:
    field, is_batch, idx = self._resolve(attr)
    target = getattr(self._wrapper, field)
    return target[:, idx] if is_batch else target[idx]

  def set(
      self,
      attr: str,
      value: torch.Tensor | float | int,
      env_mask: torch.Tensor | None = None,
  ) -> None:
    """Sets the attribute across all worlds or worlds selected by ``env_mask``."""
    field, is_batch, idx = self._resolve(attr)
    target = getattr(self._wrapper, field)
    if not is_batch:
      target[idx] = value
      return
    if env_mask is None:
      target[:, idx] = value
    else:
      curr = target[:, idx]
      mask = env_mask.view(-1, *([1] * (curr.ndim - 1)))
      target[:, idx] = torch.where(mask, value, curr)


class BoundDataAccessor:
  """Binds a Data object."""

  def __init__(
      self,
      data_wrapper: "TorchWrapper",
      model_wrapper: "TorchWrapper",
      specs: Union[Sequence[mujoco.MjStruct], mujoco.MjStruct],
  ):
    self.data = data_wrapper
    self.model = model_wrapper
    self.prefix = ""
    is_single = isinstance(specs, mujoco.MjStruct)
    self.specs: tuple[mujoco.MjStruct, ...] = (
        (specs,) if is_single else tuple(specs)
    )

    ids = []
    for spec in self.specs:
      # TODO: check model signature against spec signature
      if spec.id < 0:
        raise ValueError(f"Invalid spec ID: {spec.id}.")

      if spec.id < 0:
        raise KeyError(f"invalid id: {spec.id}")
      elif isinstance(spec, mujoco.MjsBody):
        pass
      elif isinstance(spec, mujoco.MjsJoint):
        self.prefix = "jnt_"
      elif isinstance(spec, mujoco.MjsGeom):
        self.prefix = "geom_"
      elif isinstance(spec, mujoco.MjsSite):
        self.prefix = "site_"
      elif isinstance(spec, mujoco.MjsLight):
        self.prefix = "light_"
      elif isinstance(spec, mujoco.MjsCamera):
        self.prefix = "cam_"
      elif isinstance(spec, mujoco.MjsTendon):
        self.prefix = "ten_"
      elif isinstance(spec, mujoco.MjsActuator):
        self.prefix = "actuator_"
      elif isinstance(spec, mujoco.MjsSensor):
        self.prefix = "sensor_"
      elif isinstance(spec, mujoco.MjsEquality):
        self.prefix = "eq_"
      else:
        raise ValueError("invalid spec type")
      ids.append(spec.id)

    if is_single:
      ids = ids[0]

    self._init_from_ids(data_wrapper, model_wrapper, self.prefix, ids)

  @classmethod
  def _from_ids(
      cls,
      data_wrapper: "TorchWrapper",
      model_wrapper: "TorchWrapper",
      prefix: str,
      ids: int | Sequence[int],
  ) -> "BoundDataAccessor":
    accessor = cls.__new__(cls)
    accessor.specs = ()
    accessor._init_from_ids(data_wrapper, model_wrapper, prefix, ids)
    return accessor

  def _init_from_ids(
      self,
      data_wrapper: "TorchWrapper",
      model_wrapper: "TorchWrapper",
      prefix: str,
      ids: int | Sequence[int],
  ) -> None:
    self.data = data_wrapper
    self.model = model_wrapper
    self.prefix = prefix
    self.device = data_wrapper.qpos.device
    self.id = torch.tensor(ids, dtype=torch.int, device=self.device)
    self._id_index_key: int | torch.Tensor = (
        ids if isinstance(ids, int) else self.id.to(dtype=torch.long)
    )
    self._index_cache = {}
    if self.prefix == "sensor_":
      self.sensordata_id = _span_indices(
          model_wrapper.sensor_adr[self.id],
          model_wrapper.sensor_dim[self.id],
      )
      self._sensordata_index_key = _resolve_index_key(self.sensordata_id)
    elif self.prefix == "jnt_":
      typ = model_wrapper.jnt_type[self.id]
      qpos_num = sum((typ == jt) * jt.qpos_width() for jt in JointType)
      dof_num = sum((typ == jt) * jt.dof_width() for jt in JointType)
      self.qpos_id = _span_indices(
          model_wrapper.jnt_qposadr[self.id],
          torch.as_tensor(qpos_num, device=self.device),
      )
      self.dof_id = _span_indices(
          model_wrapper.jnt_dofadr[self.id],
          torch.as_tensor(dof_num, device=self.device),
      )
      self._qpos_index_key = _resolve_index_key(self.qpos_id)
      self._dof_index_key = _resolve_index_key(self.dof_id)
    elif self.prefix == "actuator_":
      self.ctrl_id = _span_indices(
          model_wrapper.actuator_ctrladr[self.id],
          model_wrapper.actuator_ctrlnum[self.id],
      )
      self.act_id = _span_indices(
          model_wrapper.actuator_actadr[self.id],
          model_wrapper.actuator_actnum[self.id],
      )
      self.out_id = _actuator_out_indices(model_wrapper, self.id)
      self._ctrl_index_key = _resolve_index_key(self.ctrl_id)
      self._act_index_key = _resolve_index_key(self.act_id)
      self._out_index_key = _resolve_index_key(self.out_id)
    elif not self.prefix:
      self.mocap_id = model_wrapper.body_mocapid[self._id_index_key]
      self._mocap_index_key = _resolve_index_key(self.mocap_id)

  def __getname(self, name: str):  # pylint: disable=unused-private-member
    """Get the name of the attribute and check if the type is correct."""
    if name == "sensordata":
      if self.prefix == "sensor_":
        return name
      raise AttributeError("sensordata is not available for this type")
    if name in ("ctrl", "act", "act_dot"):
      if self.prefix == "actuator_":
        return name
      raise AttributeError(f"{name} is not available for this type")
    if (
        name == "qpos"
        or name == "qvel"
        or name == "qacc"
        or name.startswith("qfrc_")
    ):
      if self.prefix == "jnt_":
        return name
      raise AttributeError(
          "qpos, qvel, qacc, qfrc are not available for this type"
      )
    return self.prefix + name

  def _get_indices_cached(self, name: str) -> int | torch.Tensor:
    if name in self._index_cache:
      return self._index_cache[name]
    idx = self._index_cache[name] = self._get_indices(name)
    return idx

  def _get_indices(self, name: str) -> int | torch.Tensor:
    """Returns a host-sync-free indexing key (`int` or 1-D `torch.long`)."""
    if name == "sensordata":
      return self._sensordata_index_key
    if name == "qpos":
      return self._qpos_index_key
    if name == "qvel" or name == "qacc" or name.startswith("qfrc_"):
      return self._dof_index_key
    if name == "ctrl":
      return self._ctrl_index_key
    if name in ("act", "act_dot"):
      return self._act_index_key
    if self.prefix == "actuator_" and name in ("length", "velocity", "force"):
      return self._out_index_key
    if name in ("mocap_pos", "mocap_quat"):
      return self._mocap_index_key
    return self._id_index_key

  def __getattr__(self, name: str) -> torch.Tensor:
    """Gets data for the bound object(s) across all worlds."""
    target_tensor = getattr(self.data, self.__getname(name))
    indices = self._get_indices_cached(name)
    # NB: the returned tensor will not mutate the underlying data.
    return target_tensor[:, indices]

  def set(
      self,
      name: str,
      value: torch.Tensor,
      env_mask: torch.Tensor | None = None,
  ) -> None:
    """Sets data for the bound object(s) across all worlds."""
    target_tensor = getattr(self.data, self.__getname(name))
    indices = self._get_indices_cached(name)
    if env_mask is None:
      target_tensor[:, indices] = value
    else:
      curr = target_tensor[:, indices]
      mask = env_mask.view(-1, *([1] * (curr.ndim - 1)))
      target_tensor[:, indices] = torch.where(mask, value, curr)


@dataclasses.dataclass(frozen=True)
class BoundTreeAccessor:
  """Binds a Data object to a kinematic subtree rooted at a body."""

  root: BoundDataAccessor | None
  joints: BoundDataAccessor | None
  bodies: BoundDataAccessor


class BoundModelAccessor:
  """Binds a Model object."""

  def __init__(
      self,
      model_wrapper: "TorchWrapper",
      specs: Union[Sequence[mujoco.MjStruct], mujoco.MjStruct],
  ):
    self.model = model_wrapper
    self.prefix = ""
    is_single = isinstance(specs, mujoco.MjStruct)
    self.specs: tuple[mujoco.MjStruct, ...] = (
        (specs,) if is_single else tuple(specs)
    )

    ids = []
    for spec in self.specs:
      # TODO: check model signature against spec signature
      if spec.id < 0:
        raise ValueError(f"Invalid spec ID: {spec.id}.")

      if spec.id < 0:
        raise KeyError(f"invalid id: {spec.id}")
      elif isinstance(spec, mujoco.MjsBody):
        self.prefix = "body_"
      elif isinstance(spec, mujoco.MjsJoint):
        self.prefix = "jnt_"
      elif isinstance(spec, mujoco.MjsGeom):
        self.prefix = "geom_"
      elif isinstance(spec, mujoco.MjsSite):
        self.prefix = "site_"
      elif isinstance(spec, mujoco.MjsLight):
        self.prefix = "light_"
      elif isinstance(spec, mujoco.MjsCamera):
        self.prefix = "cam_"
      elif isinstance(spec, mujoco.MjsMesh):
        self.prefix = "mesh_"
      elif isinstance(spec, mujoco.MjsHField):
        self.prefix = "hfield_"
      elif isinstance(spec, mujoco.MjsPair):
        self.prefix = "pair_"
      elif isinstance(spec, mujoco.MjsTendon):
        self.prefix = "tendon_"
      elif isinstance(spec, mujoco.MjsActuator):
        self.prefix = "actuator_"
      elif isinstance(spec, mujoco.MjsSensor):
        self.prefix = "sensor_"
      elif isinstance(spec, mujoco.MjsNumeric):
        self.prefix = "numeric_"
      elif isinstance(spec, mujoco.MjsText):
        self.prefix = "text_"
      elif isinstance(spec, mujoco.MjsTuple):
        self.prefix = "tuple_"
      elif isinstance(spec, mujoco.MjsKey):
        self.prefix = "key_"
      elif isinstance(spec, mujoco.MjsEquality):
        self.prefix = "eq_"
      elif isinstance(spec, mujoco.MjsExclude):
        self.prefix = "exclude_"
      elif isinstance(spec, mujoco.MjsSkin):
        self.prefix = "skin_"
      elif isinstance(spec, mujoco.MjsMaterial):
        self.prefix = "material_"
      else:
        raise ValueError("invalid spec type")
      ids.append(spec.id)

    if is_single:
      ids = ids[0]

    self.device = model_wrapper.geom_pos.device
    self.id = torch.tensor(ids, dtype=torch.int, device=self.device)
    self._id_index_key: int | torch.Tensor = (
        ids if isinstance(ids, int) else self.id.to(dtype=torch.long)
    )

    # Pre-compute and cache the mapped DOF indices for joint bound accessors.
    if self.prefix == "jnt_":
      ids_1d = self.id.unsqueeze(0) if self.id.ndim == 0 else self.id
      mask_dof = ids_1d.unsqueeze(1) == model_wrapper.dof_jntid.unsqueeze(0)
      self.dof_id = mask_dof.nonzero(as_tuple=True)[1].to(self.id.dtype)
      self._dof_index_key = _resolve_index_key(self.dof_id)
    elif self.prefix == "actuator_":
      self.ctrl_id = _span_indices(
          model_wrapper.actuator_ctrladr[self.id],
          model_wrapper.actuator_ctrlnum[self.id],
      )
      self.out_id = _actuator_out_indices(model_wrapper, self.id)
      self._ctrl_index_key = _resolve_index_key(self.ctrl_id)
      self._out_index_key = _resolve_index_key(self.out_id)

  def __getname(self, name: str) -> str:  # pylint: disable=unused-private-member
    candidate = self.prefix + name
    fields = _union_mj_fields()["Model"]
    if candidate in fields:
      # return prefix + name if it is a valid Model field
      return candidate
    if name in fields:
      # return name if it is a valid Model field (e.g. dof_* on a jnt_ prefix)
      return name
    raise AttributeError(f"'{name}' is not a recognized model field.")

  def _get_indices(self, name: str) -> int | torch.Tensor:
    """Returns a host-sync-free indexing key (`int` or 1-D `torch.long`)."""
    if name.startswith("dof_") and self.prefix == "jnt_":
      return self._dof_index_key
    if self.prefix == "actuator_":
      # Map per-control model fields (nu) via ctrladr and ctrlnum.
      if name in ("actuator_ctrllimited", "actuator_ctrlrange"):
        return self._ctrl_index_key
      # Map per-output model fields (nout) via outadr and outnum.
      if name in (
          "actuator_gear",
          "actuator_acc0",
          "actuator_length0",
          "actuator_lengthrange",
      ):
        return self._out_index_key
    return self._id_index_key

  def __getattr__(self, name: str) -> torch.Tensor:
    """Gets model field for the bound object(s) across all worlds."""
    name = self.__getname(name)
    target_tensor = getattr(self.model, name)
    indices = self._get_indices(name)
    # NB: single-entity binds return a view that aliases the model tensor.
    if _union_mj_fields()["Model"][name].is_batch:
      return target_tensor[:, indices]
    return target_tensor[indices]

  def set(
      self,
      name: str,
      value: torch.Tensor,
      env_mask: torch.Tensor | None = None,
  ) -> None:
    """Sets model field for the bound object(s) across all worlds."""
    name = self.__getname(name)
    target_tensor = getattr(self.model, name)
    indices = self._get_indices(name)
    if not _union_mj_fields()["Model"][name].is_batch:
      target_tensor[indices] = value
      return

    if env_mask is None:
      target_tensor[:, indices] = value
    else:
      curr = target_tensor[:, indices]
      mask = env_mask.view(-1, *([1] * (curr.ndim - 1)))
      target_tensor[:, indices] = torch.where(mask, value, curr)


def _resolve_index_key(idx: torch.Tensor) -> int | torch.Tensor:
  """Converts a cached index tensor into a sync-free indexing key."""
  if idx.ndim == 0:
    return int(idx.item())
  return idx.to(dtype=torch.long)


def _span_indices(adr: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
  """Expands start addresses and counts into an index tensor."""
  if adr.shape:
    idx = []
    for a, n in zip(adr.tolist(), num.tolist()):
      idx.extend(range(a, a + n))
    return torch.tensor(idx, dtype=torch.int, device=adr.device)
  n = int(num)
  if n != 1:
    a = int(adr)
    return torch.arange(a, a + n, dtype=torch.int, device=adr.device)
  return adr


def _actuator_out_indices(
    model: TorchWrapper[mjw.Model | mujoco.MjModel], idx: torch.Tensor
) -> torch.Tensor:
  """Maps actuator IDs to output indices."""
  if isinstance(model.obj, mujoco.MjModel):
    outadr = torch.from_numpy(model.obj.actuator_outadr).to(idx.device)
    outnum = torch.from_numpy(model.obj.actuator_outnum).to(idx.device)
    return _span_indices(outadr[idx], outnum[idx])
  return idx


def _tile_field(wp_array: wp.array, nworld: int) -> wp.array:
  """Tiles fields that are not batched to nworld.

  Args:
    wp_array: warp array to tile.
    nworld: the number of worlds to tile the field to.

  Returns:
    The tiled warp array.
  """
  src = _wp_to_torch(wp_array)
  dst = src.repeat((nworld,) + (1,) * (src.ndim - 1)).contiguous()
  dst_wp_array: Any = wp.from_torch(dst, dtype=wp_array.dtype)
  dst_wp_array._is_batched = True  # pylint: disable=protected-access
  return dst_wp_array


def _obj_has_array(obj: Any) -> bool:
  """Checks recursively if an object contains arrays."""
  if isinstance(obj, wp.array) or isinstance(obj, np.ndarray):
    return True

  if isinstance(obj, (mujoco.MjOption, mjw.Option)):
    return True

  for attr in vars(obj):
    if _obj_has_array(getattr(obj, attr)):
      return True

  return False


def _array_has_batched_attr(array: wp.array | np.ndarray) -> bool:
  """Checks if a Warp or numpy array has an is_batched=True attribute."""
  if isinstance(array, np.ndarray):
    return False
  return hasattr(array, "_is_batched") and array._is_batched  # pylint: disable=protected-access


@dataclasses.dataclass(frozen=True)
class MjField:

  name: str
  is_batch: bool  # whether the field is batched in MuJoCo Warp
  shape: tuple[str, ...]  # the shape of the field in MuJoCo Warp


@functools.lru_cache(maxsize=1)
def _union_mj_fields() -> dict[str, dict[str, MjField]]:
  """Returns the union of fields in MuJoCo and MuJoCo Warp."""
  mj_model_fields = mj_structs.STRUCTS["mjModel"].fields
  mj_data_fields = mj_structs.STRUCTS["mjData"].fields
  mj_opt_fields = mj_structs.STRUCTS["mjOption"].fields
  mjw_model_annotations = mjw.Model.__annotations__
  mjw_data_annotations = mjw.Data.__annotations__
  mjw_opt_annotations = mjw.Option.__annotations__

  fields = {}
  for obj_name, mj_fields, mjw_annotations in (
      ("Model", mj_model_fields, mjw_model_annotations),
      ("Data", mj_data_fields, mjw_data_annotations),
      ("Option", mj_opt_fields, mjw_opt_annotations),
  ):
    fields[obj_name] = {}
    for mj_field in mj_fields:
      if mj_field.name in ("contact", "efc", "stat"):  # pyrefly: ignore[missing-attribute]
        continue
      name = mj_field.name
      mjw_name = (
          _DERIVED_WARP_DATA_QUATS[name]
          if obj_name == "Data" and _is_derived_from_quat(name)
          else name
      )
      if mjw_name not in mjw_annotations:
        continue

      # get the MJWarp shape.
      shape = ()
      if hasattr(mjw_annotations[mjw_name], "shape"):
        shape = mjw_annotations[mjw_name].shape
        dtype = getattr(mjw_annotations[mjw_name], "dtype", None)
        if dtype is not None and hasattr(dtype, "_shape_"):
          shape = shape + dtype._shape_  # pylint: disable=protected-access
      if mjw_name != name:
        shape = shape[:-1] + (3, 3)

      is_batch = bool(shape) and shape[0] in ("*", "nworld")

      # MuJoCo Warp stores mutable C scalars (e.g. flg_gravcomp) as shape-(1,)
      # arrays; record canonical shape () so _get_view_shape views them as 0-D.
      if (
          shape == (1,)
          and isinstance(mj_field, mj_structs.StructFieldDecl)
          and mj_field.array_extent is None
          and isinstance(mj_field.type, mj_structs.ValueType)
      ):
        shape = ()

      if not _shape_annotations_compatible(mj_field, shape, is_batch):  # pyrefly: ignore[bad-argument-type]
        continue

      fields[obj_name][name] = MjField(
          name=name, is_batch=is_batch, shape=shape  # pyrefly: ignore[bad-argument-type]
      )

  return fields


@functools.cache
def get_batch_mj_fields(obj_type: MjObjType) -> frozenset[str]:
  """Returns the names of batched fields for the given MjObjType."""
  obj_type_to_key = {
      MjObjType.MJ_MODEL: "Model",
      MjObjType.MJW_MODEL: "Model",
      MjObjType.MJ_DATA: "Data",
      MjObjType.MJW_DATA: "Data",
      MjObjType.MJ_OPTION: "Option",
      MjObjType.MJW_OPTION: "Option",
  }
  key = obj_type_to_key.get(obj_type)
  if key is None:
    raise ValueError(f"Unsupported MjObjType: {obj_type!r}")
  return frozenset(
      name for name, f in _union_mj_fields()[key].items() if f.is_batch
  )


def _shape_annotations_compatible(
    mj_field: mj_structs.StructFieldDecl,
    mjw_shape: list[str | int],
    is_batch: bool,
) -> bool:
  """Checks that MJ and MJW shape annotations are compatible."""
  mjw_shape = mjw_shape[is_batch:]  # ignore mjw batch dim
  has_arr_extent = hasattr(mj_field, "array_extent")
  if has_arr_extent and hasattr(mj_field.type, "extents"):
    return mj_field.type.extents == mjw_shape

  if has_arr_extent and mj_field.array_extent is None:
    return True

  mj_shape = [
      getattr(mujoco, a, a) if isinstance(a, str) else a
      for a in mj_field.array_extent  # pyrefly: ignore[not-iterable]
  ]
  mjw_shape_int = [i for i in mjw_shape if isinstance(i, int)]
  mj_shape_int = [i for i in mj_shape if isinstance(i, int)]
  if np.prod(mjw_shape_int) != np.prod(mj_shape_int):
    return False

  # Normalize actuator dimension names: the MuJoCo MIMO refactoring split "nu"
  # into "nactuator" (objects), "nu" (controls), and "nout" (force outputs).
  # Allow "nactuator" and "nout" to match "nu" for backward/forward compatibility.
  act_dim_aliases = {"nactuator": "nu", "nout": "nu"}
  mjw_shape_str = [
      act_dim_aliases.get(i, i) for i in mjw_shape if not isinstance(i, int)
  ]
  mj_shape_str = [
      act_dim_aliases.get(i, i) for i in mj_shape if not isinstance(i, int)
  ]
  if mjw_shape_str != mj_shape_str:
    return False

  return True


def _check_mjfield_support(obj_type: MjObjType, name: str) -> None:
  """Checks if the given name is a valid field accessor for the given object type."""
  if obj_type in (MjObjType.MJ_DATA, MjObjType.MJW_DATA):
    if name not in _union_mj_fields()["Data"]:
      raise AttributeError(
          f"{name} is not a supported field accessor for mjData/mjWarpData."
      )
    return
  if obj_type in (MjObjType.MJ_MODEL, MjObjType.MJW_MODEL):
    if name not in _union_mj_fields()["Model"]:
      raise AttributeError(
          f"{name} is not a supported field accessor for mjModel/mjWarpModel."
      )
    return
  if obj_type in (MjObjType.MJ_OPTION, MjObjType.MJW_OPTION):
    if name not in _union_mj_fields()["Option"]:
      raise AttributeError(
          f"{name} is not a supported field accessor for mjOption/mjWarpOption."
      )
    return


def _should_add_batch_dim(obj_type: MjObjType, name: str) -> bool:
  """Returns True if a batch dimension should be added for this field."""
  if obj_type not in (
      MjObjType.MJ_DATA,
      MjObjType.MJ_MODEL,
      MjObjType.MJ_OPTION,
  ):
    return False  # MuJoCo Warp fields already have batch dimensions added.
  obj_type_to_fields_key = {
      MjObjType.MJ_DATA: "Data",
      MjObjType.MJ_MODEL: "Model",
      MjObjType.MJ_OPTION: "Option",
  }
  fields_key = obj_type_to_fields_key[obj_type]
  field = _union_mj_fields()[fields_key][name]
  return field.is_batch


def _get_view_shape(
    obj_type: MjObjType,
    name: str,
    val: np.ndarray | wp.array,
    add_batch_dim: bool,
    nworld: int,
) -> tuple[int, ...] | None:
  """Computes view shape if array ndim doesn't match the canonical MjField shape."""
  fields_key = {
      MjObjType.MJ_MODEL: "Model",
      MjObjType.MJW_MODEL: "Model",
      MjObjType.MJ_DATA: "Data",
      MjObjType.MJW_DATA: "Data",
      MjObjType.MJ_OPTION: "Option",
      MjObjType.MJW_OPTION: "Option",
  }.get(obj_type)
  if fields_key is None:
    return None

  field: MjField = _union_mj_fields()[fields_key][name]
  val_shape = (
      tuple(_wp_to_torch(val).shape) if isinstance(val, wp.array) else val.shape
  )
  if add_batch_dim:
    val_shape = (nworld,) + val_shape

  if len(field.shape) == len(val_shape):
    return None

  view_shape, idx = [], 0
  for dim in field.shape:
    if isinstance(dim, int):
      if idx < len(val_shape) and val_shape[idx] == dim:
        idx += 1  # only advance index if it matches expected dim.
      view_shape.append(dim)
    else:
      if idx >= len(val_shape):
        return None
      view_shape.append(val_shape[idx])
      idx += 1

  if np.prod(view_shape) != np.prod(val_shape):
    # Could not find an MJW compatible view shape for the field. We may
    # want to raise an AssertionError at some point.
    return None

  return tuple(view_shape)
