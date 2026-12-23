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
"""Configuration for deformable H-tape box sealing (easy empty, hard packed)."""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import math
import re
from typing import Literal
from typing import TypedDict
from typing import Unpack

DifficultyPreset = Literal["easy", "hard"]
ALL_PRESETS: tuple[DifficultyPreset, ...] = ("easy", "hard")

VisualTheme = Literal["default", "holiday"]
ALL_THEMES: tuple[VisualTheme, ...] = ("default", "holiday")

FixtureKind = Literal["tapered_m_top", "parallel_block"]

# Collision bitmasks. Attached robots must use contype within bits 1|2|4
# (default contype=1) so they collide with the box, tape, guns, and bench.
# `<exclude>` ignores flex:geom, so tape isolation uses per-strip bits.
ROBOT_BITS = 7
BIT_BOX = 16
BIT_FILLER = 32
BIT_GUN = 64
BIT_STATIC = 4096
BIT_HOLSTER = 8192

# Per-strip (tape, path, roller) bits indexed by strip order [ctr, ea, eb].
STRIP_BITS: tuple[tuple[int, int, int], ...] = (
    (8, 128, 256),
    (512, 1024, 2048),
    (16384, 32768, 65536),
)
ALL_TAPE_BITS = 8 | 512 | 16384
ALL_ROLLER_BITS = 256 | 2048 | 65536

CA_BOX = (
    ROBOT_BITS
    | ALL_TAPE_BITS
    | BIT_BOX
    | BIT_FILLER
    | BIT_GUN
    | ALL_ROLLER_BITS
    | BIT_STATIC
    | BIT_HOLSTER
)
CA_FILLER = ROBOT_BITS | BIT_BOX | BIT_GUN | ALL_ROLLER_BITS | BIT_STATIC
# BIT_GUN self-included so dropped adjacent guns do not tunnel through each
# other.
CA_GUN = ROBOT_BITS | BIT_BOX | BIT_FILLER | BIT_GUN | BIT_STATIC | BIT_HOLSTER
CA_STATIC = (
    ROBOT_BITS
    | ALL_TAPE_BITS
    | BIT_BOX
    | BIT_FILLER
    | BIT_GUN
    | ALL_ROLLER_BITS
)
CA_HOLSTER = ROBOT_BITS | BIT_BOX | BIT_GUN | ALL_ROLLER_BITS

# Realistic BOPP packing-tape areal density (50 g/m^2).
TAPE_AREAL_DENSITY_KG_M2 = 0.050

_XML_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_ARENA_MEMORY_RE = re.compile(r"^[1-9][0-9]*[KMG]?$")
_NUM_LIST_RE = re.compile(
    r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    r"(?:\s+[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)*$"
)


def validate_xml_identifier(value: str, field_name: str) -> str:
  """Ensures `value` is a safe MJCF identifier without XML metacharacters."""
  if not isinstance(value, str) or not _XML_IDENT_RE.fullmatch(value):
    raise ValueError(
        f"{field_name} must match {_XML_IDENT_RE.pattern!r}, got {value!r}."
    )
  return value


def strip_mass(
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    *,
    areal_density: float = TAPE_AREAL_DENSITY_KG_M2,
) -> float:
  """Returns total strip mass (kg) from grid spacing and areal density."""
  length = (nx - 1) * dx
  width = (ny - 1) * dy
  return round(areal_density * length * width, 6)


@dataclasses.dataclass(frozen=True)
class FixtureSpec:
  """Grasp fixture geometry mounted on top of each tape dispenser."""

  kind: FixtureKind = "tapered_m_top"
  # Desired gripper pinch-site pose expressed in the roller-centered gun frame.
  pinch_pos_in_gun: tuple[float, float, float] = (-0.030, 0.000, 0.172)
  pinch_z_axis: tuple[float, float, float] = (0.05, 0.06, -0.997)
  pinch_x_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
  # Half-extents used when `kind == "parallel_block"`.
  block_half_size: tuple[float, float, float] = (0.020, 0.014, 0.028)
  # Optional `(pos, half_size)` anti-slip step box in pinch-local coords.
  upper_strut_step: (
      tuple[tuple[float, float, float], tuple[float, float, float]] | None
  ) = None
  include_visual_meshes: bool = True

  def __post_init__(self) -> None:
    if self.kind not in ("tapered_m_top", "parallel_block"):
      raise ValueError(f"Unknown fixture kind {self.kind!r}.")
    if any(not math.isfinite(v) or v <= 0.0 for v in self.block_half_size):
      raise ValueError("block_half_size entries must be finite and > 0.")
    if self.upper_strut_step is not None and (
        any(not math.isfinite(v) for v in self.upper_strut_step[0])
        or any(
            not math.isfinite(v) or v <= 0.0 for v in self.upper_strut_step[1]
        )
    ):
      raise ValueError(
          "upper_strut_step entries must be finite with half_size > 0."
      )


def default_fixture_spec() -> FixtureSpec:
  """Returns the canonical parallel-block dispenser fixture."""
  return FixtureSpec(
      kind="parallel_block",
      pinch_pos_in_gun=(-0.030, 0.0, 0.172),
      pinch_z_axis=(0.0, 0.0, -1.0),
      pinch_x_axis=(0.0, 1.0, 0.0),
      block_half_size=(0.024, 0.020, 0.026),
      upper_strut_step=((0.0, 0.0, -0.036), (0.026, 0.0220, 0.0025)),
  )


DEFAULT_HOLSTERS: Mapping[str, tuple[float, float, float, float]] = {
    "ctr": (0.72, -0.30, 0.820, math.pi),
    "ea": (0.72, -0.45, 0.820, math.pi),
    "eb": (0.72, -0.59, 0.820, math.pi),
}


@dataclasses.dataclass(frozen=True)
class StripSpec:
  """One pre-measured standard-runout tape strip and its dispenser bay."""

  name: str  # Prefix: "ctr", "ea", "eb".
  kind: Literal["center", "edge"]
  holster_pos: tuple[float, float, float]
  holster_yaw: float  # Radians about +Z; 0 means nose +X.
  nx: int
  ny: int
  dx: float
  dy: float
  mass: float
  thickness: float
  yield_bend: float = 0.006
  brake_stiffness: float = 0.14
  color: Literal["amber", "blue"] = "amber"
  # Edge strips adhere on top of ctr backing at T-junctions when True.
  collides_with_center: bool = False
  # Edge strips collide/adhere with other edge strips (ea <-> eb) when True.
  collides_with_edges: bool = False
  # Optional per-strip flex radius override (defaults to cfg.tape_radius).
  radius: float | None = None

  def __post_init__(self) -> None:
    validate_xml_identifier(self.name, "StripSpec.name")
    if self.kind not in ("center", "edge"):
      raise ValueError(f"Unknown strip kind {self.kind!r}.")
    if self.color not in ("amber", "blue"):
      raise ValueError(f"Unknown strip color {self.color!r}.")

  @property
  def length(self) -> float:
    return (self.nx - 1) * self.dx

  @property
  def width(self) -> float:
    return (self.ny - 1) * self.dy

  @property
  def nvert(self) -> int:
    return self.nx * self.ny


@dataclasses.dataclass(frozen=True)
class BoxTapingConfig:
  """All tunable parameters for scene generation and success checks."""

  preset: DifficultyPreset = "easy"
  theme: VisualTheme = "default"

  # Table and box placement. box_yaw=-pi/2 puts seam along world Y (local +x at
  # world -y) so the vertical center-tack starts without pre-rotating the box.
  table_x_range: tuple[float, float] = (0.62, 1.38)
  table_y_range: tuple[float, float] = (-0.68, 0.50)
  table_top_z: float = 0.74
  box_cx: float = 1.08
  box_cy: float = 0.06
  box_yaw: float = -0.5 * math.pi

  # Box geometry (L along seam, W across, H major hinge above bottom).
  box_l: float = 0.20
  box_w: float = 0.18
  box_h: float = 0.14
  inset_y_min: float = 0.015
  dz_min: float = 0.006
  maj_flap_len: float = 0.088
  min_flap_len: float = 0.096
  box_nx: int = 5
  box_nz_mid: int = 1
  box_flap_seg: int = 2
  maj_rest_deg: float = 55.0
  min_rest_deg: float = 0.0
  box_unpinned_z_offset: float = 0.0012

  # Box physics.
  box_radius: float = 0.001
  box_mass: float = 0.20
  box_young: float = 3.0e7
  box_poisson: float = 0.3
  box_thickness: float = 0.0030
  box_damping: float = 0.012
  box_yield_bend: float = 0.0065
  box_friction: float = 0.80

  # Overstuffed compressible pillow (hard only; easy is empty).
  has_filler: bool = False
  filler_overstuff: float = 0.022  # ~19.7 mm above minor hinge when settled.
  filler_xy_margin: float = 0.014
  filler_mass: float = 0.06
  filler_young: float = 1600.0
  filler_poisson: float = 0.10
  filler_damping: float = 0.04
  filler_yield: float = 0.0
  filler_count: tuple[int, int, int] = (3, 3, 5)
  filler_cellcount: tuple[int, int, int] = (1, 1, 2)

  # Shared tape physics: 0.6 mm flex radius, 50 g/m^2 areal density. E=80 MPa
  # with t=150 um keeps membrane E*t=12 kN/m while lowering bending E*t^3 to
  # 0.27 mN*m (matching ~50 um, 2.2 GPa BOPP film).
  tape_radius: float = 0.0006
  tape_young: float = 8.0e7
  tape_poisson: float = 0.3
  # Rayleigh damping beta=0.01 s (< box_damping=0.012 s) suppresses nip chatter
  # while staying negligible at 1 Hz.
  tape_damping: float = 0.01
  tape_friction: float = 1.0
  tape_adhesion: float = 14000.0
  tape_gap: float = 0.004

  strips: tuple[StripSpec, ...] = ()
  fixture: FixtureSpec = dataclasses.field(default_factory=default_fixture_spec)
  # Optional target dispenser subtree mass (kg); scales mass and inertia
  # proportionally when set. `None` keeps the nominal ~0.517 kg authored mass.
  gun_mass_kg: float | None = 0.28

  # Shared dispenser parameters: geared pressure roller + hub frictionloss for
  # spill-free unspooling without native geom adhesion (`flg_adhesion=0`).
  spool_mu: float = 0.8
  spool_adhesion: float = 0.0
  spool_fl: float = 0.025
  spool_solreffriction: str = "0.0022 1"
  spool_solimpfriction: str = "0.99 0.999 0.001"
  spool_damp: float = 0.001
  spool_armature: float = 1.0e-4
  spool_press_force: float = 0.8  # Spring pressure roller (N); 0 disables.
  spool_press_deg: float = 6.0  # Angle upstream of drum tangent-off (deg).
  spool_press_geared: bool = True
  spool_press_radius: float = 0.008  # Pressure roller radius (m).
  shroud_play: float = 0.0003
  roller_mu: float = 0.03
  brake_mu: float = 0.25
  brake_springref_offset: float = 0.16

  # Scorer tolerances (hard allows modest outward bulge).
  max_maj_deg: float = 8.0
  min_maj_deg: float = -14.0
  max_min_abs_deg: float = 14.0
  max_seam_gap: float = 0.014

  duration_seconds: int = 300
  timestep: float = 0.002
  solver_iterations: int = 100
  tolerance: float = 1e-6
  arena_memory: str = "512M"
  enable_speculative: bool = True

  box_name: str = "box"
  payload_name: str = "pillow"

  def __post_init__(self) -> None:
    if self.preset not in ALL_PRESETS:
      raise ValueError(f"Unknown preset {self.preset!r}.")
    if self.theme not in ALL_THEMES:
      raise ValueError(
          f"Unknown theme {self.theme!r}; expected one of {ALL_THEMES!r}."
      )
    if (
        not math.isfinite(self.maj_flap_len)
        or not math.isfinite(self.box_w)
        or self.maj_flap_len >= 0.5 * self.box_w
    ):
      raise ValueError("maj_flap_len must be finite and < W/2.")
    if (
        not math.isfinite(self.min_flap_len)
        or not math.isfinite(self.box_l)
        or self.min_flap_len >= 0.5 * self.box_l
    ):
      raise ValueError("min_flap_len must be finite and < L/2.")
    if len(self.strips) > len(STRIP_BITS):
      raise ValueError("Too many strips.")
    if self.gun_mass_kg is not None and (
        not math.isfinite(self.gun_mass_kg) or self.gun_mass_kg <= 0.0
    ):
      raise ValueError(
          f"gun_mass_kg must be finite and > 0, got {self.gun_mass_kg!r}."
      )
    for name, val in (
        ("spool_adhesion", self.spool_adhesion),
        ("spool_fl", self.spool_fl),
        ("spool_press_force", self.spool_press_force),
        ("spool_press_deg", self.spool_press_deg),
    ):
      if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}.")
    for name, val in (
        ("spool_press_radius", self.spool_press_radius),
        ("shroud_play", self.shroud_play),
    ):
      if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}.")
    validate_xml_identifier(self.box_name, "box_name")
    validate_xml_identifier(self.payload_name, "payload_name")
    if not _ARENA_MEMORY_RE.fullmatch(self.arena_memory):
      raise ValueError(f"Invalid arena_memory {self.arena_memory!r}.")
    if not _NUM_LIST_RE.fullmatch(self.spool_solreffriction):
      raise ValueError(
          f"Invalid spool_solreffriction {self.spool_solreffriction!r}."
      )
    if not _NUM_LIST_RE.fullmatch(self.spool_solimpfriction):
      raise ValueError(
          f"Invalid spool_solimpfriction {self.spool_solimpfriction!r}."
      )

  @property
  def box_base_z(self) -> float:
    return self.table_top_z + self.box_unpinned_z_offset

  @property
  def box_top_z(self) -> float:
    return self.box_base_z + self.box_h

  @property
  def seam_half_gap(self) -> float:
    return 0.5 * self.box_w - self.maj_flap_len


def _build_strips(
    *,
    ctr_grid: tuple[int, int, float, float],
    edge_grid: tuple[int, int, float, float],
    cwc: bool,
    ea_eb: bool,
    ctr_mv: float | None,
    edge_mv: float | None,
    edge_radius: float | None,
    holsters: Mapping[str, Sequence[float]] | None = None,
) -> tuple[StripSpec, ...]:
  """Constructs the three holstered strips arranged in a near-x rack at -Y."""
  cnx, cny, cdx, cdy = ctr_grid
  enx, eny, edx, edy = edge_grid
  ctr_mass = (
      strip_mass(cnx, cny, cdx, cdy)
      if ctr_mv is None
      else round(ctr_mv * cnx * cny, 6)
  )
  edge_mass = (
      strip_mass(enx, eny, edx, edy)
      if edge_mv is None
      else round(edge_mv * enx * eny, 6)
  )
  hol = DEFAULT_HOLSTERS if holsters is None else holsters

  def _hol(name: str) -> tuple[tuple[float, float, float], float]:
    h = hol[name]
    return (float(h[0]), float(h[1]), float(h[2])), float(h[3])

  ctr_pos, ctr_yaw = _hol("ctr")
  ea_pos, ea_yaw = _hol("ea")
  eb_pos, eb_yaw = _hol("eb")
  return (
      StripSpec(
          name="ctr",
          kind="center",
          holster_pos=ctr_pos,
          holster_yaw=ctr_yaw,
          nx=cnx,
          ny=cny,
          dx=cdx,
          dy=cdy,
          mass=ctr_mass,
          thickness=1.5e-4,
          yield_bend=0.00225,  # kappa_y = 2*yb/t = 30 rad/m (> 1/48 mm drum).
          brake_stiffness=0.08,
          color="amber",
      ),
      StripSpec(
          name="ea",
          kind="edge",
          holster_pos=ea_pos,
          holster_yaw=ea_yaw,
          nx=enx,
          ny=eny,
          dx=edx,
          dy=edy,
          mass=edge_mass,
          thickness=1.5e-4,
          yield_bend=0.00225,
          brake_stiffness=0.08,
          color="blue",
          collides_with_center=cwc,
          collides_with_edges=ea_eb,
          radius=edge_radius,
      ),
      StripSpec(
          name="eb",
          kind="edge",
          holster_pos=eb_pos,
          holster_yaw=eb_yaw,
          nx=enx,
          ny=eny,
          dx=edx,
          dy=edy,
          mass=edge_mass,
          thickness=1.5e-4,
          yield_bend=0.00225,
          brake_stiffness=0.08,
          color="blue",
          collides_with_center=cwc,
          collides_with_edges=ea_eb,
          radius=edge_radius,
      ),
  )


def v4_strips(
    *,
    cwc: bool = True,
    ea_eb: bool = True,
    ctr_mv: float | None = None,
    edge_mv: float | None = None,
    edge_radius: float | None = None,
    holsters: Mapping[str, Sequence[float]] | None = None,
) -> tuple[StripSpec, ...]:
  """Returns the v4 reference tape strips (32x4 ctr, 21x5 ea/eb)."""
  return _build_strips(
      ctr_grid=(32, 4, 0.010, 0.016),  # L=31 cm, W=48 mm, 128 verts, 0.744 g.
      edge_grid=(21, 5, 0.010, 0.012),  # L=20 cm, W=48 mm, 105 verts, 0.480 g.
      cwc=cwc,
      ea_eb=ea_eb,
      ctr_mv=ctr_mv,
      edge_mv=edge_mv,
      edge_radius=edge_radius,
      holsters=holsters,
  )


def default_strips(
    *,
    cwc: bool = True,
    ea_eb: bool = True,
    ctr_mv: float | None = None,
    edge_mv: float | None = None,
    edge_radius: float | None = None,
    holsters: Mapping[str, Sequence[float]] | None = None,
) -> tuple[StripSpec, ...]:
  """Returns the default tape strips for `make_config`."""
  return v4_strips(
      cwc=cwc,
      ea_eb=ea_eb,
      ctr_mv=ctr_mv,
      edge_mv=edge_mv,
      edge_radius=edge_radius,
      holsters=holsters,
  )


class BoxTapingEvalOverrides(TypedDict, total=False):
  """Typed optional keyword overrides accepted by `make_eval`."""

  theme: VisualTheme
  table_x_range: tuple[float, float]
  table_y_range: tuple[float, float]
  table_top_z: float
  box_cx: float
  box_cy: float
  box_yaw: float
  box_l: float
  box_w: float
  box_h: float
  inset_y_min: float
  dz_min: float
  maj_flap_len: float
  min_flap_len: float
  box_nx: int
  box_nz_mid: int
  box_flap_seg: int
  maj_rest_deg: float
  min_rest_deg: float
  box_unpinned_z_offset: float
  box_radius: float
  box_mass: float
  box_young: float
  box_poisson: float
  box_thickness: float
  box_damping: float
  box_yield_bend: float
  box_friction: float
  has_filler: bool
  filler_overstuff: float
  filler_xy_margin: float
  filler_mass: float
  filler_young: float
  filler_poisson: float
  filler_damping: float
  filler_yield: float
  filler_count: tuple[int, int, int]
  filler_cellcount: tuple[int, int, int]
  tape_radius: float
  tape_young: float
  tape_poisson: float
  tape_damping: float
  tape_friction: float
  tape_adhesion: float
  tape_gap: float
  strips: tuple[StripSpec, ...]
  gun_mass_kg: float | None
  spool_mu: float
  spool_adhesion: float
  spool_fl: float
  spool_solreffriction: str
  spool_solimpfriction: str
  spool_damp: float
  spool_armature: float
  spool_press_force: float
  spool_press_deg: float
  spool_press_geared: bool
  spool_press_radius: float
  shroud_play: float
  roller_mu: float
  brake_mu: float
  brake_springref_offset: float
  max_maj_deg: float
  min_maj_deg: float
  max_min_abs_deg: float
  max_seam_gap: float
  duration_seconds: int
  timestep: float
  solver_iterations: int
  tolerance: float
  arena_memory: str
  enable_speculative: bool
  box_name: str
  payload_name: str


def make_config(
    preset: DifficultyPreset = "easy",
    *,
    fixture: FixtureSpec | None = None,
    **overrides: Unpack[BoxTapingEvalOverrides],
) -> BoxTapingConfig:
  """Builds a `BoxTapingConfig` for the requested difficulty preset."""
  if preset == "easy":
    base: BoxTapingEvalOverrides = {
        "maj_rest_deg": 55.0,
        "min_rest_deg": 0.0,
        "has_filler": False,
        "max_maj_deg": 8.0,
        "min_maj_deg": -14.0,
        "max_min_abs_deg": 14.0,
        "duration_seconds": 300,
        "strips": default_strips(),
    }
  elif preset == "hard":
    base = {
        "maj_rest_deg": 95.0,
        "min_rest_deg": 85.0,
        "has_filler": True,
        "max_maj_deg": 12.0,
        "min_maj_deg": -12.0,
        "max_min_abs_deg": 14.0,
        "max_seam_gap": 0.016,
        "duration_seconds": 360,
        "strips": default_strips(),
    }
  else:
    raise ValueError(f"Unknown preset {preset!r}.")
  base.update(overrides)
  return BoxTapingConfig(
      preset=preset,
      fixture=default_fixture_spec() if fixture is None else fixture,
      **base,
  )
