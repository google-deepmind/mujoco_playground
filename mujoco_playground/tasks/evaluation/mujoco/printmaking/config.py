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

"""Configuration dataclasses and uncalibrated presets for block carving.

Substrate cutting parameters (shear yield stress, fracture toughness, rake
friction, and edge-ploughing force) are first-principles starting estimates
from orthogonal cutting literature; calibrate them on a 6-axis F/T sensor via
straight bench cuts before deploying policies to hardware.
"""

from __future__ import annotations

import dataclasses
import math
import types
from typing import Literal

import numpy as np

ExitMode = Literal['snap', 'hinged']
GougeProfile = Literal['v', 'u']
Rgb = tuple[float, float, float]


@dataclasses.dataclass(frozen=True)
class SubstrateSpec:
  """Material, geometric, and visual parameters of a relief carving block.

  Attributes:
    name: Preset identifier.
    size_x_m: Block length along the block-local X axis in meters.
    size_y_m: Block width along the block-local Y axis in meters.
    thickness_m: Nominal carvable layer height above the mount plane in meters.
    base_thickness_m: Solid skirt thickness below z=0 for hfield prisms.
    grid_spacing_m: Heightfield XY vertex spacing in meters.
    tau_y_pa: Atkins shear yield stress in Pascals.
    fracture_energy_j_m2: Atkins ductile fracture toughness R in J/m^2.
    rake_friction: Coulomb friction coefficient on the tool rake face.
    bevel_friction: Coulomb sliding friction on the outer bevel underside.
    plough_force_per_m: Edge-radius ploughing intercept force per unit width.
    youngs_modulus_pa: Effective chip elastic modulus in Pascals.
    yield_stress_pa: Uniaxial yield stress governing plastic curl and tear-off.
    density_kg_m3: Bulk density in kg/m^3.
    bevel_stiffness_n_m2: Normal floor-support stiffness per unit contact width.
    bevel_damping_ns_m2: Normal floor-support damping per unit contact width.
    flank_stiffness_n_m2: Lateral pry stiffness per unit buried depth.
    backing_height_m: Top of the woven backing layer above z=0 in meters.
    backing_snag_force_n: Extra drag impulse scale when snagging backing fibers.
    has_backing: Whether the block has a fibrous jute/hessian backing layer.
    exit_mode: Default chip detachment regime on upward stroke exit.
    curl_radius_m: Nominal plastic curl radius of the extruded shaving.
    skin_thickness_m: Depth removed before the stained top skin exposes core.
    skin_rgb: Linear/sRGB top-surface albedo in [0, 1].
    core_rgb: Freshly carved core albedo in [0, 1].
    backing_rgb: Exposed backing albedo in [0, 1].
    platen_mass_kg: Combined mass of block and mounting plate above F/T sensor.
    clog_sensitivity: Dimensionless flute-clog accumulation rate scale.
    stribeck_ratio: Extra low-speed friction fraction (v -> 0 stick-slip).
    stribeck_vel_m_s: Characteristic slip velocity for Stribeck decay (m/s).
    mean_chip_length_m: Mean arc length between Poisson mid-cut chip breaks (m).
    tau_heterogeneity_std: Fractional 1-sigma spatial variation in tau_y(x, y).
    fracture_heterogeneity_std: Fractional 1-sigma spatial variation in R(x, y).
    thickness_variation_m: Smooth 1-sigma initial thickness variation (m).
    heterogeneity_seed: Deterministic RNG seed for spatial property maps.
  """

  name: str
  size_x_m: float = 0.15
  size_y_m: float = 0.10
  thickness_m: float = 0.003
  base_thickness_m: float = 0.012
  grid_spacing_m: float = 0.00025
  tau_y_pa: float = 1.2e6
  fracture_energy_j_m2: float = 550.0
  rake_friction: float = 0.55
  bevel_friction: float = 0.50
  plough_force_per_m: float = 250.0
  youngs_modulus_pa: float = 5.0e6
  yield_stress_pa: float = 5.0e6
  density_kg_m3: float = 1150.0
  bevel_stiffness_n_m2: float = 3.5e6
  bevel_damping_ns_m2: float = 1.2e4
  flank_stiffness_n_m2: float = 6.0e3
  backing_height_m: float = 0.0
  backing_snag_force_n: float = 0.0
  has_backing: bool = False
  exit_mode: ExitMode = 'hinged'
  curl_radius_m: float = 0.004
  skin_thickness_m: float = 0.00008
  skin_rgb: Rgb = (0.14, 0.22, 0.34)
  core_rgb: Rgb = (0.88, 0.85, 0.78)
  backing_rgb: Rgb = (0.45, 0.35, 0.22)
  platen_mass_kg: float = 0.28
  clog_sensitivity: float = 0.15
  stribeck_ratio: float = 0.25
  stribeck_vel_m_s: float = 0.006
  mean_chip_length_m: float = 0.045
  tau_heterogeneity_std: float = 0.0
  fracture_heterogeneity_std: float = 0.0
  thickness_variation_m: float = 0.0
  heterogeneity_seed: int = 0


@dataclasses.dataclass(frozen=True)
class GougeSpec:
  """Geometry and mass parameters of a flange-mounted relief gouge.

  Tool-local frame convention: origin sits at the sharp cutting apex, +X points
  forward into uncut stock along the groove axis, +Y points left across the
  gouge mouth, and +Z points upward out of the open concave flute. Right-hand
  pitch theta > 0 about +Y tilts +X downward into the block; the outer bevel
  lies flush with a horizontal floor when theta == bevel_angle_rad.

  Attributes:
    name: Preset identifier.
    profile: Cross-section shape ('v' or 'u').
    width_m: Mouth width across +Y/-Y in meters.
    v_angle_rad: Full included angle for 'v' profiles in radians.
    u_depth_m: Maximum trough depth for 'u' profiles in meters.
    bevel_angle_rad: Outer (outcannel) bevel angle in radians.
    blade_length_m: Exposed fluted blade length behind the apex in meters.
    bevel_length_m: Length of the outer bevel facet behind the apex in meters.
    shank_length_m: Rigid shank/ferrule length between blade and collet.
    collet_length_m: Keyed flange-mount collet length in meters.
    flange_tilt_rad: Fixed mount angle between FR3 +Z flange axis and +X_tool.
    blade_thickness_m: Visual wall thickness of the steel trough in meters.
    num_edge_samples: Quadrature points sampled across the cutting edge.
    tool_mass_kg: Combined mass of collet, ferrule, and steel blade in kg.
  """

  name: str
  profile: GougeProfile = 'v'
  width_m: float = 0.003
  v_angle_rad: float = math.radians(60.0)
  u_depth_m: float = 0.0015
  bevel_angle_rad: float = math.radians(24.0)
  blade_length_m: float = 0.036
  bevel_length_m: float = 0.0035
  shank_length_m: float = 0.045
  collet_length_m: float = 0.035
  flange_tilt_rad: float = math.radians(55.0)
  blade_thickness_m: float = 0.0005
  num_edge_samples: int = 25
  tool_mass_kg: float = 0.14


DEFAULT_ARM_KP: tuple[float, ...] = (
    3000.0,
    3000.0,
    2500.0,
    2500.0,
    1500.0,
    1500.0,
    1200.0,
)
DEFAULT_ARM_KV: tuple[float, ...] = (
    180.0,
    180.0,
    150.0,
    150.0,
    90.0,
    90.0,
    75.0,
)


@dataclasses.dataclass(frozen=True)
class CarvingConfig:
  """Top-level configuration for the MuJoCo block-carving simulation.

  Attributes:
    substrate: Carving block material and grid parameters.
    gouge: Attached cutting gouge geometry.
    timestep_s: Physics integration timestep in seconds.
    block_center_xy_m: Block center (x, y) in the world frame.
    table_top_z_m: Table surface elevation in meters.
    ft_sensor_height_m: Height of the pedestal/F/T sensor body in meters.
    platen_height_m: Rigid aluminum mounting plate height above sensor.
    arm_kp: Per-joint position-servo stiffness for the 7 FR3 joints.
    arm_kv: Per-joint position-servo damping for the 7 FR3 joints.
    tile_cells: Quad count per side of each shaving-only heightfield tile.
    texels_per_cell: Dynamic albedo texture oversampling per heightfield cell.
    velocity_reg_m_s: Smooth tanh regularization scale for zero-speed drag.
    max_active_ribbon_nodes: Centerline node capacity of the active curl skin.
    ribbon_step_m: Cut advance interval between extruded ribbon nodes.
    max_debris_curls: Ring-buffer capacity for pooled freejoint shavings.
    debris_nodes_per_curl: Centerline node count per detached curl skin slot.
    shaving_capsules_per_slot: Capsule collider count along each freejoint curl.
    shaving_min_mass_kg: Lower mass floor (kg) for solver conditioning.
    enable_chip_breakage: Whether Poisson mid-cut breakage emits fragments.
    self_feed_thrust_scale: Scale factor on negative Merchant self-feed thrust.
    tcp_offset_tool_m: Optional physical TCP calibration error in tool frame
      (m).
  """

  substrate: SubstrateSpec
  gouge: GougeSpec
  timestep_s: float = 0.001
  block_center_xy_m: tuple[float, float] = (0.48, 0.0)
  table_top_z_m: float = 0.0
  ft_sensor_height_m: float = 0.032
  platen_height_m: float = 0.012
  arm_kp: tuple[float, ...] = DEFAULT_ARM_KP
  arm_kv: tuple[float, ...] = DEFAULT_ARM_KV
  tile_cells: int = 64
  texels_per_cell: int = 1
  velocity_reg_m_s: float = 0.002
  max_active_ribbon_nodes: int = 64
  ribbon_step_m: float = 0.0010
  max_debris_curls: int = 32
  debris_nodes_per_curl: int = 24
  shaving_capsules_per_slot: int = 6
  shaving_min_mass_kg: float = 2.0e-6
  enable_chip_breakage: bool = True
  self_feed_thrust_scale: float = 0.25
  tcp_offset_tool_m: tuple[float, float, float] = (0.0, 0.0, 0.0)

  @property
  def block_base_z_m(self) -> float:
    """World Z elevation of the block's z=0 plane (bottom of lino sheet)."""
    return self.table_top_z_m + self.ft_sensor_height_m + self.platen_height_m

  @property
  def block_top_z_m(self) -> float:
    """World Z elevation of the uncarved block top surface."""
    return self.block_base_z_m + self.substrate.thickness_m

  @property
  def ft_site_z_m(self) -> float:
    """World Z elevation of the 6-axis F/T measurement frame."""
    return self.table_top_z_m + self.ft_sensor_height_m


SUBSTRATES: types.MappingProxyType[str, SubstrateSpec] = (
    types.MappingProxyType({
        # Thick (11 mm) Japanese rubber/vinyl carving block (Hinodewashi
        # Hankeshikun thickness; Seed Horu Navi is ~10.7 mm), with a thin dark
        # top wash over a cream core for high groove contrast. Uses uncalibrated
        # SoftCut-like cutting parameters until measured on a bench F/T sensor.
        'hinodewashi_hankeshikun_stained': SubstrateSpec(
            name='hinodewashi_hankeshikun_stained',
            thickness_m=0.011,
            tau_y_pa=1.0e6,
            fracture_energy_j_m2=500.0,
            rake_friction=0.58,
            bevel_friction=0.52,
            plough_force_per_m=220.0,
            youngs_modulus_pa=4.0e6,
            yield_stress_pa=4.5e6,
            exit_mode='hinged',
            curl_radius_m=0.0045,
            skin_rgb=(0.14, 0.22, 0.34),
            core_rgb=(0.90, 0.87, 0.80),
            platen_mass_kg=0.42,
            clog_sensitivity=0.12,
            stribeck_ratio=0.30,
            mean_chip_length_m=0.055,
        ),
        # Soft PVC-based carving block; thin dark acrylic/ink wash
        # over cream PVC-based SoftCut keeps groove contrast high.
        'essdee_softcut_stained': SubstrateSpec(
            name='essdee_softcut_stained',
            thickness_m=0.003,
            tau_y_pa=1.0e6,
            fracture_energy_j_m2=500.0,
            rake_friction=0.58,
            bevel_friction=0.52,
            plough_force_per_m=220.0,
            youngs_modulus_pa=4.0e6,
            yield_stress_pa=4.5e6,
            exit_mode='hinged',
            curl_radius_m=0.0045,
            skin_rgb=(0.14, 0.22, 0.34),
            core_rgb=(0.90, 0.87, 0.80),
            clog_sensitivity=0.12,
            stribeck_ratio=0.30,
            mean_chip_length_m=0.055,
        ),
        'essdee_softcut_raw': SubstrateSpec(
            name='essdee_softcut_raw',
            thickness_m=0.003,
            tau_y_pa=1.0e6,
            fracture_energy_j_m2=500.0,
            rake_friction=0.58,
            bevel_friction=0.52,
            plough_force_per_m=220.0,
            youngs_modulus_pa=4.0e6,
            yield_stress_pa=4.5e6,
            exit_mode='hinged',
            curl_radius_m=0.0045,
            skin_rgb=(0.92, 0.89, 0.82),
            core_rgb=(0.86, 0.83, 0.76),
            clog_sensitivity=0.12,
            stribeck_ratio=0.30,
            mean_chip_length_m=0.055,
        ),
        # Traditional linoleum (3.2 mm hessian-backed, warmed
        # to ~body temperature, stained dark burgundy/slate).
        'essdee_traditional_lino': SubstrateSpec(
            name='essdee_traditional_lino',
            thickness_m=0.0032,
            tau_y_pa=5.5e6,
            fracture_energy_j_m2=1400.0,
            rake_friction=0.40,
            bevel_friction=0.35,
            plough_force_per_m=450.0,
            youngs_modulus_pa=2.8e8,
            yield_stress_pa=9.5e6,
            density_kg_m3=1156.0,
            bevel_stiffness_n_m2=7.5e6,
            bevel_damping_ns_m2=2.2e4,
            flank_stiffness_n_m2=1.4e4,
            backing_height_m=0.0006,
            backing_snag_force_n=18.0,
            has_backing=True,
            exit_mode='snap',
            curl_radius_m=0.0030,
            skin_rgb=(0.30, 0.14, 0.16),
            core_rgb=(0.66, 0.64, 0.60),
            backing_rgb=(0.46, 0.36, 0.23),
            clog_sensitivity=0.30,
            stribeck_ratio=0.20,
            mean_chip_length_m=0.018,
        ),
        # Japanese vinyl (Gomuban): 3 mm, built-in blue skin over black core.
        'gomuban': SubstrateSpec(
            name='gomuban',
            thickness_m=0.003,
            tau_y_pa=3.2e6,
            fracture_energy_j_m2=950.0,
            rake_friction=0.42,
            bevel_friction=0.38,
            plough_force_per_m=320.0,
            youngs_modulus_pa=6.0e7,
            yield_stress_pa=7.0e6,
            density_kg_m3=1220.0,
            bevel_stiffness_n_m2=5.5e6,
            bevel_damping_ns_m2=1.6e4,
            flank_stiffness_n_m2=1.0e4,
            exit_mode='snap',
            curl_radius_m=0.0035,
            skin_rgb=(0.15, 0.42, 0.68),
            core_rgb=(0.11, 0.12, 0.13),
            clog_sensitivity=0.20,
            stribeck_ratio=0.25,
            mean_chip_length_m=0.028,
        ),
    })
)

GOUGES: types.MappingProxyType[str, GougeSpec] = types.MappingProxyType({
    'v_60_3mm': GougeSpec(
        name='v_60_3mm',
        profile='v',
        width_m=0.003,
        v_angle_rad=math.radians(60.0),
        bevel_angle_rad=math.radians(24.0),
    ),
    'v_60_1mm': GougeSpec(
        name='v_60_1mm',
        profile='v',
        width_m=0.0012,
        v_angle_rad=math.radians(60.0),
        bevel_angle_rad=math.radians(24.0),
        num_edge_samples=17,
    ),
    'u_4mm': GougeSpec(
        name='u_4mm',
        profile='u',
        width_m=0.004,
        u_depth_m=0.0016,
        bevel_angle_rad=math.radians(22.0),
        num_edge_samples=29,
    ),
    'u_8mm': GougeSpec(
        name='u_8mm',
        profile='u',
        width_m=0.008,
        u_depth_m=0.0018,
        bevel_angle_rad=math.radians(20.0),
        num_edge_samples=37,
    ),
})


def make_config(
    substrate_name: str = 'essdee_softcut_stained',
    gouge_name: str = 'v_60_3mm',
) -> CarvingConfig:
  """Builds a CarvingConfig from named substrate and gouge presets.

  Defaults to `'essdee_softcut_stained'` (3 mm) for direct callers; the
  evaluation registry in `evals.py` defaults to
  `'hinodewashi_hankeshikun_stained'` (11 mm).

  Args:
    substrate_name: Key in `SUBSTRATES`.
    gouge_name: Key in `GOUGES`.

  Returns:
    A `CarvingConfig` configured with the requested presets.
  """
  if substrate_name not in SUBSTRATES:
    raise ValueError(
        f'Unknown substrate {substrate_name!r}; expected one of'
        f' {sorted(SUBSTRATES)}.'
    )
  if gouge_name not in GOUGES:
    raise ValueError(
        f'Unknown gouge {gouge_name!r}; expected one of {sorted(GOUGES)}.'
    )
  return CarvingConfig(
      substrate=SUBSTRATES[substrate_name],
      gouge=GOUGES[gouge_name],
  )


def gouge_profile_z(gouge: GougeSpec, lateral_y_m: np.ndarray) -> np.ndarray:
  """Returns tool-local +Z height above the apex for lateral offsets y."""
  half_w = 0.5 * gouge.width_m
  clamped = np.clip(np.asarray(lateral_y_m, dtype=np.float64), -half_w, half_w)
  if gouge.profile == 'v':
    half_angle = 0.5 * gouge.v_angle_rad
    return np.abs(clamped) / math.tan(half_angle)
  if gouge.profile == 'u':
    normalized = clamped / max(half_w, 1e-9)
    # Smooth semicircular/parabolic sweep normalized to u_depth_m at the rims.
    return gouge.u_depth_m * (
        1.0 - np.sqrt(np.maximum(0.0, 1.0 - normalized**2))
    )
  raise ValueError(f'Unknown gouge profile: {gouge.profile!r}.')


def sample_gouge_edge(
    gouge: GougeSpec, num_samples: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Samples a gouge cutting edge uniformly in arc length from -Y to +Y.

  Args:
    gouge: Gouge profile specification.
    num_samples: Optional override for the number of edge quadrature points.

  Returns:
    Tuple `(ys, zs, ds, normals_local, tangents_local)` where `normals_local`
    (`(N, 3)`) points outward/downward from the concave flute into the block
    and `tangents_local` (`(N, 3)`) runs along the edge from `-Y` to `+Y`.
  """
  n = gouge.num_edge_samples if num_samples is None else num_samples
  if n < 3:
    raise ValueError(f'num_samples must be >= 3, got {n}.')
  half_w = 0.5 * gouge.width_m
  if gouge.profile == 'u':
    # Dense uniform-y lookup for exact arc-length resampling (avoids heavy rim
    # quadrature weights where the U-wall turns nearly vertical).
    theta = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 2001)
    y_dense = half_w * np.sin(theta)
    z_dense = gouge_profile_z(gouge, y_dense)
    seg_d = np.hypot(np.diff(y_dense), np.diff(z_dense))
    arc_d = np.concatenate([[0.0], np.cumsum(seg_d)])
    arc_u = np.linspace(0.0, float(arc_d[-1]), n)
    ys = np.interp(arc_u, arc_d, y_dense)
  elif gouge.profile == 'v':
    ys = np.linspace(-half_w, half_w, n)
  else:
    raise ValueError(f'Unknown gouge profile: {gouge.profile!r}.')
  zs = gouge_profile_z(gouge, ys)
  dy = np.diff(ys)
  dz = np.diff(zs)
  seg = np.hypot(dy, dz)
  ds = np.zeros(n, dtype=np.float64)
  ds[:-1] += 0.5 * seg
  ds[1:] += 0.5 * seg

  # Segment-averaged unit tangent from -Y to +Y, preserving sharp V apex (-Z).
  ty = np.zeros(n, dtype=np.float64)
  tz = np.zeros(n, dtype=np.float64)
  ty[:-1] += dy
  ty[1:] += dy
  tz[:-1] += dz
  tz[1:] += dz
  tnorm = np.maximum(np.hypot(ty, tz), 1e-12)
  ty /= tnorm
  tz /= tnorm
  tangents = np.column_stack([np.zeros(n), ty, tz])
  # Outward-downward normal in the YZ plane: (0, tz, -ty).
  normals = np.column_stack([np.zeros(n), tz, -ty])
  return ys, zs, ds, normals, tangents


def domain_randomize(
    cfg: CarvingConfig, rng: np.random.Generator
) -> CarvingConfig:
  """Returns a copy of cfg with randomized cutting, compliance, and TCP terms."""
  sub = cfg.substrate
  new_sub = dataclasses.replace(
      sub,
      tau_y_pa=sub.tau_y_pa * float(rng.uniform(0.65, 1.45)),
      fracture_energy_j_m2=sub.fracture_energy_j_m2
      * float(rng.uniform(0.65, 1.45)),
      rake_friction=float(
          np.clip(sub.rake_friction * rng.uniform(0.75, 1.30), 0.15, 0.95)
      ),
      bevel_friction=float(
          np.clip(sub.bevel_friction * rng.uniform(0.75, 1.30), 0.12, 0.95)
      ),
      plough_force_per_m=sub.plough_force_per_m * float(rng.uniform(0.7, 1.8)),
      curl_radius_m=sub.curl_radius_m * float(rng.uniform(0.7, 1.4)),
      stribeck_ratio=float(
          np.clip(sub.stribeck_ratio * rng.uniform(0.6, 1.5), 0.0, 0.8)
      ),
      mean_chip_length_m=sub.mean_chip_length_m * float(rng.uniform(0.6, 1.5)),
      tau_heterogeneity_std=float(rng.uniform(0.08, 0.16)),
      fracture_heterogeneity_std=float(rng.uniform(0.10, 0.20)),
      thickness_variation_m=float(rng.uniform(0.00010, 0.00025)),
      heterogeneity_seed=int(rng.integers(1, 2**31 - 1)),
  )
  kp_scale = float(rng.uniform(0.75, 1.25))
  tcp_err = tuple(float(v) for v in rng.normal(0.0, 0.0005, size=3))
  return dataclasses.replace(
      cfg,
      substrate=new_sub,
      arm_kp=tuple(k * kp_scale for k in cfg.arm_kp),
      tcp_offset_tool_m=(tcp_err[0], tcp_err[1], tcp_err[2]),
  )
