# Relief Printmaking Evaluation Suite

<p align="center">
  <img width="720" src="https://www.gstatic.com/reaf-sim/printmaking/hero_carving_ft/0/hero_carving_ft.webp" alt="Franka FR3 carving the MuJoCo wordmark into a stained relief block with live 6-axis force-torque telemetry">
</p>

*Scripted Franka FR3 demo carving the MuJoCo wordmark (not a registered task)
with a 4 mm U-gouge on the 11 mm stained block, played back at 5.5× during
carving and 1× during retract and wind clearing.*

In relief printmaking (such as linocut or rubber-block carving), you cut away
the negative space from a flat block so that ink rolled across the remaining
raised surface transfers the positive drawing onto paper. This suite simulates
relief block carving in CPU MuJoCo using a single Franka FR3 arm (loaded from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)) with an
angled, flange-mounted carving gouge and a 6-axis force-torque sensor mounted
beneath a 150 × 100 mm block.

## Tasks and Substrates

<p align="center">
  <img width="720" src="https://www.gstatic.com/reaf-sim/printmaking/tasks_overview/0/tasks_overview.webp" alt="Overview of the straight line, clear rectangle, and curved arc printmaking tasks with target prints and camera views">
</p>

Evaluations are registered in
`mujoco_playground.tasks.evaluation.mujoco.printmaking.evals.REGISTRY` across
three target patterns and three substrate presets (uncalibrated first-principles
cutting parameters):

| Target | Gouge | Geometry | Default target depth |
| :--- | :--- | :--- | :--- |
| `straight_line` | `v_60_3mm` (60°, 3 mm V-gouge) | 48 × 1.1 mm centerline groove | 1.2 mm |
| `clear_rect` | `u_4mm` (4 mm U-gouge) | 32 × 12 mm rectangular pocket | 1.3 mm |
| `curved_arc` | `v_60_3mm` (60°, 3 mm V-gouge) | R = 54 mm, 48° circular arc | 0.9 mm |

Registered substrate presets:

- **`hinodewashi_hankeshikun_stained` (default):** 11 mm soft rubber/vinyl
  carving block (matching the thickness of Hinodewashi Hankeshikun stamp blocks)
  with a thin dark stain over a cream core
  (`printmaking/{straight_line,clear_rect,curved_arc}/fr3`).
- **`essdee_softcut_stained`:** 3 mm soft PVC carving block with a dark stain
  over a cream core (`printmaking/softcut_stained/{target}/fr3`).
- **`essdee_traditional_lino`:** 3.2 mm hessian-backed traditional linoleum with
  a 0.6 mm woven backing layer (`printmaking/traditional_lino/{target}/fr3`).

Additional presets (`essdee_softcut_raw`, `gomuban`) and gouges (`v_60_1mm`,
`u_8mm`) are defined in `config.py` (calling `config.make_config()` directly
defaults to `essdee_softcut_stained`, whereas `evals.DEFAULT_SUBSTRATE_NAME`
uses `hinodewashi_hankeshikun_stained`).

Because heightfield removal, dynamic per-tile textures, and pooled shaving
inertia updates mutate the live CPU `MjModel`, these tasks strictly require
`impl="cpp"` and `nworld=1`.

## Observations

- `arm_joint_pos` `(7,)`, `arm_joint_vel` `(7,)` (`float32`): Franka FR3 joint
  state.
- `ft_wrench` `(6,)` (`float32`): tared, substep-averaged 6-axis wrench at the
  block base (force in N, torque in N·m).
- `target_print_rgb` `(320, 480, 3)` (`uint8`): anti-aliased monochrome drawing
  in the block's 3:2 aspect ratio (white = carve away to print un-inked, dark =
  keep raised; `+Y` up, matching the overhead camera; call
  `targets.render_target_print(..., mirror_x=True)` to flip horizontally like a
  pulled paper impression).
- `overhead_rgb`, `closeup_side_rgb`, `wrist_cam_rgb` `(480, 640, 3)` (`uint8`,
  10 Hz by default). The uncarved block skin also displays a chalk-like transfer
  guide that disappears once cut past `skin_thickness_m` (0.08 mm).

## Grading and Failure Rules

Grading simulates rolling a soft ink brayer across the live heightfield
(`brayer_bridge_radius_m = 4 mm`, `soft_sag_depth_m = 1.0 mm`, `proud_tol_m =
0.15 mm`): narrow grooves stay un-inked because the brayer bridges across proud
walls, whereas shallow ridges inside a wide cleared pocket still catch ink
("chatter") and do not count as cleared.

- **Progress:** `0.90 * F1` computed from virtual-brayer recall on `target_mask`
  and precision against `forbidden_mask` (outside a per-task tolerance collar
  `margin_m`). Once `recall`, `outside_carved_ratio`, and `chatter_fraction` all
  pass with no failure, the remaining `0.10` tracks retracting the gouge tip to
  `retract_clearance_m = 8 mm` above the nominal block top.
- **Pierced-through tolerance:** Small pinholes inside carved-away regions stay
  un-inked and do not ruin a relief print. On unbacked blocks, only piercing
  more than `max_pierced_area_m2 = 10 mm²` (roughly a 3.2 × 3.2 mm hole, ~160
  cells at 0.25 mm spacing) counts as cutting through.
- **Failures and partial credit:** Exceeding `max_safe_force_n = 80 N`, piercing
  beyond `10 mm²` (unbacked) or `0.25 mm` into woven backing (traditional lino),
  carving past `max_failure_outside_ratio = 2.5`, or driving the gouge tip into
  the mounting platen, F/T pedestal, or below the tabletop sets `failure=True`
  and prevents `success=True`. Even when `failure=True`, `progress` continues
  evaluating the current heightfield as `0.90 * F1` so partial credit reflects
  the final print rather than freezing at a pre-latch score. Pass
  `terminate_on_failure=False` in `make_eval` to let an episode finish and score
  the final print.

Detached shavings are simulated physically for occlusion and realism and are not
scored.

## Simulation Requirements

- **Backend:** CPU only (`impl="cpp"`, `nworld=1`,
  `integrator="implicitfast"`).
- **Timing:** `simulation_timestep=0.001` (1 ms, 1 kHz) and
  `control_timestep=0.02` (50 Hz, 20 substeps per control step). Episode
  horizons are 6 s (`straight_line`, 300 steps), 8 s (`curved_arc`, 400 steps),
  and 20 s (`clear_rect`, 1,000 steps).
- **Rendering:** `CarvingCameraDevice` renders three 640 × 480 RGB cameras at
  10 Hz by default using its own `mujoco.Renderer`. Pass
  `include_cameras=False` to `make_eval` for headless runs.
- **Runtime (initial submission):** At the initial submission (December 2026),
  single-threaded scripted rollouts on the default 11 mm block (Intel Xeon @
  2.20 GHz, NVIDIA A100-40GB for EGL, excluding startup and offline IK) ran at
  2.24× real time when idling (0.45 ms/substep), 0.54–0.75× real time headless
  (1.34–1.86 ms/substep), and 0.42–0.51× real time with all three EGL cameras
  at 10 Hz (1.97–2.37 ms/substep); CPU-only `OSMesa` was not measured and will
  be slower. These figures are not continuously tracked and will probably grow
  stale as core engine and task improvements accumulate.

## Quick Start

```bash
make sync-cpu
uv run --group cpu playground eval \
  --registry=mujoco_playground.tasks.evaluation.mujoco.printmaking.evals \
  --list
MUJOCO_GL=osmesa uv run --group cpu playground eval \
  --registry=mujoco_playground.tasks.evaluation.mujoco.printmaking.evals \
  --eval_id=printmaking/straight_line/fr3 \
  --impl=cpp --num_envs=1 --episodes=1
```

(Omit `MUJOCO_GL=osmesa` on macOS, or use `MUJOCO_GL=egl` on Linux with an EGL
GPU.)

---

## How the Carving Simulation Works

`CarvingDevice` plugs directly into `reaf-sim`'s CPU substep loop
(`set_substep_commands` → `mj_step` → `on_substep` → `on_step`), keeping the
solver in Python so it can mutate `model.hfield_data`, `skin_vert`, and body
inertia in place. The block height `H(x, y)` lives as a `float32` grid (0.25 mm
default spacing; 601 × 401 vertices on a 150 × 100 mm block). Analytical cutting
wrenches enter `data.xfrc_applied` before `mj_step`, material removal commits
afterward in `on_substep`, and tiled `hfield`s, an active 0-DOF `<skin>`, and a
pooled ring buffer of sleeping `freejoint` shavings handle geometry and debris.

### 1. Visual vs. Collision Split

`gouge_blade_vis` and the active `<skin>` use `contype=0`. `hfield` tiles carry
`contype=16, conaffinity=32` (shavings only), so cutting runs at `ncon=0` until
a shaving detaches and lands on the block, returning to `ncon=0` once
`mjENBL_SLEEP` puts settled shavings to sleep. A shaving-only `blade_sweep`
capsule (`group=4`, `contype=64`, `priority=2`, `solref=[0.002, 1]`) lets the
blade flick loose chips without colliding with the block. Shank, collet, bezels,
platen, and optional `backing_floor` are standard rigid colliders.

### 2. Edge Quadrature and Material Removal

Samples along the V/U edge (25 by default for `v_60_3mm`; uniform in arc length
`ds` for U-gouges, uniform in `y` for V-gouges) bilinearly query `H(x, y)` with
a `1.15·dx` forward lookahead past the feathered rim, integrating exact
trapezoidal projected lateral width `dy` and per-sample outward normals.
`commit_cut` lowers `H` monotonically via a vectorized `r^4` footprint across up
to 16 swept substeps and returns the exact removed volume `ΔV = Σ ΔH · dx · dy`.
Optional `domain_randomize` (in `config.py`) adds smooth `10 × 15` bilinearly
upsampled random fields over initial thickness, shear strength, and fracture
toughness, plus `tcp_offset_tool_m` shifting the visual blade, `blade_sweep`,
and effective query tip relative to the nominal `blade_tip` site.

### 3. Substep Injection and Table Force-Torque Sensing

Equal-and-opposite `(F, τ)` (including distributed cross-product couples about
the engaged contact centroid) shift to each body's `xipos` in
`data.xfrc_applied` during `set_substep_commands` before `mj_step`. Mounting
`block` as a jointless child of `worldbody` sends those wrenches straight
through `mj_rnePostConstraint` into `mjSENS_FORCE` and `mjSENS_TORQUE` (negated,
tared on `on_begin_stepping`, and boxcar-averaged across substeps). `commit_cut`
runs only after `mj_step` in `on_substep`.

| Term injected into `xfrc_applied` | Role |
| :--- | :--- |
| `F_cut` (shear + fracture `R` + ploughing + curl) | Forward resistance with 0.08 mm smooth edge engagement, Stribeck low-speed rise, and flute-clog scaling |
| `F_bevel_fric` & `F_bevel_N` | Outer-bevel contact along per-sample outward normals (resists plunge, creates lateral wedging `Fy` on asymmetric cuts, skates below bevel angle) |
| `F_thrust` | Signed Merchant thrust (ratio clamped to `[-0.6, 1.2]`) along per-sample outward normals, including self-feed pull at steep pitches (scaled by `self_feed_thrust_scale`) |
| `F_flank` | One-sided lateral flank pry probing `H(x, y ± Δ_lat)` weighted by sample facing and sideways velocity, plus yaw damping `M_z` |
| `F_cheek` | Sparse read-only outer-cheek/heel support grid (`3 × 7`) behind the cutting edge with tangential friction (active even when the front edge is shallow or skating) |
| `F_backing` (traditional lino only) | Extra drag and normal stop at the woven backing layer (2.6 mm depth on a 3.2 mm sheet) |
| `F_hinge` (soft rubber/soft-cut only) | Upward `+Fz` tension on exit until tether stretch exceeds 6 mm |

Representative reaction forces `-xfrc_block` (acting on the tool, on the 3 mm
soft-cut and 3.2 mm linoleum presets) from
`CarvingMechanics.compute_wrench_and_stage_cut(..., return_breakdown=True)`:
steady biting at `pitch = 24°` (1.15 mm depth, 5.1 N) lands `7.7°` off the
shaft; skating at `7°` (`48.7°`, 2.5 N, `F_cheek = 0.2 N`), digging at `36°`
(`24.4°`, 3.4 N), flank prying (`68.6°`, 11.1 N, `M_z = +15.3 mN·m`), backing
snag (`4.8°`, 76.0 N), and hinged exit pull (`114.0°`, 2.3 N) swing the
resultant sharply across the cone.

### 4. Sparse Tile Uploads

Because `mjr_uploadHField` uploads an entire heightfield at once, the block
splits into `7 × 10` overlapping `64 × 64` tiles with per-tile 1-texel padded
RGB textures (`texrepeat = c / (c + 2)` eliminates `GL_REPEAT` seams;
`hfield_data` is written to `1.0f` post-compile to bypass flat-grid
normalization). Dirty slices sync to CPU `model.hfield_data` on every cutting
substep (waking sleeping shavings over touched tiles). `CarvingCameraDevice`
tracks per-renderer generation counters via `CarvingVisualBridge` and calls
`mjr_uploadHField` and `mjr_uploadTexture` lazily only for touched tiles when
rendering a frame.

### 5. Shavings: Active `<skin>`, Breakage, and Pooled `freejoint`s

While attached, the growing curl is a 0-DOF `<skin>` anchored at the engaged
contact centroid and aligned with the flute's local `+Z` (no collisions). On
exit (`snap` immediately, or `hinged` after tearing at 6 mm), buffer overflow,
or stochastic Poisson mid-cut breakage (boosted by depth and `>55%` area drop,
controlled by `mean_chip_length_m`), it detaches into a 32-slot pre-allocated
ring buffer of `mjSLEEP_INIT` `freejoint` bodies whose joints and bodies are
resolved by name (independent of robot attachment order):

- **Mass and inertia:** integrated from exact removed volume `m = ρ · ΔV`
  (`shaving_min_mass_kg = 2e-6`), with parallel-axis inertia eigendecomposed
  into the body's principal-axis frame.
- **Colliders and visuals:** 6 capsules per slot (`priority=1`, `solref=[0.003,
  1]` so `solmix` does not let chips sag through thin tiles), compiled with
  active bitmasks so `body_bvhadr` is allocated and then parked post-compile.
  Spawn and park refit `body_contype`, `geom_aabb`, `bvh_aabb`, `invweight0`,
  and `geom_fluid` via `mj_setConst(model, scratch_data)` without mutating live
  `data`. A multi-bone `debris_curls_skin` binds each slot's vertices directly
  in its body-local frame (`bindpos=0`, `bindquat=I`).
- **Fluid drag and wind:** capsules enable MuJoCo's ellipsoid fluid model
  (`opt.density = 1.2`, `opt.viscosity = 1.8e-5`). Changing `opt.wind` or
  `opt.gravity` wakes sleeping shavings automatically, so gusts or blade sweeps
  clear chips out of grooves.

### 6. Area Clearing and Groove-Edge Leaning

Overlapping parallel passes accumulate tumbled `freejoint` curls, while the
virtual brayer print flags uncarved ridges above the 1.0 mm paper-sag threshold
as chatter. When riding the edge of an existing groove (`y = 0`, solid `+Y`),
per-sample bevel normals produce a lateral wedging force (`-Fy < 0` on the tool,
pushing toward the `-Y` groove), the active curl stays rooted at the shifted
contact centroid and tilts with flute roll, and `F_flank` resists prying into
solid material while leaving motion into the open groove nearly free.
