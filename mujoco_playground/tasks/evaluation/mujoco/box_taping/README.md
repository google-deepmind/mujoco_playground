# Box Taping

Bimanual deformable cardboard box sealing evaluation task built on MuJoCo CPU
IPC (Incremental Potential Contact).

<p align="center">
  <img width="640" src="https://www.gstatic.com/reaf-sim/demos/box_taping_hard/0/box_taping_hard.webp" alt="Dual-YAM box_taping/hard closed-loop rollout (~6x speed)">
</p>

*Closed-loop 25 Hz dual-YAM rollout of `box_taping/hard` played back at ~6x
speed using only the 14 arm and gripper actuators (no external forces, welds, or
teleports).*

## Overview

A packing bench holds an unpinned 20x18x14 cm corrugated regular slotted
container (RSC) and three holstered tape dispensers, each pre-loaded with a
single intended-length strip of packing tape. The robot must fold the flaps in
the proper order (minor flaps tucked under major flaps), seal the top with a
full H-tape closure (one amber center strip wrapping down both short walls, plus
two blue edge strips creased over the ends), return all three dispensers upright
to their holsters, and retract hands-off until the package settles.

- **`box_taping/easy/dual_yam`**: Empty hollow box with minor flaps already
  tucked and major flaps open at ~55 deg (300 s episode horizon).
- **`box_taping/hard/dual_yam`**: All four flaps open (minors ~85 deg, majors
  ~95 deg) around a compressible green foam pillow that pushes the flaps back
  open when released untaped (360 s episode horizon).

## Robot & Setup

Both registered presets attach two `yam_linear_4310` arms (with identified joint
armature, dry friction, and position-actuator gains) via `evaluation.compose`:

- **Mounting**: Front-mounted on cylindrical `0.32 m` risers (`r = 0.042 m`)
  bolted to the bench (`x in [0.62, 1.38]`, `y in [-0.68, 0.50]`,
  `table_top_z = 0.74 m`), with bases at `(0.90, +0.36, 1.07)` (left) and
  `(0.90, -0.16, 1.07)` (right), yaw `0`.
- **Actuators & sensors**: 14 position actuators (6 arm joints + 1 coupled
  parallel-jaw gripper per arm), joint position/velocity observations, and both
  wrist D405 cameras (`left/wrist_cam`, `right/wrist_cam`) plus six fixed scene
  cameras (overview, high front, seam side, seam overhead, holster close-up, and
  near-tuck close-up).
- **Dispensers**: Three holstered dispensers along `x = 0.72 m`
  (`y = -0.30, -0.45, -0.59 m`, `z = 0.820 m`, yaw `pi`), scaled proportionally
  to `0.28 kg` each (`gravcomp = 0` on all non-robot bodies) with `48x40x52 mm`
  parallel-block grasp fixtures and an upper anti-slip step matching the gripper
  struts' 3.4-degree flare.
- **Custom embodiments**: `make_eval` accepts `embodiments=...`, `fixture=...`
  (`parallel_block` or `tapered_m_top`), `gun_mass_kg=...`, and bench/holster
  overrides to evaluate alternate bimanual robots on the same scene and scorer.

## Modeling

- **Box**: Unpinned direct `dim="2"` elastic-plastic `<flexcomp>` shell
  (`20x18x14 cm`, `0.20 kg`, `E = 30 MPa`, `t = 3.0 mm`, `radius = 1.0 mm`,
  bending yield `0.0065`, friction `0.80`) with creased hinges and four flaps.
  The `hard` preset adds a `dof="trilinear"` soft foam insert (`0.06 kg`,
  `E = 1600 Pa`, `22 mm` nominal overstuff).
- **Tape**: Direct `dim="2"` elastic-plastic `<flexcomp>` strips matching the
  areal density (`50 g/m^2`) and approximate bending stiffness of BOPP packing
  tape (`E = 80 MPa`, `t = 150 um`, `radius = 0.6 mm`, friction `1.0`). Per-strip
  collision bitmasks isolate tape paths while allowing edge strips to adhere on
  top of the center strip at T-junctions.
- **Pre-cut single strips**: Rather than simulating an un-cuttable continuous
  roll or inserting script-only detachment, each dispenser holds one exact-length
  strip (amber center: `32x4` mesh, `31x4.8 cm`, 128 vertices, `0.744 g`; blue
  edges: `21x5` mesh, `20x4.8 cm`, 105 vertices, `0.480 g`). Pulling to the end
  of the strip cleanly separates the dispenser.
- **Dispenser gun**: Multi-body assembly (`tape_gun` freejoint, spool hinge with
  dry friction, spring-loaded geared pressure roller, outlet pinch brake, and
  wiper flap) with a frictionless tangent-box shroud so strips stay neatly
  threaded without spill before pulling and run out cleanly under tension.
- **Adhesion**: Modeled with one-sided (`adhesionside="neg"`) MuJoCo IPC
  per-strip `adhesion` (`14000`, `gap = 4.0 mm`) on the tape flexes, activating
  automatically when the sticky side is pressed against the box or underlying
  center strip backing while the outer backing stays non-adhesive.

## Evaluation Criteria

`BoxTapingScorer` (pure `mujoco` and `numpy`) checks the full seal geometry and
emits `box_taping/{success,failure,progress}` alongside the standard
`eval/{success,failure,progress,max_progress}` metrics:

- **Box integrity & payload**: Plastic crush (`wall_dev > 50 mm`, corner drop
  `> 55 mm`, or frame-fit RMS `> 30 mm`) latches failure after `0.5 s` of
  consecutive sim time; dropping the box or foam pillow off the bench or
  producing non-finite state latches failure immediately. Transient crush
  spikes, on-bench tipping, and on-bench payload pop-out are recoverable.
- **Flap closure**: Minor flaps tucked within `14 deg` of flat, strictly beneath
  the major flaps in all four quadrants; major flaps closed (`[-14, 8] deg` on
  `easy`, `[-12, 12] deg` on `hard`) with seam gap `<= 14 mm` (`easy`) or
  `<= 16 mm` (`hard`).
- **Center U-wrap**: At least `90%` of the 10 longitudinal bins straddling the
  seam, end gap `<= 22 mm`, no loose/unsevered tape, and both short-wall end
  wraps adhered (`>= 70%` adhesion fraction) to at least `35 mm` depth.
- **Edge L-creases**: Permutation-invariant assignment of the two blue strips to
  the `-X` and `+X` ends, each requiring `>= 85%` top and wall bin coverage,
  `>= 70%` adhered wall fraction (`outward <= 6.5 mm`), and no loose vertices.
- **Reholster, hands-off & dwell**: All three dispensers unthreaded (`> 40 mm`
  from every tape vertex) and seated 1-to-1 upright in the holsters (`< 12 mm`
  XY, `< 8 mm` Z, `z_up > 0.95`, `x_dot > 0.95`), with zero robot contact on any
  `left/` or `right/` body and grasp sites clear of the package box. Once
  package and gun speeds settle (`rms <= 0.03 m/s`, `max <= 0.08 m/s`), the
  state must hold for `0.8 s` of consecutive dwell.
- **Two-stage progress**: `0.00` at reset or latched failure; `(0, 0.85]`
  normalized shaping above reset baseline across flap closure, center wrap, edge
  seals, and post-seal reholsters; `0.88` sealed and reholstered awaiting
  hands-off/unthreading; `0.92` hands-off awaiting settling; `0.95` accumulating
  dwell; `1.00` success.

## Simulation Requirements

- CPU backend only (`impl="cpp"`, `nworld=1`, `integrator="discrete"`).
  `BoxTapingDevice.initialize` raises `ValueError` for other backends or
  `nworld != 1`.
- `simulation_timestep=0.002` (`2.0 ms`) and `control_timestep=0.04` (`25 Hz`,
  20 substeps per control step).
- Pre-settled elastic `home` keyframes (zero plastic deformation and zero
  pre-bonded adhesion) live at `assets/home_key_{easy,hard}.xml` as standard
  MuJoCo `<keyframe>` fragments. Regenerate them after physics edits via
  `assets/settle.py`.
- Rendering uses `BatchedMujocoCameraDevice` (`mujoco.Renderer`).

## Quick Start

Install the CPU dependencies:

```bash
make sync-cpu
```

List registered evaluations:

```bash
uv run --group cpu playground eval \
  --registry=mujoco_playground.tasks.evaluation.mujoco.box_taping.evals \
  --list
```

Inspect a scene interactively:

```bash
uv run --group cpu playground eval \
  --registry=mujoco_playground.tasks.evaluation.mujoco.box_taping.evals \
  --eval_id=box_taping/easy/dual_yam \
  --viewer
```

## Holiday Theme

Pass `theme="holiday"` to `make_config`, `box_taping_scene`, or `make_eval` for
an opt-in, visual-only holiday gift-packing workshop appearance (winter-twilight
skybox, warm wood floor and oak bench, crimson snowflake-wrapped box, cream
foam insert on `hard`, gold center ribbon and emerald edge ribbons, festive
dispenser accents, and static non-colliding background props).

All textures and prop meshes are generated procedurally, and every added geom is
a zero-mass, non-colliding visual geom on `worldbody` outside the active
workspace. Physics and the pre-settled `home` keyframes are unchanged, and
`REGISTRY` stays limited to the canonical `theme="default"` presets
(`box_taping/easy/dual_yam` and `box_taping/hard/dual_yam`). To launch the
holiday theme from the CLI, point `--registry` at `HOLIDAY_REGISTRY`:

```bash
uv run --group cpu playground eval \
  --registry=mujoco_playground.tasks.evaluation.mujoco.box_taping.evals:HOLIDAY_REGISTRY \
  --eval_id=box_taping/hard/dual_yam \
  --viewer
```
