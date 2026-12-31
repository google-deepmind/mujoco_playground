Changelog
=========

MuJoCo Playground follows `MuJoCo's semantic versioning
<https://github.com/google-deepmind/mujoco/blob/main/VERSIONING.md>`_
(`SUPERMAJOR.MAJOR.MINOR_OR_PATCH`).

Upcoming Version
----------------

- Added relief printmaking evaluation suite (``printmaking/{straight_line,clear_rect,curved_arc}/fr3``)
  under ``mujoco_playground.tasks.evaluation.mujoco.printmaking`` on Franka FR3 across 11 mm soft rubber
  (default), 3 mm soft-cut, and 3.2 mm traditional linoleum substrates, with ``target_print_rgb`` reference
  drawings, 6-axis block F/T sensing, and 640×480 overhead, closeup-side, and wrist RGB cameras
  (CPU-only ``impl="cpp"``, ``nworld=1``).
- Added Franka FR3 Duo bimanual simulation model and device (``robots/fr3_duo``).
- Added modular Robotiq 2F-85 parallel-jaw gripper simulation model and device (``robots/robotiq_2f85``).
- Added an opt-in, visual-only ``theme="holiday"`` option to the ``box_taping`` evaluation task.
- Added CPU IPC deformable cardboard box taping evaluation tasks (``box_taping/easy/dual_yam`` and ``box_taping/hard/dual_yam``)
  under ``mujoco_playground.tasks.evaluation.mujoco.box_taping`` with a default dual-YAM (``yam_linear_4310``)
  embodiment, pure MuJoCo/NumPy scoring, and pre-settled keyframes.
- Re-exported ``compose``, ``SceneFn``, ``EmbodimentFn``, and ``TaskFn`` from ``mujoco_playground.evaluation``.
- Fixed friction randomization in the Trossen WidowX AI pick cube tasks: the cube's friction overrode every smaller value
  sampled for the gripper pads, and the other finger collision geoms were not randomized. All finger collision geoms now
  have contact priority 1 and are randomized.

Version 1.1.1 (December 16, 2026)
---------------------------------

- Added ``mujoco_playground.tasks.evaluation`` scene helpers and resetters (``scene_utils``, ``KeyframeResetter``, ``HomeResetter``).
- Added ``mujoco_playground._src.evaluation.composition`` contract for composing scenes, embodiments, and tasks.
- Added ``mujoco_playground.evaluation.registry`` (``EvalRegistry``, ``load``) and ``playground eval`` CLI.
- Added internal batched evaluation runner under ``mujoco_playground._src.evaluation.runner`` (``EvalSummary``,
  slot-refill ``run_episodes`` over ``gdm_robotics.interfaces.policy.Policy``).
- Added ``mujoco_playground.evaluation`` loop-agnostic evaluation contract backed by ``TaskLayer.metrics``
  (``eval/success``, ``eval/failure``, ``eval/progress``, ``eval/max_progress``).
- Added Dyna Robotics Taku mobile manipulator simulation model (``robots/dyna_taku``).
- Replaced ``dm-tree`` with ``gdm_robotics.interfaces.types.tree_map`` (backed by ``optree``) to remove the
  transitive ``dm-tree`` dependency and added Python 3.15 support.

Version 1.1.0 (November 23, 2026)
---------------------------------

.. admonition:: Breaking changes
   :class: attention

   - Replaced ``safari-sdk`` with plain JSON-encoded ``mcap`` in ``real`` episodic logging; legacy
     ``tf.train.Example`` MCAP logs are no longer readable.
   - Replaced ``lerobot[feetech]`` with ``rustypot`` for SO-101 serial control.

- Added ``playground`` CLI entrypoint.
- Added Python 3.14 and PyTorch 2.15 support (`#386 <https://github.com/google-deepmind/mujoco_playground/issues/386>`__, `#393 <https://github.com/google-deepmind/mujoco_playground/issues/393>`__).
- Migrated SO-101 teleop and ``tabletop_v0`` viewers to MuJoCo Studio.

Version 1.0.1 (November 8, 2026)
--------------------------------

- ``SO101Follower``, ``YamFollower``, and ``BodyTrackingDevice`` now implement ``get_measurements`` instead of
  ``get_substep_measurements``.
- ``RslRlVecEnvWrappercfg.is_finite_horizon`` now defaults to ``False`` to enable timeout bootstrapping.
- ``MotionReferenceProducer`` and ``SmoothCartesianIKProcessor`` advance state in ``on_step`` / ``on_begin_stepping``
  for partial resets.
- Restored Linux CUDA 13 PyTorch runtime dependencies in ``uv.lock``
  (`#382 <https://github.com/google-deepmind/mujoco_playground/issues/382>`__).

Version 1.0.0 (November 6, 2026)
--------------------------------

Rebuilt on `reaf-sim` (`reaf.simulation.torch`) and MuJoCo Warp (CUDA for GPU
training; CPU is also supported) with declarative `flat_scene` environments,
paired `sim/` and `real/` robot packages (SO-101, YAM, Trossen WXAI, Unitree
G1), RSL-RL training, teleop, `mujoco.sysid`, and sim-to-real deployment. The
original RSS 2025 JAX/MJX/Brax environments ended at `0.2.0` on PyPI and remain
available under `rss2025/`.
