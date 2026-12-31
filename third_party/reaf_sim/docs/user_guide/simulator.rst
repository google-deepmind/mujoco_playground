Simulator
=========

:class:`~reaf.simulation.torch.Simulator` manages the physics engine and exposes a unified PyTorch tensor interface on
CPU and GPU.

Physics backends
----------------

`reaf-sim` supports two backends via :class:`~reaf.simulation.torch.Impl`:

- ``Impl.CPP``: `MuJoCo <https://github.com/google-deepmind/mujoco>`_ (CPU, ``nworld=1``) for evaluation and debugging.
- ``Impl.WARP``: `MuJoCo Warp <https://github.com/google-deepmind/mujoco_warp>`_ (CPU and GPU) for batched simulation and RL
  training.

Usage
-----

Initialized with an `MjSpec <https://mujoco.readthedocs.io/en/stable/python.html#model-editing>`_,
:class:`~reaf.simulation.torch.Simulator` compiles the model, allocates buffers, and can be stepped standalone without
an :class:`~reaf.simulation.torch.Environment`:

.. code-block:: python

    import mujoco
    from reaf.simulation.torch import Impl, Simulator

    spec = mujoco.MjSpec.from_string(...)
    sim = Simulator(mj_spec=spec, nworld=16, xpu_device="cuda:0", impl=Impl.WARP)

    sim.reset()      # Reset state (mj_resetData / mjw.reset_data)
    sim.step()       # Advance 1 physics substep
    sim.step_n(5)    # Advance 5 physics substeps
    sim.forward()    # Recompute kinematics and dynamics without advancing time

.. note::

   ``sim.step()`` follows the `MuJoCo stepping convention
   <https://mujoco.readthedocs.io/en/stable/computation/index.html#consistency-in-mjdata>`_: it runs forward dynamics
   and then integrates state (``qpos``, ``qvel``, ``act``, ``time``), leaving derived quantities in ``sim.data`` (e.g.,
   ``xpos``, ``sensordata``, forces) one substep behind. Call ``sim.forward()`` to recompute them at the current state.

State and model access
----------------------

``sim.model`` and ``sim.data`` are wrapped in :class:`~reaf.simulation.torch.TorchWrapper`, providing zero-copy PyTorch
tensor views of MuJoCo buffers (sharing memory with ``wp.array`` for ``Impl.WARP`` and NumPy arrays for ``Impl.CPP``) with a leading
``nworld`` dimension:

.. code-block:: python

    qpos = sim.data.qpos  # (nworld, nq)
    sim.data.ctrl[:] = torch.randn_like(sim.data.ctrl)
    sim.data.qvel[env_mask] = 0.0

Named ``MjSpec`` elements (bodies, joints, geoms, actuators, sensors, sites) can be accessed via ``bind``,
``bind_pattern``, or ``bind_tree`` (accepting an ``MjsBody`` or body name and returning ``.root``, ``.joints``, and
``.bodies`` handles for a kinematic subtree).
Passing a single ``MjStruct`` omits the element axis (``(nworld, ...)``), whereas passing a sequence
or calling ``bind_pattern`` always preserves it as dim 1 (``(nworld, n_elements, ...)``, including ``(nworld, 1, ...)``
for single-element matches):

.. code-block:: python

    joint_data = sim.data.bind(sim.model, spec.joint("slider"))
    joint_data.qpos  # (nworld,)
    joint_data.set("qpos", torch.zeros(sim.nworld, device=sim.xpu_device))

    geom_model = sim.model.bind(spec.geom("pole_1"))
    geom_model.geom_size  # (nworld, 3)

    geoms = sim.model.bind([spec.geom("pole_1")])
    geoms.geom_size  # (nworld, 1, 3)

    joints = sim.data.bind_pattern(sim.model, spec, mujoco.mjtObj.mjOBJ_JOINT, ".*_hip")
    joints.qpos  # (nworld, n_matched)

    tree = sim.data.bind_tree(sim.model, "torso")
    tree.root.set("qpos", root_pose, env_mask=env_mask)
    tree.joints.set("qpos", joint_pos, env_mask=env_mask)

Single elements can also be accessed by name or integer ID without an ``MjSpec`` using MuJoCo-style accessors
(``actuator``, ``body``, ``camera``, ``equality``, ``geom``, ``joint``, ``keyframe``, ``light``, ``material``,
``pair``, ``sensor``, ``site``, ``tendon``; ``equality``, ``keyframe``, ``material``, and ``pair`` are model-only).
Use ``.set(attr, value, env_mask=...)`` to write values. Standalone ``TorchWrapper`` instances wrapping Warp objects
must pass ``mj_model=`` to enable named access:

.. code-block:: python

    sim.data.joint("slider").qpos  # (nworld, 1)
    sim.data.joint("slider").set("qpos", 0.0, env_mask=env_mask)
    sim.model.geom("pole_1").set("friction", new_friction, env_mask=env_mask)

Simulation clock
----------------

``sim.clock`` (:class:`~reaf.simulation.torch.Clock`) is the source of truth for simulation time. It maintains integer
counters for per-world ``episode_step`` / ``episode_substep`` (exposed in seconds as ``episode_time`` without float32
accumulation drift) and monotonic ``global_step`` / ``global_substep`` (``global_time``). ``sim.set_episode_step`` syncs
``sim.data.time``, and ``sim.clock.set_global_step`` restores the global step when resuming from a checkpoint.

Modifying model parameters
--------------------------

When model fields (e.g., ``body_mass``, ``geom_size``, ``geom_friction``) are modified in-place through ``sim.model``,
:class:`~reaf.simulation.torch.TorchWrapper` automatically:

- Lazily clones initial field values on first write so ``sim.model.restore_defaults(env_mask)`` can restore baseline
  values on reset without compounding changes across episodes.
- Tracks the minimal required :class:`~reaf.simulation.torch.SetConstLevel` (``NONE``, ``FIXED``, ``KIN0``, ``INERT0``,
  ``FULL``) flushed by ``sim.set_const()`` to recompute derived constants. Per-field levels can be overridden via
  ``set_const_level_override`` on :class:`~reaf.simulation.torch.flat_scene.Sim` /
  :class:`~reaf.simulation.torch.Simulator` (e.g. ``{"body_mass": SetConstLevel.FIXED}``). Downgrading a level skips
  recomputing derived constants for the omitted stages on Warp (e.g. ``body_invweight0``/``dof_invweight0`` remain
  stale); on ``Impl.CPP``, any non-``NONE`` level runs full ``mj_setConst``.

.. code-block:: python

    sim.model.geom_size[env_mask] = new_sizes
    sim.set_const()  # Called automatically during Environment startup and resets

Write tracking relies on :class:`~reaf.simulation.torch.TorchTensor` ``__setitem__``:

- :badge-green:`USE` :green:`Tracked writes:` ``sim.model.<field>[idx] = val`` or ``bound.set("<field>", val)``.
- :badge-red:`AVOID` :red:`Untracked writes:` Augmented assignments (``sim.model.geom_size[idx] += delta``), in-place
  Tensor methods (``.copy_()``, ``.add_()``, ``out=...``), or direct writes to ``_tensor``, ``warp_model``, or
  ``mj_model``.

Graph capture
-------------

With ``Impl.WARP``, :class:`~reaf.simulation.torch.Simulator` captures ``step()``, ``forward()``,
``reset()``, and ``set_const()`` via ``wp.ScopedCapture`` and replays them with ``wp.capture_launch``.
When an outer CUDA graph capture is already active (``wp.get_device(xpu_device).is_capturing`` is ``True``),
those methods dispatch ``mjw.*`` inline on the active stream instead of launching nested Warp graphs.
For external ``torch.cuda.CUDAGraph`` captures, enter ``wp.ScopedStream`` (matching the Torch capture stream) and
``wp.ScopedCapture(..., external=True)`` so Warp attaches to the capture.
Tensor attributes on ``sim.model`` and ``sim.data`` are read-only so device pointers remain fixed across graph replays.

For full signature details, see :class:`reaf.simulation.torch.Simulator` in the :doc:`API reference <../api>`.
