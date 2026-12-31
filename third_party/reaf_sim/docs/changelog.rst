Changelog
=========

Upcoming Version (not yet released)
-----------------------------------

.. admonition:: Breaking changes
   :class: attention

   - Removed deprecated ``get_substep_measurements`` and ``process_substep_measurements`` from
     :class:`~reaf.simulation.torch.Device` and :class:`~reaf.simulation.torch.SubstepMeasurementsProcessor`.
   - :class:`~reaf.simulation.torch.ZeroRewardProvider` now emits scalar ``(nworld,)`` rewards with
     ``specs.Array(shape=(), dtype=np.float32)`` instead of ``(nworld, 1)`` / ``shape=(1,)``, matching
     :class:`~reaf.simulation.torch.FunctionalRewardProvider` and
     :class:`~reaf.simulation.torch.PassthroughRewardProvider`.
   - :meth:`~reaf.simulation.torch.TaskLayer.validate_spec` now validates ``required_features_keys()`` for the reward
     provider, termination checkers, and discount provider in addition to feature producers.
   - Custom-``__init__`` :mod:`~reaf.simulation.torch.flat_scene` config classes (``Term``, ``Obs``, ``Reward``,
     ``Metric``, ``Component``) now reject ``dataclasses.replace(...)`` with ``TypeError``, ``Obs`` and ``Metric`` now
     accept ``func_or_key`` positionally only, and ``ObsGroup`` rejects non-``Obs`` entries in ``terms`` and keyword
     arguments.

     **Migration:** Use ``copy.copy``/``copy.deepcopy`` or re-instantiate config objects instead of
     ``dataclasses.replace(...)``, and pass ``Obs``/``Metric``'s first argument positionally.

- Supported outer CUDA graph capture in :class:`~reaf.simulation.torch.Simulator` (inline ``mjw.*`` dispatch when
  ``wp.get_device(xpu_device).is_capturing`` is ``True``) and in-place ``TimeStep.step_type`` updates in
  :class:`~reaf.simulation.torch.Environment` across resets.
- Stopped mutating caller configs (``Term.params`` and ``Component.runtime_params``) during device transfer,
  snapshotted ``Term.curricula``, and moved tensor parameters (including nested ``Term.params``) across ``flat_scene``
  task-layer components (including ``feature_producers`` and ``reward_provider``) and resetters, functional providers,
  :class:`~reaf.simulation.torch.MeasurementDevice`, and term-based resetters.
- Rejected empty term sets in :class:`~reaf.simulation.torch.FunctionalRewardProvider` (use
  :class:`~reaf.simulation.torch.ZeroRewardProvider` instead), handled empty term sets cleanly in
  :class:`~reaf.simulation.torch.FunctionalTerminationChecker`, registered resolved reward and discount
  providers (default and custom) by name in :class:`~reaf.simulation.torch.TaskLayer`, and fixed ``Impl.CPP``
  ``float32`` input casting across feature producers, observation lifecycle hooks, and termination checkers.
- Added :func:`~reaf.simulation.torch.randomize_dcmotor` to randomize ``<dcmotor>`` actuator ``kp``, ``kd``, and
  bus voltage (``vmax``, optionally shared per world).
- Added ``broadcast_axes`` to :func:`~reaf.simulation.torch.randomize_field` and ``noise.build_modifier``.
- Pre-primed Warp field tiling and ``bind_pattern`` caches in
  :meth:`~reaf.simulation.torch.DomainRandomizationResetter.on_startup` for ``trigger="reset"`` terms via an
  all-``False`` ``env_mask`` dry-run.
- Moved tensor fields inside ``Noise`` and other ``optree``-registered dataclasses (``namespace="reaf_sim"``) to
  ``xpu_device`` on attach.
- Added ``mjOBJ_PAIR`` (``pair_``) support and tuple-key shared draws (e.g. ``(0, 1)`` for isotropic
  ``pair_friction``) to :func:`~reaf.simulation.torch.randomize_field`.
- Extended :meth:`~reaf.simulation.torch.TorchWrapper.bind_pattern` to wrapped ``Data`` and added
  :meth:`~reaf.simulation.torch.TorchWrapper.bind_tree` returning ``BoundTreeAccessor`` (``.root``, ``.joints``,
  ``.bodies``) for kinematic subtrees.

Version 1.1.1 (December 16, 2026)
---------------------------------

- Added ``use_default_post_processors`` option to :func:`~reaf.simulation.torch.randomize_field` to opt out of default
  field post-processors (such as ``body_inertia`` rescaling on ``body_mass``) directly.
- Added ``reduce`` option (and optional ``env_mask``) to :meth:`~reaf.simulation.torch.TaskLayer.get_episode_metrics`
  and :meth:`~reaf.simulation.torch.MetricProvider.get_episode_metrics` to return unreduced ``(nworld,)`` per-world
  metric tensors.
- Added :meth:`~reaf.simulation.torch.Device.privileged_measurements_keys` and ``privileged_measurements`` on
  :class:`~reaf.simulation.torch.ActuatorDevice`, :class:`~reaf.simulation.torch.ArticulatedDevice`, and
  :class:`~reaf.simulation.torch.FreeDevice` to preserve clean pre-processor readings under
  ``privileged/<device>/<field>``.
- Added :class:`~reaf.simulation.torch.EncoderBias` and ``flat_scene.DeviceLayer.command_measurement_processors`` for
  coupled command/measurement processors at the device boundary.
- Added ``enable_grad`` option to :class:`~reaf.simulation.torch.Environment` and
  :class:`~reaf.simulation.torch.flat_scene.Environment` to preserve PyTorch autograd through
  :class:`~reaf.simulation.torch.TaskLayer` and custom differentiable :class:`~reaf.simulation.torch.DeviceLayer`
  implementations (e.g., learned world models).
- Added :class:`~reaf.simulation.torch.RangefinderDevice` for site and camera depth sensing.
- Replaced ``dm-tree`` with ``optree`` (via ``gdm_robotics.interfaces.types``) to remove the transitive ``dm-tree``
  dependency and added Python 3.15 support.
- Fixed ``TorchWrapper`` rejecting ``xmat``, ``ximat``, ``geom_xmat`` and ``site_xmat`` on MuJoCo Warp builds that
  still store rotation matrices on ``Data`` (`#410 <https://github.com/google-deepmind/mujoco_playground/issues/410>`__).

Version 1.1.0 (November 23, 2026)
---------------------------------

.. admonition:: Breaking changes
   :class: attention

   - Removed deprecated DACL/TLL compatibility shims.

.. admonition:: Breaking changes
   :class: attention

   - :class:`~reaf.simulation.torch.TorchWrapper` ``bind()`` and ``bind_pattern()`` now preserve the element dimension
     for single-element sequences (e.g., ``(nworld, 1, ...)`` instead of ``(nworld, ...)``).

     **Migration:** Pass a single ``MjStruct`` (``bind(spec)``) to omit the element dimension, or account for the
     element axis (dim 1) when binding sequences or patterns.

- Added ``backend="optix"`` option to :class:`~reaf.simulation.torch.CameraDevice` for NVIDIA RTX GPU accelerated
  ray-traced rendering via ``warp-optix``.
- Added declarative ``curriculum`` support on :class:`~reaf.simulation.torch.flat_scene.Term` with ``global_step``
  tracking.
- Added Python 3.14 and PyTorch 2.15 support.

Version 1.0.1 (November 8, 2026)
--------------------------------

Task Layer
^^^^^^^^^^

- Added ``on_step`` and ``on_begin_stepping`` lifecycle hooks to :class:`~reaf.simulation.torch.FeatureProducer` and
  :class:`~reaf.simulation.torch.ObservationSpaceAdapter` so ``produce_features`` and ``observations_from_features``
  remain side-effect free across partial resets.

- :class:`~reaf.simulation.torch.FunctionalObservationAdapter` now advances history and draws per-step noise in
  ``on_step`` and ``on_begin_stepping`` (with ``Obs.noise`` sized by ``nworld``); ``apply_noise(op="replace")``
  returns a copy.

Common Devices
^^^^^^^^^^^^^^

- Built-in devices now implement :meth:`~reaf.simulation.torch.Device.get_measurements`, and camera devices render in
  ``on_substep`` and ``on_begin_stepping`` while ``get_measurements`` returns the cached frame without rendering.

Bugs Fixed
^^^^^^^^^^

- :class:`~reaf.simulation.torch.FunctionalObservationAdapter` no longer pushes a duplicate observation into the
  history of non-resetting environments on partial resets (or under ``AutoResetMode.NO_SYNC``).

Version 1.0.0 (November 6, 2026)
--------------------------------

Device Layer
^^^^^^^^^^^^
.. admonition:: Breaking changes
   :class: attention

   - Refactored lifecycle hooks in :class:`~reaf.simulation.torch.Device` and
     :class:`~reaf.simulation.torch.SubstepMeasurementsProcessor` to separate state updates from measurement reads:

     **Migration:** Move state updates into ``on_substep`` / ``on_step`` / ``on_begin_stepping`` and replace
     ``get_substep_measurements`` / ``process_substep_measurements`` with
     :meth:`~reaf.simulation.torch.Device.get_measurements` /
     :meth:`~reaf.simulation.torch.SubstepMeasurementsProcessor.process_measurements`.

- Refactored lifecycle hooks in :class:`~reaf.simulation.torch.Device`:
    * ``on_substep`` is triggered after every physics substep
    * ``on_step`` is triggered on the final physics substep, after ``on_substep`` and before ``get_measurements``.
    * ``on_begin_stepping`` is triggered after resets, once the state is final.
    * ``get_measurements`` replaces the now deprecated ``get_substep_measurements``.

- Refactored lifecycle hooks in :class:`~reaf.simulation.torch.SubstepMeasurementsProcessor`:
    * ``on_substep`` is triggered after every physics substep.
    * ``on_begin_stepping`` is triggered after resets, once the state is final.
    * ``process_measurements`` replaces the now deprecated ``process_substep_measurements``.

Task Layer
^^^^^^^^^^

- Added :class:`~reaf.simulation.torch.MetricProvider`, :class:`~reaf.simulation.torch.FunctionalMetricProvider`, and
  :class:`~reaf.simulation.torch.flat_scene.Metric` for per-episode metric reductions (``mean``, ``last``, ``max``,
  ``sum``).

Common Devices
^^^^^^^^^^^^^^
.. admonition:: Breaking changes
   :class: attention

   - Removed ``ActuatorDevice.configure_spec()`` and its ``transmission`` parameter.

     **Migration:** Define actuators in the MJCF or ``MjSpec`` before device initialization;
     :class:`~reaf.simulation.torch.ActuatorDevice` now infers transmission types from the compiled ``MjModel``.

- Added :class:`~reaf.simulation.torch.TactileDevice` (`mjSENS_TACTILE`) with optional Laplacian smoothing and 2D
  spatial observation plots in the :mod:`mujoco.studio` viewer.

- Added ``<dcmotor>`` and MIMO actuator support to :class:`~reaf.simulation.torch.TorchWrapper` and
  :class:`~reaf.simulation.torch.ActuatorDevice`.

- After a reset, every history slot of :class:`~reaf.simulation.torch.ContactSensorDevice` holds the reset reading
  instead of zeros, and its history also advances while the device is dark.

- After a reset, delayed :class:`~reaf.simulation.torch.StochasticSubstepMeasurements` keys read the reset reading until
  the delay has passed. Keys without delay apply their bias and latest noise sample to the current reading, and readings
  pass through until the processor has seen a substep or reset.

Bugs Fixed
^^^^^^^^^^

- After a partial reset, :class:`~reaf.simulation.torch.DeviceLayer` only refreshes the measurements of the reset
  environments.

- :class:`~reaf.simulation.torch.ContactSensorDevice` and
  :class:`~reaf.simulation.torch.StochasticSubstepMeasurements` no longer advance their history and delay buffers for
  environments that are not reset.

- Features observers and loggers no longer run twice per step when any environment resets.

0.0.1
-----

Initial open-source release of `reaf-sim` (:mod:`reaf.simulation.torch`).
