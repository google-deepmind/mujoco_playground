Device layer
============

:class:`~reaf.simulation.torch.DeviceLayer` is the simulation and hardware abstraction boundary in `REAF`. In
`reaf-sim`, :class:`~reaf.simulation.torch.DeviceLayer` manages a collection of
:class:`~reaf.simulation.torch.Device`\ s, coordinates the underlying :class:`~reaf.simulation.torch.Simulator`, and
orchestrates the physics substepping loop.

Architecture
------------

In `reaf-sim`, the :class:`~reaf.simulation.torch.TaskLayer` interacts with the
:class:`~reaf.simulation.torch.DeviceLayer` exclusively via standardized commands and measurements:

- **Command ingestion**: Maps commands (e.g. ``"arm/ctrl"``) into actuator inputs, mocap targets, or applied forces.
- **Physics advancement**: Steps the underlying :class:`~reaf.simulation.torch.Simulator` through intermediate physics
  substeps.
- **Measurement extraction**: Extracts physical states (joint positions, velocities, contact forces, camera pixels) into
  batched PyTorch tensors for the task layer.

Device lifecycle
----------------

Each :class:`~reaf.simulation.torch.Device` follows a standardized lifecycle:

1. **Spec configuration** (``configure_spec``): At scene composition time, before compilation, devices attach required
   bodies, joints, actuators, sensors, sites, or cameras to the uncompiled ``mujoco.MjSpec``.
2. **Initialization** (``initialize``): After the :class:`~reaf.simulation.torch.Simulator` compiles the model, devices
   cache indices or allocate runtime buffers.
3. **Substep commands** (``set_substep_commands``): Before each physics substep, devices write control inputs into the
   simulation.
4. **Substep update** (``on_substep``): After each physics substep, devices advance per-substep state (e.g. history
   buffers or captures at a given substep).
5. **Step update** (``on_step``): On the final physics substep, right after ``on_substep`` and before
   ``get_measurements`` and substep processors, devices advance per-control-step state (holding the prior step's value
   across earlier substeps).
6. **Measurements** (``get_measurements``): Returns the current measurements in a dictionary of tensors. By convention,
   it does not advance any state, since :class:`~reaf.simulation.torch.DeviceLayer` may read a device more than once at
   any point in the device layer lifecycle.
7. **Reset** (``reset``): Clears per-world buffers and sets the initial simulation state of the specified environments
   (via ``env_mask``).
8. **Begin stepping** (``on_begin_stepping``): Records the reset state of the reset environments (e.g. fills history
   buffers with the reset reading). ``on_step`` does not run after resets, so devices that latch per-step state set it
   for the reset environments here.

.. note::

   ``on_begin_stepping`` is separate from ``reset`` because ``reset`` runs before the environment resetter,
   ``sim.set_const()``, and ``sim.forward()``, so ``sim.data`` (e.g. ``sensordata`` or ``xpos``) does not hold the reset
   state yet. ``on_begin_stepping`` runs after them and before the reset state is read, which lets stateful devices seed
   their buffers for the reset environments in a hook rather than in ``get_measurements``.

Only measurements of the reset environments are refreshed after a partial reset; the other environments keep the
measurements of their last control step. Measurements are committed into persistent contiguous output buffers, so
returned tensors are isolated from subsequent ``sim.data`` updates and keep stable memory addresses across steps and
resets.

Substep loop (simulation)
-------------------------

:class:`~reaf.simulation.torch.DeviceLayer` runs ``n_substeps = round(control_timestep / simulation_timestep)`` physics
steps per control step. Commands and measurements are processed at the physics frequency:

- :class:`~reaf.simulation.torch.SubstepCommandsProcessor` (e.g.
  :class:`~reaf.simulation.torch.StochasticSubstepCommands`): Transforms commands before they reach devices (actuation
  latency, dropout, jitter).
- :class:`~reaf.simulation.torch.SubstepMeasurementsProcessor` (e.g.
  :class:`~reaf.simulation.torch.StochasticSubstepMeasurements`): Post-processes raw device measurements before they
  reach the task layer (sensor noise, latency, bias). Like devices, processors should advance state in ``on_substep``
  and ``on_begin_stepping`` and, by convention, not in ``process_measurements``. Substep measurements are zero-copy
  views of simulator or device state, so processors must not modify them in place, and must copy them into their own
  buffers to keep them (e.g. as a history).
- Coupled command/measurement processors (e.g. :class:`~reaf.simulation.torch.EncoderBias`): Implement both interfaces
  and are registered under ``flat_scene.DeviceLayer.command_measurement_processors`` so they sit at the physical device
  boundary (last on commands, first on measurements).
- Privileged pre-processor measurements: Pass ``privileged_measurements=["joint_pos", ...]`` to
  :class:`~reaf.simulation.torch.ActuatorDevice`, :class:`~reaf.simulation.torch.ArticulatedDevice`,
  :class:`~reaf.simulation.torch.FreeDevice`, or :class:`~reaf.simulation.torch.ImuDevice` (or override
  :meth:`~reaf.simulation.torch.Device.privileged_measurements_keys` on a custom device) to preserve clean pre-processor
  readings under ``privileged/<device>/<field>``.

Modeling hardware imperfections & privileged critic state
---------------------------------------------------------

The canonical pattern for sim-to-real asymmetric actor-critic is to model robot hardware imperfections in the
``DeviceLayer`` rather than in the ``TaskLayer``:

1. **Keep hardware realism on canonical keys**: Put sensor noise, readout delay, encoder zero-offset bias
   (:class:`~reaf.simulation.torch.EncoderBias`), and actuator latency
   (:class:`~reaf.simulation.torch.StochasticSubstepCommands`) in ``DeviceLayer`` processors so the actor consumes the
   same canonical keys (e.g. ``robot/joint_pos``) in simulation and on hardware, keeping ``TaskLayer`` identical
   across sim and real.
2. **Expose clean state for critics and rewards**: Pass ``privileged_measurements=["joint_pos", ...]`` on the device so
   ``DeviceLayer`` snapshots raw pre-processor readings under ``privileged/<device>/<field>`` before substep processors
   run. Point critic observations and reward terms at ``privileged/...`` while keeping actor observations on the
   canonical keys.
3. **Deployment stripping**: :func:`~reaf.simulation.torch.flat_scene.make_deployment_config` removes
   ``privileged_measurements`` from devices and drops any ``DeviceLayer`` processors marked with ``.mark_privileged()``
   (only mark processors that exist solely to feed privileged critic/reward signals — leave hardware-mimicking processors
   such as latency and encoder bias unmarked).

Built-in devices
----------------

:mod:`reaf.simulation.torch` provides built-in devices organized by functionality:

- **Actuation**:

  - :class:`~reaf.simulation.torch.ActuatorDevice`: Controls existing MJCF joint, tendon, or site actuators and exposes
    their state and force measurements.
  - :class:`~reaf.simulation.torch.ArticulatedDevice`: Manages articulated robot mechanisms, exposing joint positions,
    velocities, effort limits, and home pose resets.

- **Bodies**:

  - :class:`~reaf.simulation.torch.BodyStateDevice`: Exposes batched simulation-only world- and body-frame kinematics
    (position, orientation, linear/angular velocity, projected gravity) and body masses for one or more bodies.
  - :class:`~reaf.simulation.torch.FreeDevice`: Manages 6-DoF free-floating bodies (positions, orientations, and
    linear/angular velocities).
  - :class:`~reaf.simulation.torch.MocapDevice`: Controls kinematic motion targets and mocap bodies for Cartesian
    end-effector tracking.

- **Sites & sensors**:

  - :class:`~reaf.simulation.torch.ImuDevice`: Attaches local-frame IMU sensors (``ang_vel``, ``lin_acc``,
    ``projected_gravity``, and optional ``lin_vel``) to a MuJoCo site.
  - :class:`~reaf.simulation.torch.SiteDevice`: Measures global Cartesian positions, orientations, and coordinate
    transform matrices of MuJoCo sites.
  - :class:`~reaf.simulation.torch.InsideSiteDevice`: Performs spatial containment queries to test whether points or
    bodies reside inside volumetric site bounds.
  - :class:`~reaf.simulation.torch.ContactSensorDevice`: Captures contact forces, normal pressures, and collision
    impulses between bodies or geom pairs. Both ``objname`` and ``refname`` accept regex patterns or name sequences;
    when ``refname`` matches multiple targets, readings are reduced across refs to preserve ``(nworld, N, dim)``
    (``sum`` for ``found``, masked ``amin`` for ``dist`` when paired with ``found`` under ``reduce="mindist"``, and
    world-frame ``sum`` for ``force`` under ``reduce="netforce"``; use separate sensors for ``force`` and ``dist``).
  - :class:`~reaf.simulation.torch.TactileDevice`: Attaches a ``mjSENS_TACTILE`` sensor with optional post-processing.
  - :class:`~reaf.simulation.torch.MeasurementDevice`: Evaluates custom callable or :class:`~reaf.simulation.torch.Term`
    functions over ``(model, data)`` for simulation-only state measurements.
  - :class:`~reaf.simulation.torch.RangefinderDevice`: Measures ray depth from sites or a camera.

- **Cameras & visual rendering**:

  - :class:`~reaf.simulation.torch.CameraDevice`: Batched GPU camera rendering RGB images and metric depth maps via
    MuJoCo Warp (``backend="warp"`` default BVH or ``backend="optix"`` NVIDIA RTX GPU hardware accelerated ray tracing).
  - :class:`~reaf.simulation.torch.MujocoCameraDevice`: Headless CPU camera rendering RGB, depth, and segmentation masks
    via ``mujoco.Renderer``.
  - :class:`~reaf.simulation.torch.BatchedMujocoCameraDevice`: Multi-camera CPU device rendering RGB, depth, and
    segmentation masks across multiple cameras via ``mujoco.Renderer``.

  Both ``mujoco.Renderer`` devices also offer ``render_now(...)`` for single-world ``Impl.CPP`` simulations, which
  renders the current state (optionally a subset of cameras and render modes) without touching cached measurements.
  Pass ``on_demand_only=True`` (with ``render_rate_hz=None``) for cameras that are only read through ``render_now``;
  such devices publish no measurements and skip the render after each reset.

- **Heterogeneous**:

  - :class:`~reaf.simulation.torch.MultiAssetDevice`: Assigns and resamples different ``MultiAsset`` geoms and meshes
    for a target body across parallel worlds (see `Multi-asset worlds
    <https://reaf-sim.readthedocs.io/en/latest/playground/rl_training.html#multi-asset-worlds>`_ for a
    ``YamPickMeshVision`` RL example).

Adding a device
---------------

Custom devices subclass :class:`~reaf.simulation.torch.Device` and implement its abstract methods.

For full signature details of all methods, see :class:`reaf.simulation.torch.DeviceLayer` and
:class:`reaf.simulation.torch.Device` in the :doc:`API reference <../api>`.
