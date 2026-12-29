Robots
======

Each robot in ``mujoco_playground/robots/<robot>/`` includes a simulation model (``sim/``) and, for supported hardware,
drivers and setup utilities (``real/``) that share the same joint ordering and control interface.

Supported Robots
----------------

.. list-table::
    :header-rows: 1
    :widths: 20 15 20 45

    * - Robot
      - Modes
      - Hardware Extra
      - Description
    * - **SO-101** (``robots/so101``)
      - ``sim``, ``real``
      - ``--extra so101``
      - 5-DoF + gripper follower and leader arms with wrist camera.
    * - **I2RT YAM Pro** (``robots/yam``)
      - ``sim``, ``real``
      - ``--extra yam``
      - 6-DoF + gripper arm with wrist camera.
    * - **Franka FR3 Duo** (``robots/fr3_duo``)
      - ``sim``
      - —
      - Dual 7-DoF arms on bimanual mount with stereo head and wrist cameras (composable with ``robots/robotiq_2f85``).
    * - **Robotiq 2F-85** (``robots/robotiq_2f85``)
      - ``sim``
      - —
      - Modular 2-finger parallel-jaw adaptive gripper.
    * - **Trossen WXAI** (``robots/trossen_wxai``)
      - ``sim``
      - —
      - 6-DoF + gripper tabletop manipulation arm.
    * - **Unitree G1** (``robots/unitree_g1``)
      - ``sim``
      - —
      - 29-DoF humanoid robot for whole-body motion tracking.
    * - **Dyna Taku** (``robots/dyna_taku``)
      - ``sim``
      - —
      - 31-actuator bimanual mobile manipulator with 4-wheel swerve base, 4-DoF folding torso, 3-DoF head, dual 7-DoF arms, DynaClaw grippers, and 4 cameras.

SO-101 Setup
------------

1. Follower Arm & Wrist Camera (Recommended)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the ``so101-bringup`` agent skill from the
`Google DeepMind Robotics Plugin <https://github.com/google-deepmind/robotics-antigravity-plugin>`_
(fully compatible with MuJoCo Playground):

.. code-block:: bash

    npx skills add google-deepmind/robotics-antigravity-plugin

Install via ``npx`` or the Google Antigravity Marketplace, then ask your coding agent to bring up your SO-101 follower
arm. The skill handles port discovery, servo health checks, joint calibration, wrist camera setup, and a wave smoke
test, writing Playground's machine-local configs (``so101_ports.json``, ``so101_cameras.json``,
``so101_calibration.json``) directly for sim-to-real, teleop, and sysid. (If bringing up outside a cloned checkout, set
``MUJOCO_PLAYGROUND_LOCAL_DIR=~/.config/mujoco_playground`` or pass ``--playground-dir <repo>/.local``.)

2. Leader Arm (For Teleoperation)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To add a leader arm alongside the follower, sync ``--extra so101``, identify the leader USB port, and calibrate it:

.. code-block:: bash

    uv sync --extra so101
    uv run --extra so101 python -m mujoco_playground.robots.so101.real.get_ports --identify --roles=leader
    uv run --extra so101 python -m mujoco_playground.robots.so101.real.get_calibration --roles=leader

1. Hold the arm in the **middle pose** (pan centered, upper arm vertical, elbow bent 90° with forearm level, wrist
   straight, gripper vertical with camera on the left) and press ``ENTER``.
2. Sweep every joint except ``wrist_roll`` through its full range in both directions, then press ``ENTER``.

.. note::

    If motors are missing from the bus or a joint is seized, check for **swapped power supplies**—the leader and
    follower use different-voltage bricks with identical barrel plugs.

I2RT YAM Pro Setup
------------------

Linux:

.. code-block:: bash

    uv sync --extra yam
    sudo ip link set can0 up type can bitrate 1000000
    uv run --extra yam python -m mujoco_playground.robots.yam.real.get_cameras --identify

macOS (uses ``libusb`` in user space; no ``ip link`` setup needed):

.. code-block:: bash

    brew install libusb
    uv sync --extra yam
    uv run --extra yam python -m mujoco_playground.robots.yam.real.get_cameras --identify

.. note::

    The RealSense D405 exposes multiple color UVC streams on both Linux and macOS. Select the **ISP RGB stream**
    (bright, ``640x480`` ``4:3``, no corner vignetting—``...-video-index4`` on Linux) rather than the raw stereo sensor
    (dark, ``424x240`` ``16:9``, heavy corner vignetting—``...-video-index2`` on Linux).

Dyna Taku
---------

The `Dyna Robotics Taku <https://github.com/google-deepmind/mujoco_menagerie/tree/main/dyna_taku>`_ mobile manipulator is
loaded from MuJoCo Menagerie via ``mujoco_playground.robots.dyna_taku.sim``:

- **Base**: 4-wheel swerve drive (4 continuous steering position actuators, 4 wheel velocity actuators).
- **Torso & Head**: 4-DoF folding column and 3-DoF neck.
- **Arms & Grippers**: Dual 7-DoF arms with DynaClaw parallel grippers (31 actuators total in ``constant.ACTUATORS``).
- **Sensors**: Stereo head cameras, dual wrist cameras (``constant.CAMERAS``), end-effector and finger-tip sites, 3 lidar
  frames, and an IMU frame.

Attach ``scene.taku()`` to a scene with a ground plane:

.. code-block:: python

    import mujoco
    from mujoco_playground.robots.dyna_taku.sim import scene

    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
    )
    spec.attach(scene.taku(), prefix="taku/", frame=spec.worldbody.add_frame())
    model = spec.compile()
