Sim-to-Real
===========

.. TODO(btaba): Describe how reaf-sim supports sim2real natively.

``tasks/manipulation/pick_cube/so101/deploy`` and ``tasks/manipulation/pick_mesh/yam/deploy`` deploy the vision-based ``SO101PickCubeVision`` and ``YamPickMeshVision`` policies in simulation (``--mode=sim``) and on the physical SO-101 or i2rt YAM follower arms (``--mode=real``).

.. list-table::
    :widths: 50 50

    * - .. figure:: https://www.gstatic.com/reaf-sim/demos/so101_pick_cube_sim2real/1/so101_pick_cube_sim2real.webp
            :alt: SO-101 Pick-Cube Sim-to-Real Deployment
            :width: 100%

            Sim-to-real deployment & interactive viewer
      - .. figure:: https://www.gstatic.com/reaf-sim/demos/so101_pick_cube_sim2real2/1/so101_pick_cube_sim2real2.webp
            :alt: SO-101 Pick-Cube Sim-to-Real Deployment on a separately verified robot
            :width: 100%

            Vision policy deployment on hardware

Workflow
--------

Complete :doc:`robots` first before deploying on hardware:

.. code-block:: bash

    # 1. Train vision policy
    uv run --extra rl playground train rsl_rl \
      --env=SO101PickCubeVision \
      --logdir=/tmp/rslrl_logs/so101_pick_cube_vision
      # --overrides='{"nworld": 64}'  # For CPU

    # 2. Test in simulation
    uv run --extra so101 --extra rl playground deploy so101_pick_cube \
      --mode=sim \
      --impl=cpp \
      --checkpoint=/tmp/rslrl_logs/so101_pick_cube_vision

    # 3. Deploy on hardware
    uv run --extra so101 --extra rl playground deploy so101_pick_cube \
      --mode=real \
      --checkpoint=/tmp/rslrl_logs/so101_pick_cube_vision

    # 4. Replay logged deployment episodes in Rerun
    uv run --extra real playground view_log

For the i2rt YAM arm (see `tasks/manipulation/pick_mesh/yam/deploy/README.md <https://github.com/google-deepmind/mujoco_playground/blob/main/mujoco_playground/tasks/manipulation/pick_mesh/yam/deploy/README.md>`_):

.. code-block:: bash

    # 1. Train vision policy
    uv run --extra rl playground train rsl_rl \
      --env=YamPickMeshVision \
      --logdir=/tmp/rslrl_logs/yam_pick_mesh_vision

    # 2. Test in simulation
    uv run --extra yam --extra rl playground deploy yam_pick_mesh \
      --mode=sim \
      --impl=cpp \
      --checkpoint=/tmp/rslrl_logs/yam_pick_mesh_vision

    # 3. Deploy on hardware
    uv run --extra yam --extra rl playground deploy yam_pick_mesh \
      --mode=real \
      --checkpoint=/tmp/rslrl_logs/yam_pick_mesh_vision

Useful Flags
------------

- ``--homing_duration_secs=2.0``: Duration to cosine-interpolate the arm to the initial hover pose at episode start.
- ``--gfx=web``: Opens the Studio viewer in the browser (pass ``""`` for native window).
- ``--episode_length_secs=20.0``: Episode duration before automatic reset.
