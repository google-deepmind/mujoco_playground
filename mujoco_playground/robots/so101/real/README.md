# SO101 real-hardware setup

This doc covers bringing up a physical SO-101 **follower arm** (and wrist
camera) for sim-to-real, sysid, and teleoperation, plus an optional **leader
arm** for teleop data collection.

## 1. Follower arm & wrist camera (recommended)

Use the **`so101-bringup`** agent skill from the
[Google DeepMind Robotics Plugin](https://github.com/google-deepmind/robotics-antigravity-plugin)
(fully compatible with MuJoCo Playground):

1. Install the plugin from the Google Antigravity Marketplace or via `npx`:

   ```bash
   npx skills add google-deepmind/robotics-antigravity-plugin
   ```

2. Ask your coding agent to bring up your SO-101 follower arm. The
   `so101-bringup` skill runs port discovery, read-only servo health checks,
   joint calibration, wrist camera identification, and a safe wave smoke test.
   It writes MuJoCo Playground's machine-local configs (`so101_ports.json`,
   `so101_cameras.json`, `so101_calibration.json`) directly so the follower arm
   works immediately with Playground sim-to-real, teleop, and sysid.

   *(If you bring up the arm outside a cloned `mujoco_playground` checkout,
   configs are written to `~/.config/mujoco_playground`; pass
   `--playground-dir <repo>/.local` or set
   `MUJOCO_PLAYGROUND_LOCAL_DIR=~/.config/mujoco_playground` when running from
   a local checkout.)*

For manual CLI setup (without an agent), see [`MANUAL_SETUP.md`](MANUAL_SETUP.md).

## 2. Leader arm (for teleoperation)

`so101-bringup` covers the follower arm and wrist camera. To add a physical
**leader arm** for teleop, sync the `so101` extra (installs `rustypot` lazily),
identify the leader's USB port by serial number, and calibrate it:

```bash
uv run --extra so101 python -m mujoco_playground.robots.so101.real.get_ports --identify --roles=leader
uv run --extra so101 python -m mujoco_playground.robots.so101.real.get_calibration --roles=leader
```

During leader calibration (torque is disabled; **support the arm so it does not
fall**):

1. Hold the leader arm in the **middle pose** shown below: pan centered, upper
   arm vertical, **elbow bent 90°** with the forearm level, wrist straight,
   **grippers vertical**, and the **camera side on the left**, then press ENTER.

   ![The SO101 middle pose](assets/middle_pose.png)

2. Move every joint except `wrist_roll` through its full range in both
   directions, then press ENTER (`wrist_roll` rotates continuously and is
   assigned the full encoder range automatically).

Configs are saved under `<repo>/.local/` (tagged with each arm's USB serial
number; reboots and replugs do not invalidate calibration). Home poses
(`LEADER_HOME`/`FOLLOWER_HOME`) are shared constants in
[`constant.py`](constant.py).

## 3. Next: collect episodes

Once hardware bring-up is complete, teleoperate the robot with
[`tasks/teleop/so101/`](../../../tasks/teleop/so101).

## Joint ordering

Real and simulated SO101 share one canonical joint order in
[`constant.py`](constant.py):

```
shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
```

## Troubleshooting

**Motors are missing from the bus, or a joint is seized.** The usual cause is
**swapped power supplies**: the leader and follower use different-voltage
bricks with identical barrel plugs. Swap the power bricks between the leader
and follower to check. For baud-rate bus scanning and other manual CLI
troubleshooting, see [`MANUAL_SETUP.md`](MANUAL_SETUP.md#troubleshooting).
