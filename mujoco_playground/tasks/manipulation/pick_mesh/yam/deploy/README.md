# YAM Pick-Mesh Sim2Real Training & Deployment

Train a visual policy to pick up arbitrary tabletop objects in sim and deploy
zero-shot onto the real YAM arm.

## Setup

Sync both extras before training or deploying:

```bash
uv sync --extra yam --extra rl
```

For real hardware deployment, ensure the YAM follower arm (CAN interface up) and
wrist camera are configured first—see
[the YAM hardware setup](../../../../../robots/yam/real).

---

## 1. Train the Policy

Train the vision-based pick-mesh policy in simulation using RSL-RL:

```bash
uv run --extra rl playground train rsl_rl \
    --env=YamPickMeshVision \
    --logdir=/tmp/rslrl_logs/yam_pick_mesh_vision
```

Checkpoints (`model_*.pt`) are written to `--logdir`. You can preview the
trained policy in the batched training environment with:

```bash
uv run --extra rl playground play rsl_rl \
    --env=YamPickMeshVision \
    --resume_path=/tmp/rslrl_logs/yam_pick_mesh_vision
```

---

## 2. Deploy in Simulation (`--mode=sim`)

Test the deployment pipeline, observation adapter, and interactive viewer in
single-world simulation before running on hardware. Pass either a specific
`model_*.pt` file or a run directory (which automatically loads the latest
checkpoint) to `--checkpoint`:

```bash
uv run --extra yam --extra rl playground deploy yam_pick_mesh \
    --mode=sim \
    --impl=cpp \
    --checkpoint=/tmp/rslrl_logs/yam_pick_mesh_vision
```

`--impl=cpp` runs on CPU against the base cube scene (no CUDA required). Pass
`--impl=warp` on a GPU machine to run against the full multi-mesh asset pool.

---

## 3. Deploy on Real Hardware (`--mode=real`)

Deploy the trained checkpoint onto the physical YAM follower arm and wrist
camera:

```bash
uv run --extra yam --extra rl playground deploy yam_pick_mesh \
    --mode=real \
    --checkpoint=/tmp/rslrl_logs/yam_pick_mesh_vision
```

### Hardware Behavior & Useful Flags

* **Homing & Shutdown**: At the start of every episode, the real arm smoothly
  cosine-interpolates to the training hover pose (`--homing_duration_secs=2.0`).
  When the session ends (`Ctrl-C` or `--num_episodes`), the arm safely parks at
  its rest pose (`SIGINT` guarded) before torque is released.
* **`--channel`**: SocketCAN interface for the USB-CAN adapter (defaults to
  `can0`).
* **`--target_pos`**: Where to lift the object in the arm's base frame, e.g.
  `--target_pos=0.25,0.0,0.15`. Can also be dragged live in the interactive
  viewer.
* **`--control_freq_hz`**: Override the control frequency (defaults to the
  environment's 25 Hz rate).
* **`--action_scale`**: Scale policy action outputs (e.g. `0.5` for slower
  bring-up motions).

---

## 4. Inspect Episode Logs

By default, every deployment episode (sim or real) is recorded as an MCAP file
under `.local/yam_sim2real_deploy_logs/YYYY/MM/DD/` (override with
`--mcap_log_dir=<path>`, or pass `--mcap_log_dir=""` to disable logging).

Replay the latest logged episode in [Rerun](https://rerun.io):

```bash
# View most recent episode across .local/
uv run --extra real playground view_log

# View a specific MCAP file
uv run --extra real playground view_log \
    --file=.local/yam_sim2real_deploy_logs/YYYY/MM/DD/episode_*.mcap
```
