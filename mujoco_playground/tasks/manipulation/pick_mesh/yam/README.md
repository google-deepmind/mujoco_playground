# Multi-Asset Worlds

`YamPickMeshVision` trains an I2RT YAM arm to grasp and lift 110 scanned YCB and
GSO objects from `aloha_sim` using a `64x64` wrist camera. Each parallel GPU
world samples a distinct mesh, texture, and inertia via `MultiAssetDevice` and
resamples objects on reset without recompiling the scene.

<p align="center">
  <img width="640" src="https://www.gstatic.com/reaf-sim/demos/yam_pick_mesh_vision/0/yam_pick_mesh_vision.webp" alt="Multi-asset worlds in MuJoCo Studio">
</p>

## Training

Train a PPO vision policy across 4,096 parallel GPU worlds with RSL-RL:

```bash
uv run --extra rl playground train rsl_rl \
  --env=YamPickMeshVision \
  --logdir=/tmp/rslrl_logs/yam_pick_mesh_vision
```

Training converges in around 15-20 minutes on an NVIDIA RTX PRO 6000 Blackwell
with OptiX rendering.

Monitor training curves in TensorBoard:

```bash
uv run --extra rl tensorboard --logdir=/tmp/rslrl_logs/yam_pick_mesh_vision
```

## Playback in MuJoCo Studio

Visualize a trained checkpoint across multi-asset worlds in the MuJoCo Studio
batch viewer:

```bash
uv run --extra rl playground play rsl_rl \
  --env=YamPickMeshVision \
  --resume_path=/tmp/rslrl_logs/yam_pick_mesh_vision \
  --nworld=20
```

## Sim-to-Real Deployment

Deploy a trained checkpoint in single-world simulation or on the real YAM arm
using `playground deploy yam_pick_mesh` (see [deploy/README.md](deploy/README.md)
for full hardware setup and flags):

```bash
uv run --extra yam --extra rl playground deploy yam_pick_mesh \
  --mode=sim \
  --impl=cpp \
  --checkpoint=/tmp/rslrl_logs/yam_pick_mesh_vision
```
