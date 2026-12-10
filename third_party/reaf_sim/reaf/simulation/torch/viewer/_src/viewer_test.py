# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import dataclasses
from unittest import mock

from absl.testing import absltest
import dm_env
from dm_env import specs
import mujoco
import numpy as np
from reaf.simulation.torch import simulator as simulator_module
from reaf.simulation.torch import types
from reaf.simulation.torch.viewer._src import sim_backend
from reaf.simulation.torch.viewer._src import viewer
import torch


@dataclasses.dataclass
class _LegacyViewerConfig:
  title: str = ''
  gfx: str = ''
  http_port: int = 0
  open_browser: bool = False
  hot_reload: str = ''


@dataclasses.dataclass
class _PrivateViewerConfig(_LegacyViewerConfig):
  private: bool = False


class ViewerConfigTest(absltest.TestCase):

  def test_public_viewer_supports_legacy_studio(self):
    with mock.patch.object(
        viewer.viewer_protocol, 'ViewerConfig', _LegacyViewerConfig
    ):
      config = viewer._make_viewer_config('web', 8081, False, 'plugins')
    self.assertEqual(
        config,
        _LegacyViewerConfig(
            title='reaf-sim Environment Viewer',
            gfx='web',
            http_port=8081,
            open_browser=True,
            hot_reload='plugins',
        ),
    )

  def test_private_viewer_requires_privacy_support(self):
    with mock.patch.object(
        viewer.viewer_protocol, 'ViewerConfig', _LegacyViewerConfig
    ):
      with self.assertRaisesRegex(ValueError, r'ViewerConfig\.private'):
        viewer._make_viewer_config('web', 0, True, '')

  def test_current_viewer_preserves_requested_privacy(self):
    with mock.patch.object(
        viewer.viewer_protocol, 'ViewerConfig', _PrivateViewerConfig
    ):
      self.assertFalse(viewer._make_viewer_config('web', 0, False, '').private)
      self.assertTrue(viewer._make_viewer_config('web', 0, True, '').private)


class ViewerTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.spec = mujoco.MjSpec()
    body = self.spec.worldbody.add_body(name='box')
    body.add_freejoint()
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.1, 0.1, 0.1])
    goal = self.spec.worldbody.add_body(name='goal', mocap=True)
    goal.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.05, 0.05, 0.05])
    self.sim = simulator_module.Simulator(
        mj_spec=self.spec, nworld=1, impl=types.Impl.CPP, xpu_device='cpu'
    )

  def _make_backend(
      self,
      sim: simulator_module.Simulator | None = None,
      xpu_device: str = 'cpu',
      world_id: int = 0,
      environment: mock.MagicMock | None = None,
  ) -> sim_backend.TorchSimBackend:
    action_spec = {'action': specs.Array(shape=(4,), dtype=np.float32)}
    policy = viewer._ZeroActionPolicy(action_spec, xpu_device=xpu_device)
    return sim_backend.TorchSimBackend(
        environment=environment or mock.MagicMock(),
        policy=policy,
        simulator=sim or self.sim,
        xpu_device=xpu_device,
        world_id=world_id,
    )

  def test_zero_action_policy(self):
    action_spec = {
        'action': specs.Array(shape=(4,), dtype=np.float32),
    }
    policy = viewer._ZeroActionPolicy(action_spec, xpu_device='cpu')
    self.assertEqual(policy.initial_state(), ())
    assert isinstance(policy._action, dict)
    self.assertIn('action', policy._action)
    self.assertEqual(policy._action['action'].shape, (4,))
    self.assertTrue(torch.all(policy._action['action'] == 0))

    (action, policy_extra), state = policy.step(dm_env.restart({}))
    self.assertIn('action', action)
    self.assertEqual(policy_extra, {})
    self.assertEqual(state, ())

  def test_sync_to_viewer(self):
    model = self.spec.compile()
    data = mujoco.MjData(model)
    backend = self._make_backend()
    self.sim.model.opt.gravity[0] = torch.tensor([0.0, 0.0, -5.0])
    backend.sync_to_viewer(model, data)
    np.testing.assert_allclose(model.opt.gravity, [0.0, 0.0, -5.0], atol=1e-6)
    self.assertEqual(len(model.geom_size), len(self.sim.mj_model.geom_size))

  def test_sync_to_viewer_tracking_and_geom_dr(self):
    xpu_device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    self.spec.worldbody.add_camera(
        name='track_cam',
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACK,
        targetbody='box',
        pos=[0.0, -1.0, 0.5],
    )
    self.spec.worldbody.add_light(
        name='track_light',
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACK,
        targetbody='box',
        pos=[0.0, 0.0, 2.0],
    )
    self.spec.worldbody.add_site(name='unused_site', pos=[0.0, 0.0, 0.0])
    sim = simulator_module.Simulator(
        mj_spec=self.spec, nworld=2, impl=types.Impl.WARP, xpu_device=xpu_device
    )
    sim.model.geom_pos[1, 0] = torch.tensor([0.2, -0.1, 0.3], device=xpu_device)
    sim.model.geom_quat[1, 0] = torch.tensor(
        [0.5, 0.5, 0.5, 0.5], device=xpu_device
    )
    sim.model.cam_pos[1, 0] = torch.tensor([0.4, -1.5, 0.8], device=xpu_device)
    sim.model.light_pos[1, 0] = torch.tensor(
        [-0.3, 0.2, 2.5], device=xpu_device
    )
    sim.set_const()
    sim.forward()

    model = self.spec.compile()
    data = mujoco.MjData(model)
    self._make_backend(sim, xpu_device, world_id=1).sync_to_viewer(model, data)

    self.assertEqual(sim.warp_model.site_pos.shape[0], 1)
    for field in (
        'geom_pos',
        'geom_quat',
        'cam_pos0',
        'cam_mat0',
        'light_pos0',
    ):
      np.testing.assert_allclose(
          getattr(model, field)[0],
          getattr(sim.model, field)[1, 0].cpu().numpy().ravel(),
          atol=1e-6,
      )
    for field in (
        'geom_xpos',
        'geom_xmat',
        'cam_xpos',
        'cam_xmat',
        'light_xpos',
    ):
      np.testing.assert_allclose(
          getattr(data, field)[0].ravel(),
          getattr(sim.data, field)[1, 0].cpu().numpy().ravel(),
          atol=1e-5,
      )

  def test_apply_mocap(self):
    backend = self._make_backend()
    backend.apply_mocap(
        np.array([[0.1, 0.2, 0.3]]), np.array([[0.0, 1.0, 0.0, 0.0]])
    )
    np.testing.assert_allclose(
        self.sim.data.mocap_pos[0].cpu().numpy(), [[0.1, 0.2, 0.3]]
    )
    np.testing.assert_allclose(
        self.sim.data.mocap_quat[0].cpu().numpy(), [[0.0, 1.0, 0.0, 0.0]]
    )
    # The pose reaches the CPU mirror on the next sync.
    model = self.spec.compile()
    data = mujoco.MjData(model)
    backend.sync_to_viewer(model, data)
    np.testing.assert_allclose(data.mocap_pos, [[0.1, 0.2, 0.3]])
    np.testing.assert_allclose(data.mocap_quat, [[0.0, 1.0, 0.0, 0.0]])

  def test_world_model_fields_skips_untiled_and_uniform_fields(self):
    sim = simulator_module.Simulator(
        mj_spec=self.spec, nworld=2, impl=types.Impl.WARP, xpu_device='cpu'
    )
    backend = self._make_backend(sim, xpu_device='cpu', world_id=0)
    model = self.spec.compile()
    data = mujoco.MjData(model)
    backend.sync_to_viewer(model, data)

    # Reading world_model_fields must not lazily tile untouched mjw.Model fields
    # or report fields that match `model` in every world.
    ids = np.array([0, 1])
    self.assertEqual(sim.warp_model.geom_pos.shape[0], 1)
    self.assertEqual(backend.world_model_fields(model, ids=ids), {})
    self.assertEqual(sim.warp_model.geom_pos.shape[0], 1)

    # Randomizing a visual field in world 1 reports only that field.
    sim.model.geom_rgba[1, 0, 0] = 0.25
    fields = backend.world_model_fields(model, ids=ids)
    self.assertEqual(list(fields), ['geom_rgba'])
    self.assertEqual(fields['geom_rgba'].shape, (2, model.ngeom, 4))

    # sync_to_viewer syncs tiled fields for world_id and refits geom_rbound.
    orig_pos = float(model.geom_pos[0, 0])
    orig_rbound = float(model.geom_rbound[0])
    sim.model.geom_pos[1, 0, 0] = 0.42
    sim.model.geom_size[1, 0, 0] = 0.35
    backend.set_world_id(1)
    backend.sync_to_viewer(model, data)
    self.assertAlmostEqual(float(model.geom_pos[0, 0]), 0.42, places=6)
    self.assertAlmostEqual(float(model.geom_rbound[0]), 0.35, places=6)
    self.assertEqual(
        int(model.geom_sameframe[0]), int(mujoco.mjtSameFrame.mjSAMEFRAME_NONE)
    )

    # Switching back to world 0 restores world 0's position and geom_rbound.
    backend.set_world_id(0)
    backend.sync_to_viewer(model, data)
    self.assertAlmostEqual(float(model.geom_pos[0, 0]), orig_pos, places=6)
    self.assertAlmostEqual(float(model.geom_rbound[0]), orig_rbound, places=6)

  def test_set_world_id_clears_previous_world_perturbation(self):
    sim = simulator_module.Simulator(
        mj_spec=self.spec, nworld=2, impl=types.Impl.WARP, xpu_device='cpu'
    )
    backend = self._make_backend(sim, xpu_device='cpu', world_id=0)
    sim.data.xfrc_applied[0, 1, 0] = 5.0
    sim.data.xfrc_applied[1, 1, 0] = 3.0

    # No-op switch keeps the active world's forces intact.
    backend.set_world_id(0)
    self.assertEqual(float(sim.data.xfrc_applied[0, 1, 0]), 5.0)

    # Switching to world 1 zeroes world 0's forces without touching world 1.
    backend.set_world_id(1)
    self.assertEqual(backend.world_id, 1)
    self.assertTrue(torch.all(sim.data.xfrc_applied[0] == 0))
    self.assertEqual(float(sim.data.xfrc_applied[1, 1, 0]), 3.0)

  def test_sync_worlds_and_restore_defaults(self):
    sim = simulator_module.Simulator(
        mj_spec=self.spec, nworld=3, impl=types.Impl.WARP, xpu_device='cpu'
    )
    backend = self._make_backend(sim, xpu_device='cpu', world_id=0)
    model = self.spec.compile()

    # Set distinct qpos and mocap poses per world and gather a subset [2, 0].
    for world_idx in range(3):
      sim.data.qpos[world_idx, 0] = float(world_idx + 1)
      sim.data.mocap_pos[world_idx, 0] = torch.tensor(
          [10.0 + world_idx, 0.0, 0.5]
      )
      sim.data.mocap_quat[world_idx, 0] = torch.tensor([1.0, 0.0, 0.0, 0.0])

    states, state_sig = backend.sync_worlds(model, ids=np.array([2, 0]))
    self.assertEqual(
        state_sig,
        int(mujoco.mjtState.mjSTATE_QPOS)
        | int(mujoco.mjtState.mjSTATE_MOCAP_POS)
        | int(mujoco.mjtState.mjSTATE_MOCAP_QUAT),
    )
    self.assertEqual(states.shape, (2, mujoco.mj_stateSize(model, state_sig)))
    self.assertEqual(states.dtype, np.float64)
    # Row 0 is world 2 (qpos[0]=3, mocap_pos[0]=12); row 1 is world 0 (1, 10).
    np.testing.assert_allclose(states[:, 0], [3.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(
        states[:, model.nq : model.nq + 3],
        [[12.0, 0.0, 0.5], [10.0, 0.0, 0.5]],
        atol=1e-6,
    )
    empty_states, _ = backend.sync_worlds(
        model, ids=np.empty(0, dtype=np.int64)
    )
    self.assertEqual(
        empty_states.shape, (0, mujoco.mj_stateSize(model, state_sig))
    )

    # Restoring defaults reverts randomized fields so world_model_fields omits
    # them again (causing the viewer to restore its saved base arrays).
    all_ids = np.array([0, 1, 2])
    sim.model.geom_rgba[1, 0, 0] = 0.25
    sim.model.geom_size[2, 0, 0] = 0.4
    self.assertEqual(
        sorted(backend.world_model_fields(model, ids=all_ids)),
        ['geom_rgba', 'geom_size'],
    )
    sim.model.restore_defaults(torch.ones(3, dtype=torch.bool))
    self.assertEqual(backend.world_model_fields(model, ids=all_ids), {})

  def test_camera_light_fields_and_has_world_reset(self):
    spec = mujoco.MjSpec()
    spec.worldbody.add_camera(name='cam', pos=[0.0, 0.0, 2.0])
    spec.worldbody.add_light(
        name='sun', pos=[0.0, 0.0, 3.0], diffuse=[0.8, 0.8, 0.8]
    )
    body = spec.worldbody.add_body(name='box')
    body.add_freejoint()
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.1, 0.1, 0.1])

    sim = simulator_module.Simulator(
        mj_spec=spec, nworld=3, impl=types.Impl.WARP, xpu_device='cpu'
    )
    env = mock.MagicMock()
    env.reset.return_value = dm_env.TimeStep(
        step_type=torch.tensor([
            int(dm_env.StepType.FIRST),
            int(dm_env.StepType.FIRST),
            int(dm_env.StepType.FIRST),
        ]),
        reward=None,
        discount=None,
        observation={},
    )
    env.step.return_value = dm_env.TimeStep(
        step_type=torch.tensor([
            int(dm_env.StepType.MID),
            int(dm_env.StepType.MID),
            int(dm_env.StepType.FIRST),
        ]),
        reward=torch.zeros(3),
        discount=torch.ones(3),
        observation={},
    )
    backend = self._make_backend(
        sim, xpu_device='cpu', world_id=0, environment=env
    )
    model = spec.compile()
    data = mujoco.MjData(model)

    all_ids = np.array([0, 1, 2])
    self.assertIsNone(backend.timestep)
    self.assertFalse(backend.has_world_reset(all_ids))
    backend.reset()
    self.assertTrue(backend.has_world_reset(all_ids))
    ts = backend.step()
    self.assertEqual(ts.step_type, dm_env.StepType.MID)
    backend.set_world_id(2)
    assert backend.timestep is not None
    self.assertEqual(backend.timestep.step_type, dm_env.StepType.FIRST)
    backend.set_world_id(0)
    self.assertFalse(backend.has_world_reset(np.array([0, 1])))
    self.assertTrue(backend.has_world_reset(np.array([0, 2])))

    sim.model.cam_pos[1, 0] = torch.tensor([1.0, 0.0, 2.0])
    sim.model.light_diffuse[2, 0] = torch.tensor([0.2, 0.5, 1.0])
    sim.model.light_castshadow[1, 0] = False  # A bool field.
    sim.set_const()
    backend.sync_to_viewer(model, data)
    fields = backend.world_model_fields(model, ids=all_ids)
    self.assertIn('cam_pos', fields)
    self.assertIn('light_diffuse', fields)
    self.assertEqual(fields['cam_pos'].shape, (3, 1, 3))
    self.assertEqual(fields['light_diffuse'].shape, (3, 1, 3))
    self.assertEqual(
        fields['light_castshadow'].dtype, model.light_castshadow.dtype
    )
    self.assertEqual(fields['light_castshadow'][:, 0].tolist(), [1, 0, 1])
    sliced = backend.world_model_fields(model, ids=np.array([0, 2]))
    self.assertEqual(sliced['light_diffuse'].shape, (2, 1, 3))

  def test_to_world_timestep_slices_observations_and_discount(self):
    sim = simulator_module.Simulator(
        mj_spec=self.spec, nworld=3, impl=types.Impl.WARP, xpu_device='cpu'
    )
    cams = torch.stack(
        [torch.full((3, 4, 4), float(w), dtype=torch.float32) for w in range(3)]
    )
    tactile = torch.stack([
        torch.full((4, 4), float(w + 10), dtype=torch.float32) for w in range(3)
    ])
    env = mock.MagicMock()
    env.reset.return_value = dm_env.TimeStep(
        step_type=torch.full((3,), int(dm_env.StepType.FIRST)),
        reward=torch.tensor([1.0, 2.0, 3.0]),
        discount=torch.tensor([0.9, 0.8, 0.7]),
        observation={
            'camera': cams,
            'tactile': tactile,
            'instruction': np.array(['w0', 'w1', 'w2']),
            'meta': 'label',
        },
    )
    backend = self._make_backend(
        sim, xpu_device='cpu', world_id=1, environment=env
    )

    ts = backend.reset()
    assert isinstance(ts.observation, dict)
    self.assertIsInstance(ts.observation['camera'], np.ndarray)
    self.assertEqual(ts.observation['camera'].shape, (1, 3, 4, 4))
    np.testing.assert_allclose(ts.observation['camera'], 1.0)
    self.assertEqual(ts.observation['tactile'].shape, (1, 4, 4))
    np.testing.assert_allclose(ts.observation['tactile'], 11.0)
    np.testing.assert_array_equal(ts.observation['instruction'], ['w1'])
    self.assertEqual(ts.observation['meta'], 'label')
    np.testing.assert_allclose(ts.discount, 0.8)

    # Switching active world slices the cached timestep to the new world.
    backend.set_world_id(2)
    ts2 = backend.timestep
    assert ts2 is not None and isinstance(ts2.observation, dict)
    np.testing.assert_allclose(ts2.observation['camera'], 2.0)
    np.testing.assert_allclose(ts2.observation['tactile'], 12.0)
    np.testing.assert_array_equal(ts2.observation['instruction'], ['w2'])
    np.testing.assert_allclose(ts2.discount, 0.7)


if __name__ == '__main__':
  absltest.main()
