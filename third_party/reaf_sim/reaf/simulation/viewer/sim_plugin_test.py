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
"""Tests for the REAF Studio SimPlugin."""

from absl.testing import absltest
import dm_env
import mujoco
from mujoco.studio import launch_thread
from mujoco.studio import messages
from mujoco.studio import sim
from mujoco.studio import viewer_handle
import numpy as np
from reaf.simulation.viewer import messages as reaf_messages
from reaf.simulation.viewer import sim_plugin

_XML = """
<mujoco>
  <worldbody>
    <body>
      <freejoint/>
      <geom size=".1"/>
    </body>
    <body name="goal" mocap="true">
      <geom size=".05" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""


class _FakeBackend:
  """A backend whose episodes terminate after `episode_length` steps."""

  def __init__(self, episode_length: int = 3) -> None:
    self.episode_length = episode_length
    self.n_steps = 0
    self.n_resets = 0
    self.n_syncs = 0
    self.perturbations: list[np.ndarray] = []
    self.mocaps: list[tuple[np.ndarray, np.ndarray]] = []
    self.instructions: list[str] = []

  def reset(self) -> dm_env.TimeStep:
    self.n_resets += 1
    self.n_steps = 0
    return dm_env.restart(observation=None)

  def step(self) -> dm_env.TimeStep:
    self.n_steps += 1
    if self.n_steps >= self.episode_length:
      return dm_env.termination(reward=1.0, observation=None)
    return dm_env.transition(reward=1.0, observation=None)

  def sync_to_viewer(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
    del model, data
    self.n_syncs += 1

  def apply_perturbation(self, xfrc_applied_cpu: np.ndarray) -> None:
    self.perturbations.append(xfrc_applied_cpu)

  def apply_mocap(self, mocap_pos: np.ndarray, mocap_quat: np.ndarray) -> None:
    # Copy: the plugin passes views into the handle's MjData.
    self.mocaps.append((mocap_pos.copy(), mocap_quat.copy()))

  def set_instruction(self, instruction: str) -> None:
    self.instructions.append(instruction)


def _pause_snapshot(
    pause_state: sim.PauseState,
) -> messages.StepControlSnapshot:
  return messages.StepControlSnapshot(
      pause_state=pause_state, speed=1.0, noise_scale=0.0, noise_rate=0.0
  )


class SimPluginTest(absltest.TestCase):
  backend_factory = _FakeBackend

  def setUp(self):
    super().setUp()
    self.backend = self.backend_factory()
    self.model = mujoco.MjModel.from_xml_string(_XML)
    self.data = mujoco.MjData(self.model)
    self._start()

  def _start(self, **kwargs) -> None:
    """Creates a ViewerHandle with a SimPlugin built from `kwargs`."""
    self.viewer_endpoint, sim_endpoint = launch_thread.make_thread_endpoints()
    self.handle = viewer_handle.ViewerHandle(
        sim_endpoint,
        sim_plugins=[sim_plugin.SimPlugin(self.backend, **kwargs)],
    )

  def _sync(self) -> list[dm_env.TimeStep]:
    """Runs one sim loop iteration; returns the published timesteps."""
    model, data = self.handle.sync(self.model, self.data)
    assert model is not None and data is not None
    self.model, self.data = model, data
    self.sim_events = self.viewer_endpoint.get_sim_events()
    return [
        event.timestep
        for event in self.sim_events
        if isinstance(event, reaf_messages.TimestepEvent)
    ]

  def test_first_step_resets_then_steps_while_running(self):
    (first,) = self._sync()
    self.assertTrue(first.first())
    (second,) = self._sync()
    self.assertEqual(second.step_type, dm_env.StepType.MID)
    self.assertEqual(self.backend.n_resets, 1)
    self.assertEqual(self.backend.n_steps, 1)
    self.assertEqual(self.backend.n_syncs, 2)

  def test_paused_does_not_step_until_single_step(self):
    self._sync()  # Initial reset.
    self.viewer_endpoint.send_to_sim(
        _pause_snapshot(sim.PauseState.NORMAL_PAUSED)
    )
    self.assertEmpty(self._sync())
    self.assertEqual(self.backend.n_steps, 0)

    self.viewer_endpoint.send_to_sim(messages.SingleStepEvent())
    self.assertLen(self._sync(), 1)
    self.assertEmpty(self._sync())
    self.assertEqual(self.backend.n_steps, 1)
    # The mirror is synced every iteration, even while paused.
    self.assertEqual(self.backend.n_syncs, 4)

  def test_request_pause_event_pauses_and_unpauses(self):
    self._sync()  # Initial reset.
    self.viewer_endpoint.send_to_sim(
        messages.RequestPauseEvent(pause_state=sim.PauseState.NORMAL_PAUSED)
    )
    self.assertEmpty(self._sync())
    self.assertEqual(self.backend.n_steps, 0)
    self.assertEqual(
        self.sim_events,
        [messages.RequestPauseEvent(pause_state=sim.PauseState.NORMAL_PAUSED)],
    )

    self.viewer_endpoint.send_to_sim(
        messages.RequestPauseEvent(pause_state=sim.PauseState.UNPAUSED)
    )
    self.assertLen(self._sync(), 1)
    self.assertEqual(self.backend.n_steps, 1)

  def test_auto_reset_resets_after_last_timestep(self):
    step_types = []
    for _ in range(5):
      step_types.extend(ts.step_type for ts in self._sync())
    self.assertEqual(
        step_types,
        [
            dm_env.StepType.FIRST,
            dm_env.StepType.MID,
            dm_env.StepType.MID,
            dm_env.StepType.LAST,
            dm_env.StepType.FIRST,
        ],
    )

  def test_without_auto_reset_pauses_and_waits_for_reset_event(self):
    self._start(auto_reset=False)
    for _ in range(4):
      self._sync()
    pause_events = [
        e for e in self.sim_events if isinstance(e, messages.RequestPauseEvent)
    ]
    self.assertEqual(
        pause_events,
        [messages.RequestPauseEvent(pause_state=sim.PauseState.NORMAL_PAUSED)],
    )
    self.assertEmpty(self._sync())  # Episode ended: nothing advances.
    self.assertEqual(self.backend.n_resets, 1)

    self.viewer_endpoint.send_to_sim(messages.ResetEvent())
    (timestep,) = self._sync()
    self.assertTrue(timestep.first())
    self.assertEqual(self.backend.n_resets, 2)

  def test_perturbation_is_forwarded_as_nbody_by_6(self):
    self._sync()
    xfrc = np.arange(self.model.nbody * 6, dtype=np.float64)
    self.viewer_endpoint.send_to_sim(
        messages.PerturbSnapshot(
            state=xfrc, state_sig=int(mujoco.mjtState.mjSTATE_XFRC_APPLIED)
        )
    )
    self._sync()
    self.assertLen(self.backend.perturbations, 1)
    np.testing.assert_array_equal(
        self.backend.perturbations[0], xfrc.reshape(self.model.nbody, 6)
    )

  def test_mocap_state_is_forwarded(self):
    self._sync()
    # A running drag sends both mocap components; a paused drag also sends
    # qpos. Either way the backend gets the full (nmocap, 3/4) arrays.
    sig = (
        int(mujoco.mjtState.mjSTATE_QPOS)
        | int(mujoco.mjtState.mjSTATE_MOCAP_POS)
        | int(mujoco.mjtState.mjSTATE_MOCAP_QUAT)
    )
    mocap_data = mujoco.MjData(self.model)
    mocap_data.mocap_pos[0] = [0.1, 0.2, 0.3]
    mocap_data.mocap_quat[0] = [0.0, 1.0, 0.0, 0.0]
    state = np.empty(mujoco.mj_stateSize(self.model, sig))
    mujoco.mj_getState(self.model, mocap_data, state, sig)
    self.viewer_endpoint.send_to_sim(
        messages.StateEvent(state=state, state_sig=sig)
    )
    self._sync()
    self.assertLen(self.backend.mocaps, 1)
    mocap_pos, mocap_quat = self.backend.mocaps[0]
    np.testing.assert_array_equal(mocap_pos, [[0.1, 0.2, 0.3]])
    np.testing.assert_array_equal(mocap_quat, [[0.0, 1.0, 0.0, 0.0]])

  def test_mocap_position_only_state_keeps_mirror_orientation(self):
    self._sync()
    sig = int(mujoco.mjtState.mjSTATE_MOCAP_POS)
    self.viewer_endpoint.send_to_sim(
        messages.StateEvent(state=np.array([0.1, 0.2, 0.3]), state_sig=sig)
    )
    self._sync()
    mocap_pos, mocap_quat = self.backend.mocaps[0]
    np.testing.assert_array_equal(mocap_pos, [[0.1, 0.2, 0.3]])
    np.testing.assert_array_equal(mocap_quat, [[1.0, 0.0, 0.0, 0.0]])

  def test_state_without_mocap_is_not_forwarded(self):
    self._sync()
    sig = int(mujoco.mjtState.mjSTATE_QPOS)
    self.viewer_endpoint.send_to_sim(
        messages.StateEvent(state=self.data.qpos.copy(), state_sig=sig)
    )
    self._sync()
    self.assertEmpty(self.backend.mocaps)

  def test_mocap_state_for_another_model_is_dropped(self):
    self._sync()
    sig = int(mujoco.mjtState.mjSTATE_MOCAP_POS)
    self.viewer_endpoint.send_to_sim(
        messages.StateEvent(state=np.zeros(6), state_sig=sig)  # Two bodies.
    )
    self._sync()
    self.assertEmpty(self.backend.mocaps)

  def test_instruction_is_forwarded(self):
    self.viewer_endpoint.send_to_sim(
        reaf_messages.InstructionEvent(instruction='pick up the cube')
    )
    self._sync()
    self.assertEqual(self.backend.instructions, ['pick up the cube'])

  def test_model_change_is_reverted(self):
    original = self.model
    self._sync()
    self.viewer_endpoint.get_sim_events()
    other = mujoco.MjModel.from_xml_string('<mujoco/>')
    self.viewer_endpoint.send_to_sim(messages.ModelEvent(model=other))

    self._sync()

    self.assertIs(self.model, original)
    self.assertIs(self.handle.model, original)
    self.assertEqual(self.data.qpos.shape, (original.nq,))

  def test_worlds_are_streamed_only_for_a_worlds_backend(self):
    self._sync()
    snapshots = self.viewer_endpoint.get_sim_snapshots()
    self.assertEqual(
        any(
            isinstance(s, messages.StateSnapshot) and s.batch is not None
            for s in snapshots
        ),
        isinstance(self.backend, sim_plugin.WorldsBackend),
    )


class _FakeWorldsBackend(_FakeBackend):
  """A batched fake: world w holds qpos = w."""

  nworld = 8

  def __init__(self, episode_length: int = 3) -> None:
    super().__init__(episode_length)
    self._world_id = 0
    self._last_timestep: dm_env.TimeStep | None = None
    self.world_timesteps: dict[int, dm_env.TimeStep] = {}
    self.fields_calls = 0
    self.non_active_reset = False

  def reset(self) -> dm_env.TimeStep:
    self._last_timestep = super().reset()
    self.world_timesteps.clear()
    return self._last_timestep

  def step(self) -> dm_env.TimeStep:
    self._last_timestep = super().step()
    return self._last_timestep

  @property
  def world_id(self) -> int:
    return self._world_id

  @property
  def timestep(self) -> dm_env.TimeStep | None:
    return self.world_timesteps.get(self._world_id, self._last_timestep)

  def set_world_id(self, world_id: int) -> None:
    self._world_id = world_id

  def has_world_reset(self, ids: np.ndarray) -> bool:
    del ids
    return self.non_active_reset

  def sync_worlds(
      self, model: mujoco.MjModel, ids: np.ndarray
  ) -> tuple[np.ndarray, int]:
    idx = np.asarray(ids, dtype=np.int64)
    sig = messages.BATCH_STATE_SIG
    states = np.zeros((len(idx), mujoco.mj_stateSize(model, sig)))
    states[:, 0] = idx
    return states, sig

  def world_model_fields(
      self, model: mujoco.MjModel, ids: np.ndarray
  ) -> dict[str, np.ndarray]:
    self.fields_calls += 1
    return {
        'geom_rgba': np.full(
            (len(ids), model.ngeom, 4), float(self.fields_calls), np.float32
        )
    }


class SimPluginWorldsTest(SimPluginTest):
  """SimPluginTest again with a WorldsBackend, plus the worlds stream."""

  backend_factory = _FakeWorldsBackend
  backend: _FakeWorldsBackend

  def _worlds(
      self,
  ) -> tuple[
      messages.BatchStates | None, messages.BatchModelFieldsSnapshot | None
  ]:
    batch_states = None
    fields_snap = None
    for s in self.viewer_endpoint.get_sim_snapshots():
      if isinstance(s, messages.StateSnapshot):
        batch_states = s.batch
      elif isinstance(s, messages.BatchModelFieldsSnapshot):
        fields_snap = s
    return batch_states, fields_snap

  def test_worlds_are_streamed_every_sync(self):
    self._sync()
    worlds_snapshot, fields_snapshot = self._worlds()
    assert isinstance(worlds_snapshot, messages.BatchStates)
    self.assertEqual(worlds_snapshot.nsim, 8)
    self.assertEqual(worlds_snapshot.active_sim, 0)
    self.assertEqual(worlds_snapshot.seq, 0)
    self.assertEqual(worlds_snapshot.states.shape[0], 4)  # DEFAULT_NSIM of 8.
    assert isinstance(fields_snapshot, messages.BatchModelFieldsSnapshot)
    self.assertEqual(list(fields_snapshot.fields), ['geom_rgba'])
    # The fields go out at a low rate, the poses every sync.
    self._sync()
    worlds_snapshot, fields_snapshot = self._worlds()
    self.assertIsInstance(worlds_snapshot, messages.BatchStates)
    self.assertIsNone(fields_snapshot)
    self.assertEqual(self.backend.fields_calls, 1)

  def test_world_select_switches_world_and_count(self):
    self._sync()
    self._worlds()
    self.viewer_endpoint.send_to_sim(
        messages.BatchSelectSnapshot(
            active_sim=5, ids=np.array([3, 4, 5], dtype=np.int64), seq=7
        )
    )
    self._sync()
    worlds_snapshot, fields_snapshot = self._worlds()  # Fields resent.
    assert isinstance(worlds_snapshot, messages.BatchStates)
    assert isinstance(fields_snapshot, messages.BatchModelFieldsSnapshot)
    self.assertEqual(self.backend.world_id, 5)
    self.assertEqual(worlds_snapshot.active_sim, 5)
    self.assertEqual(worlds_snapshot.seq, 7)
    np.testing.assert_array_equal(worlds_snapshot.ids, [3, 4, 5])
    self.assertEqual(worlds_snapshot.states.shape[0], 3)
    np.testing.assert_array_equal(worlds_snapshot.states[:, 0], [3, 4, 5])
    self.assertEqual(fields_snapshot.fields['geom_rgba'].shape[0], 3)
    self._sync()
    worlds_snapshot, fields_snapshot = self._worlds()
    assert isinstance(worlds_snapshot, messages.BatchStates)
    self.assertIsNone(fields_snapshot)
    self.assertEqual(worlds_snapshot.seq, 7)

  def test_world_model_fields_cleared_when_returning_empty(self):
    self._sync()
    self._worlds()
    self.backend.world_model_fields = lambda model, ids: {}
    self.viewer_endpoint.send_to_sim(
        messages.BatchSelectSnapshot(
            active_sim=0, ids=np.arange(4, dtype=np.int64)
        )
    )
    self._sync()
    _, fields_snapshot = self._worlds()
    assert isinstance(fields_snapshot, messages.BatchModelFieldsSnapshot)
    self.assertEqual(fields_snapshot.fields, {})
    # Subsequent field ticks stay quiet while still empty.
    self.viewer_endpoint.send_to_sim(
        messages.BatchSelectSnapshot(
            active_sim=0, ids=np.arange(4, dtype=np.int64)
        )
    )
    self._sync()
    worlds_snapshot, fields_snapshot = self._worlds()
    self.assertIsInstance(worlds_snapshot, messages.BatchStates)
    self.assertIsNone(fields_snapshot)

  def test_world_model_fields_resent_immediately_on_resets(self):
    self._sync()  # Initial reset (step 0 -> fields_calls = 1).
    self._worlds()
    self.assertEqual(self.backend.fields_calls, 1)

    self._sync()  # MID step 1: mid-period, no fields resent.
    worlds_snapshot, fields_snapshot = self._worlds()
    self.assertIsInstance(worlds_snapshot, messages.BatchStates)
    self.assertIsNone(fields_snapshot)
    self.assertEqual(self.backend.fields_calls, 1)

    # Manual ResetEvent mid-period immediately resends model fields.
    self.viewer_endpoint.send_to_sim(messages.ResetEvent())
    self._sync()
    _, fields_snapshot = self._worlds()
    self.assertIsInstance(fields_snapshot, messages.BatchModelFieldsSnapshot)
    self.assertEqual(self.backend.fields_calls, 2)

    # Non-active world reset during step() also resends model fields at once.
    self.backend.non_active_reset = True
    self._sync()
    _, fields_snapshot = self._worlds()
    self.assertIsInstance(fields_snapshot, messages.BatchModelFieldsSnapshot)
    self.assertEqual(self.backend.fields_calls, 3)
    self.backend.non_active_reset = False

    # Episode termination followed by auto-reset resends model fields too.
    self._sync()  # MID (step 2)
    self._worlds()
    self._sync()  # LAST (step 3)
    self._worlds()
    self.assertEqual(self.backend.fields_calls, 3)
    self._sync()  # Auto-reset FIRST
    _, fields_snapshot = self._worlds()
    self.assertIsInstance(fields_snapshot, messages.BatchModelFieldsSnapshot)
    self.assertEqual(self.backend.fields_calls, 4)

  def test_switching_world_refreshes_timestep_without_emitting_event(self):
    # Run world 0 until termination (episode_length=3 -> reset + 3 steps).
    for _ in range(4):
      self._sync()
    self.assertEqual(self.backend.n_resets, 1)
    self.assertEqual(self.backend.n_steps, 3)

    # Mark world 1 as still running; pause and switch active world to 1.
    self.backend.world_timesteps[1] = dm_env.transition(
        reward=0.0, observation=None
    )
    self.viewer_endpoint.send_to_sim(
        _pause_snapshot(sim.PauseState.NORMAL_PAUSED)
    )
    self.viewer_endpoint.send_to_sim(
        messages.BatchSelectSnapshot(
            active_sim=1, ids=np.arange(4, dtype=np.int64), seq=1
        )
    )
    # Refreshing the cached timestep while paused must not emit TimestepEvent,
    # but emits WorldChangedEvent so viewer displays refresh to world 1.
    self.assertEmpty(self._sync())
    self.assertEqual(self.backend.world_id, 1)
    world_events = [
        e
        for e in self.sim_events
        if isinstance(e, reaf_messages.WorldChangedEvent)
    ]
    self.assertLen(world_events, 1)
    self.assertEqual(world_events[0].world_id, 1)
    self.assertEqual(world_events[0].timestep, self.backend.world_timesteps[1])

    # Unpausing steps world 1 rather than resetting all worlds via auto_reset.
    self.viewer_endpoint.send_to_sim(_pause_snapshot(sim.PauseState.UNPAUSED))
    self._sync()
    self.assertEqual(self.backend.n_resets, 1)
    self.assertEqual(self.backend.n_steps, 4)

    # With auto_reset=False, switching onto a terminated world stops stepping
    # and switching back to a running world resumes stepping once unpaused.
    self.backend = _FakeWorldsBackend(episode_length=10)
    self._start(auto_reset=False)
    self._sync()  # Initial reset (FIRST).
    self._sync()  # Step 1 (MID).
    self.backend.world_timesteps[2] = dm_env.termination(
        reward=0.0, observation=None
    )
    self.viewer_endpoint.send_to_sim(
        messages.BatchSelectSnapshot(
            active_sim=2, ids=np.arange(4, dtype=np.int64), seq=1
        )
    )
    self.assertEmpty(self._sync())
    self.assertEqual(self.backend.n_steps, 1)

    self.backend.world_timesteps[1] = dm_env.transition(
        reward=0.0, observation=None
    )
    self.viewer_endpoint.send_to_sim(
        messages.BatchSelectSnapshot(
            active_sim=1, ids=np.arange(4, dtype=np.int64), seq=2
        )
    )
    self.viewer_endpoint.send_to_sim(_pause_snapshot(sim.PauseState.UNPAUSED))
    self.assertLen(self._sync(), 1)
    self.assertEqual(self.backend.n_steps, 2)

  def test_shown_nsim_controls_initial_stream(self):
    with self.assertRaises(ValueError):
      sim_plugin.SimPlugin(self.backend, shown_nsim=0)
    with self.assertRaises(ValueError):
      sim_plugin.SimPlugin(self.backend, shown_nsim=-1)

    self._start(shown_nsim=6)
    self._sync()
    worlds_snapshot, fields_snapshot = self._worlds()
    assert isinstance(worlds_snapshot, messages.BatchStates)
    assert isinstance(fields_snapshot, messages.BatchModelFieldsSnapshot)
    np.testing.assert_array_equal(worlds_snapshot.ids, np.arange(6))
    self.assertEqual(worlds_snapshot.states.shape[0], 6)
    self.assertEqual(fields_snapshot.fields['geom_rgba'].shape[0], 6)

    # Viewer selection overrides the initial count on subsequent syncs.
    self.viewer_endpoint.send_to_sim(
        messages.BatchSelectSnapshot(
            active_sim=2, ids=np.array([2, 3], dtype=np.int64), seq=1
        )
    )
    self._sync()
    worlds_snapshot, _ = self._worlds()
    assert isinstance(worlds_snapshot, messages.BatchStates)
    np.testing.assert_array_equal(worlds_snapshot.ids, [2, 3])

    # Values above nworld clamp to all worlds.
    self._start(shown_nsim=16)
    self._sync()
    worlds_snapshot, _ = self._worlds()
    assert isinstance(worlds_snapshot, messages.BatchStates)
    np.testing.assert_array_equal(worlds_snapshot.ids, np.arange(8))

    # A non-zero initial active world stays inside the initial window.
    self.backend.set_world_id(7)
    self._start(shown_nsim=3)
    self._sync()
    worlds_snapshot, _ = self._worlds()
    assert isinstance(worlds_snapshot, messages.BatchStates)
    np.testing.assert_array_equal(worlds_snapshot.ids, [5, 6, 7])


if __name__ == '__main__':
  absltest.main()
