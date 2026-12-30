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

"""Tests flat_scene build."""

import copy
import dataclasses
import inspect
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import mujoco
from reaf.simulation.torch._src.builders import config as builders_config
from reaf.simulation.torch._src.builders.flat_scene import build
from reaf.simulation.torch._src.builders.flat_scene import config
from reaf.simulation.torch._src.common import actuator_device
from reaf.simulation.torch._src.common import articulated_device
from reaf.simulation.torch._src.common import clock_device
from reaf.simulation.torch._src.common import curriculum
from reaf.simulation.torch._src.common import free_device
from reaf.simulation.torch._src.common import noise
from reaf.simulation.torch._src.common import processors
from reaf.simulation.torch._src.core import environment
from reaf.simulation.torch._src.core import feature_producer as fp_module
from reaf.simulation.torch._src.core import mujoco_types
import torch


class BuildTest(absltest.TestCase):

  def test_build_env_with_site_attachment(self):
    # 1. Create base scene with a site
    base_spec = mujoco.MjSpec()
    base_spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 1]
    )
    base_spec.worldbody.add_site(name="attachment_site", pos=[0, 0, 0.1])

    # 2. Create a device with its own spec
    device_spec = mujoco.MjSpec()
    device_spec.worldbody.add_geom(
        name="box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1]
    )

    # 3. Define environment config
    env_config = config.Environment(
        base_scene=base_spec,
        sim=builders_config.Sim(xpu_device="cpu", impl="cpp"),
        device_layer=config.DeviceLayer(
            devices={
                "my_device": (
                    config.Component(
                        clock_device.ClockDevice,
                        name="my_device",
                        time_output_name="time",
                    ).attach(
                        lambda: device_spec,
                        prefix="my_device/",
                        site="attachment_site",
                    )
                )
            },
        ),
    )

    # 4. Build environment
    env = build.build_env(env_config)

    # 5. Verify
    self.assertIsNotNone(env)
    # Check if the device's geom exists in the compiled model
    mj_model = env.device_layer.sim.mj_model
    geom_names = [mj_model.geom(i).name for i in range(mj_model.ngeom)]
    self.assertIn("my_device/box", geom_names)

  def test_build_env_with_nvmax_non_warp_raises_error(self):
    base_spec = mujoco.MjSpec()
    base_spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 1]
    )
    env_config = config.Environment(
        base_scene=base_spec,
        sim=builders_config.Sim(xpu_device="cpu", impl="cpp", nvmax=10),
    )
    with self.assertRaises(ValueError):
      build.build_env(env_config)

  def test_build_env_applies_set_const_level_override(self):
    base_spec = mujoco.MjSpec()
    body = base_spec.worldbody.add_body(name="box_body", pos=[0, 0, 1])
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1])
    env_config = config.Environment(
        base_scene=base_spec,
        sim=builders_config.Sim(
            xpu_device="cpu",
            impl="cpp",
            set_const_level_override={
                "body_mass": mujoco_types.SetConstLevel.NONE
            },
        ),
    )
    env = build.build_env(env_config)
    env.device_layer.sim.model.body_mass[:, 1] = 2.0
    self.assertEqual(
        env.device_layer.sim.model.pending_set_const,
        mujoco_types.SetConstLevel.NONE,
    )

  def test_build_env_applies_sim_solver_options(self):
    base_spec = mujoco.MjSpec()
    base_spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 1]
    )
    env_config = config.Environment(
        base_scene=base_spec,
        sim=builders_config.Sim(
            xpu_device="cpu",
            impl="cpp",
            iterations=15,
            ls_iterations=22,
            impratio=2.5,
            solver=mujoco.mjtSolver.mjSOL_CG,
            jacobian=mujoco.mjtJacobian.mjJAC_SPARSE,
            cone=mujoco.mjtCone.mjCONE_PYRAMIDAL,
        ),
    )
    env = build.build_env(env_config)
    mj_model = env.device_layer.sim.mj_model
    self.assertEqual(mj_model.opt.iterations, 15)
    self.assertEqual(mj_model.opt.ls_iterations, 22)
    self.assertAlmostEqual(mj_model.opt.impratio, 2.5)
    self.assertEqual(mj_model.opt.solver, mujoco.mjtSolver.mjSOL_CG)
    self.assertEqual(mj_model.opt.jacobian, mujoco.mjtJacobian.mjJAC_SPARSE)
    self.assertEqual(mj_model.opt.cone, mujoco.mjtCone.mjCONE_PYRAMIDAL)

  def test_build_env_preserves_base_spec_solver_options_when_sim_unspecified(
      self,
  ):
    base_spec = mujoco.MjSpec()
    base_spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 1]
    )
    base_spec.option.iterations = 77
    base_spec.option.impratio = 3.3
    base_spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    env_config = config.Environment(
        base_scene=base_spec,
        sim=builders_config.Sim(xpu_device="cpu", impl="cpp"),
    )
    env = build.build_env(env_config)
    mj_model = env.device_layer.sim.mj_model
    self.assertEqual(mj_model.opt.iterations, 77)
    self.assertAlmostEqual(mj_model.opt.impratio, 3.3)
    self.assertEqual(mj_model.opt.cone, mujoco.mjtCone.mjCONE_ELLIPTIC)

  def test_build_device_and_task_layer(self):
    base_spec = mujoco.MjSpec()
    base_spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 1]
    )
    env_config = config.Environment(
        base_scene=base_spec,
        sim=builders_config.Sim(xpu_device="cpu", impl="cpp"),
    )

    device_layer = build.build_device_layer(env_config)
    self.assertIsNotNone(device_layer)

    task_layer = build.build_task_layer(env_config)
    self.assertIsNotNone(task_layer)

  def test_build_env_runs_startup_once(self):
    # `Environment.__init__` already calls `set_env` and `on_startup`; a second
    # call from the builder would compound relative startup randomization.
    class CountingResetter(environment.EnvironmentReset):
      startups = 0

      def on_startup(self):
        type(self).startups += 1

    base_spec = mujoco.MjSpec()
    base_spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 1]
    )
    env_config = config.Environment(
        base_scene=base_spec,
        sim=builders_config.Sim(xpu_device="cpu", impl="cpp"),
        resetters={"counter": config.Component(CountingResetter)},
    )
    build.build_env(env_config)
    self.assertEqual(CountingResetter.startups, 1)

  def test_sim_params_override_component_runtime_params(self):
    class FakeDevice(clock_device.ClockDevice):

      def __init__(self, name: str = "", nworld: int = 0, xpu_device: str = ""):
        super().__init__(name=name)
        self.nworld = nworld
        self.xpu_device = xpu_device

    class FakeCommandProcessor:

      def __init__(
          self,
          name: str = "",
          nworld: int = 0,
          xpu_device: str = "",
          simulation_timestep: float = 0.0,
      ):
        self.name = name
        self.nworld = nworld
        self.xpu_device = xpu_device
        self.simulation_timestep = simulation_timestep

    base_spec = mujoco.MjSpec()
    env_config = config.Environment(
        base_scene=base_spec,
        sim=builders_config.Sim(
            nworld=2, xpu_device="cpu", impl="cpp", simulation_timestep=0.005
        ),
        device_layer=config.DeviceLayer(
            devices={"dev": config.Component(FakeDevice, nworld=4)},
        ),
        task_layer=config.TaskLayer(
            command_processors={
                "cp": config.Component(
                    FakeCommandProcessor, nworld=4, simulation_timestep=0.01
                ),
            },
        ),
    )
    env_config.sim.nworld = 1

    device_layer = build.build_device_layer(env_config)
    self.assertEqual(
        device_layer.get_device("dev").nworld, 1  # pyrefly: ignore[missing-attribute]
    )

    task_layer = build.build_task_layer(env_config)
    cp = task_layer.get_component_by_name("cp")
    self.assertEqual(cp.nworld, 1)
    self.assertEqual(cp.xpu_device, "cpu")

  def test_build_task_layer_termination_checkers_and_no_timeout(self):
    class FakeTerminationChecker:

      def __init__(
          self, threshold: float, nworld: int = 1, xpu_device: str = "cpu"
      ):
        self.threshold = threshold
        self.nworld = nworld
        self.xpu_device = xpu_device

      def check_termination(self, features):
        return (features["x"] > self.threshold).to(torch.int32)

      def reset(self, env_mask=None):
        pass

    env_config = config.Environment(
        base_scene=mujoco.MjSpec(),
        episode_length_secs=None,
        task_layer=config.TaskLayer(
            termination_checkers={
                "custom": config.Component(
                    FakeTerminationChecker, threshold=0.5
                )
            },
        ),
    )
    env_config.sim.xpu_device = "cpu"
    task_layer = build.build_task_layer(env_config)
    self.assertEqual(
        task_layer.check_for_termination({"x": torch.zeros(1)}).item(), 0
    )
    self.assertEqual(
        task_layer.check_for_termination({"x": torch.ones(1)}).item(), 1
    )

  def test_build_env_metrics(self):
    seen_dtypes = []

    def scaled_step(features, mult: torch.Tensor) -> torch.Tensor:
      seen_dtypes.append(features["time"].dtype)
      return features["time"] * mult

    env_cfg = config.Environment(
        base_scene=mujoco.MjSpec(),
        sim=builders_config.Sim(
            nworld=1,
            xpu_device="cpu",
            impl="cpp",
            simulation_timestep=0.01,
            control_timestep=0.02,
        ),
        task_layer=config.TaskLayer(
            metrics={
                "scaled": config.Metric(
                    scaled_step, mult=torch.tensor([50.0]), reduce="mean"
                ),
                "last_time": config.Metric("time", reduce="last"),
                "global_step": config.Metric("global_step", reduce="last"),
            },
        ),
        observation_adapter={
            "policy": config.ObsGroup(
                terms={"time": config.Obs("time").configure(output_shape=(1,))}
            ),
        },
        episode_length_secs=0.04,
    )
    env = build.build_env(env_cfg)
    env.reset()
    self.assertEmpty(seen_dtypes)
    ts = env.step({})
    self.assertTrue(bool(ts.mid().item()))
    ts = env.step({})
    self.assertTrue(bool(ts.last().item()))
    ep = env.task_layer.get_episode_metrics(ts.last())
    torch.testing.assert_close(ep["scaled"], torch.tensor(1.5))
    torch.testing.assert_close(ep["last_time"], torch.tensor(0.04))
    torch.testing.assert_close(ep["global_step"], torch.tensor(2.0))

    # Impl.CPP wraps update_metrics so float64 features are cast to float32.
    env.task_layer.update_metrics({
        "time": torch.tensor([0.1], dtype=torch.float64),
        "global_step": torch.tensor([2], dtype=torch.int64),
    })
    self.assertEqual(seen_dtypes[-1], torch.float32)

  def test_build_env_enable_grad(self):
    sim_cfg = builders_config.Sim(
        nworld=1,
        xpu_device="cpu",
        impl="cpp",
        simulation_timestep=0.01,
        control_timestep=0.02,
    )
    env_default = build.build_env(
        config.Environment(base_scene=mujoco.MjSpec(), sim=sim_cfg)
    )
    self.assertFalse(env_default._enable_grad)
    env_grad = build.build_env(
        config.Environment(
            base_scene=mujoco.MjSpec(), sim=sim_cfg, enable_grad=True
        )
    )
    self.assertTrue(env_grad._enable_grad)

  def test_build_moves_tensors_without_mutating_configs(self):
    received_kwargs = {}

    def make_stub(name: str = "stub", **kwargs):
      received_kwargs[name] = kwargs
      stub = mock.create_autospec(fp_module.FeatureProducer, instance=True)
      stub.name = name
      return stub

    cpu_tensor = torch.tensor([1.0, 2.0])
    term = config.Term(
        lambda features, gain: features["x"] * gain, gain=cpu_tensor
    )
    component = config.Component(
        make_stub, scale=cpu_tensor, count=1, terms={"term": term}
    )
    reset_factory = mock.Mock(
        return_value=mock.create_autospec(
            environment.EnvironmentReset, instance=True
        )
    )
    reset_component = config.Component(
        reset_factory, scale=cpu_tensor, term=term
    )
    sim_cfg = builders_config.Sim(xpu_device="meta", impl="warp", nworld=2)
    fake_device_layer = mock.Mock(
        xpu_device="meta",
        nworld=2,
        sim=None,
        commands_spec=mock.Mock(return_value={}),
        measurements_spec=mock.Mock(return_value={}),
    )
    env_cfg = config.Environment(
        mujoco.MjSpec(),
        sim=sim_cfg,
        task_layer=config.TaskLayer(feature_producers={"fp": component}),
        resetters={"resetter": reset_component},
        episode_length_secs=None,
    )
    with mock.patch.object(
        build, "build_device_layer", return_value=fake_device_layer
    ):
      build.build_env(env_cfg)

    fp_kwargs = received_kwargs["fp"]
    reset_kwargs = reset_factory.call_args.kwargs
    self.assertEqual(fp_kwargs["scale"].device.type, "meta")
    self.assertEqual(fp_kwargs["count"], 1)
    self.assertEqual(
        fp_kwargs["terms"]["term"].params["gain"].device.type, "meta"
    )
    self.assertIsNot(fp_kwargs["terms"]["term"], term)
    self.assertIsNot(fp_kwargs["terms"]["term"].curricula, term.curricula)
    self.assertEqual(reset_kwargs["scale"].device.type, "meta")
    self.assertEqual(reset_kwargs["term"].params["gain"].device.type, "meta")
    self.assertIsNot(reset_kwargs["term"], term)
    # Caller configs remain untouched on CPU.
    self.assertIs(component.runtime_params["scale"], cpu_tensor)
    self.assertIs(reset_component.runtime_params["scale"], cpu_tensor)
    self.assertIs(term.params["gain"], cpu_tensor)

  def test_build_wraps_cpp_hooks_for_float32(self):
    seen_input_dtypes = []
    seen_mask_dtypes = []

    def record(required_features, env_mask=None):
      seen_input_dtypes.append(required_features["x"].dtype)
      if env_mask is not None:
        seen_mask_dtypes.append(env_mask.dtype)
      return {"x": required_features["x"].double()}

    def make_stub(name: str = "stub", **_):
      stub = mock.create_autospec(fp_module.FeatureProducer, instance=True)
      stub.name = name
      stub.on_begin_stepping = record
      stub.on_step = record
      stub.produce_features = record
      stub.check_termination = record
      return stub

    sim_cfg = builders_config.Sim(xpu_device="meta", impl="cpp", nworld=2)
    stub_comp = config.Component(make_stub)
    raw_obs = config.Obs(lambda features: record(features)["x"]).configure(
        output_shape=(1,)
    )
    fake_device_layer = mock.Mock(
        xpu_device="meta",
        nworld=2,
        sim=None,
        commands_spec=mock.Mock(return_value={}),
        measurements_spec=mock.Mock(return_value={}),
    )
    env_cfg = config.Environment(
        mujoco.MjSpec(),
        sim=sim_cfg,
        task_layer=config.TaskLayer(
            feature_producers={"fp": stub_comp},
            termination_checkers={"tc": stub_comp},
        ),
        observation_adapter={"group": config.ObsGroup(raw=raw_obs)},
        episode_length_secs=None,
    )
    with mock.patch.object(
        build, "build_device_layer", return_value=fake_device_layer
    ):
      env = build.build_env(env_cfg)

    f64 = {"x": torch.empty((2, 1), dtype=torch.float64, device="meta")}
    mask = torch.empty((2,), dtype=torch.bool, device="meta")
    fp = env.task_layer.get_component_by_name("fp")
    fp.on_begin_stepping(f64, mask)
    self.assertEqual(fp.on_step(f64)["x"].dtype, torch.float64)
    self.assertEqual(
        fp.produce_features(required_features=f64)["x"].dtype, torch.float32
    )
    self.assertEqual(inspect.signature(fp.on_step), inspect.signature(record))
    env.task_layer.get_component_by_name("tc").check_termination(f64)

    obs_adapter = env._observation_space_adapter
    obs_adapter.on_begin_stepping(f64, mask)
    obs_adapter.on_step(f64)
    self.assertEqual(
        obs_adapter.observations_from_features(f64)["group"].dtype,
        torch.float32,
    )
    self.assertEqual(seen_input_dtypes, [torch.float32] * 5)
    self.assertEqual(seen_mask_dtypes, [torch.bool])


class MakeDeploymentConfigTest(absltest.TestCase):

  def _training_config(self) -> config.Environment:
    base_spec = mujoco.MjSpec()
    base_spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 1]
    )
    obs = config.Obs(lambda features: None)
    return config.Environment(
        base_scene=base_spec,
        device_layer=config.DeviceLayer(
            devices={
                "robot": config.Component(
                    actuator_device.ActuatorDevice,
                    targets=["a0"],
                    measurements=["joint_pos"],
                    privileged_measurements=["joint_pos"],
                ),
                # Unpicklable MjSpec ensures make_deployment_config does not
                # deepcopy device_layer payloads.
                "with_spec": config.Component(
                    lambda spec: spec, spec=mujoco.MjSpec()
                ),
            },
            command_processors={
                "cmd_proc": config.Component(object),
                "priv_cmd_proc": config.Component(object).mark_privileged(),
            },
            substep_measurement_processors={
                "meas_proc": config.Component(object),
                "priv_meas_proc": config.Component(object).mark_privileged(),
            },
            command_measurement_processors={
                "io_proc": config.Component(object),
                "priv_io_proc": config.Component(object).mark_privileged(),
            },
        ),
        task_layer=config.TaskLayer(
            rewards={"reach": config.Reward(lambda f: None)},
            reward_provider=config.Component(object),
            metrics={"lift": config.Metric(lambda f: None, reduce="max")},
            terminations={"timeout": config.Term(lambda: None)},
            termination_checkers={"checker": config.Component(object)},
            feature_producers={
                "policy_producer": config.Component(object),
                "privileged_producer": (
                    config.Component(object).mark_privileged()
                ),
            },
        ),
        observation_adapter={
            "policy": config.ObsGroup(terms={"joints": obs}, enable_noise=True),
            "privileged": config.ObsGroup(terms={"cube_pos": obs}),
        },
        resetters={"randomize": config.Component(object)},
        sim=builders_config.Sim(xpu_device="cpu", impl="cpp", nworld=4096),
    )

  def test_drops_what_only_the_learner_needs(self):
    deploy_config = build.make_deployment_config(
        self._training_config(), observation_groups=["policy"]
    )

    self.assertEmpty(deploy_config.task_layer.rewards)
    self.assertIsNone(deploy_config.task_layer.reward_provider)
    self.assertEmpty(deploy_config.task_layer.metrics)
    self.assertEmpty(deploy_config.task_layer.terminations)
    self.assertEmpty(deploy_config.task_layer.termination_checkers)
    self.assertEqual(
        list(deploy_config.task_layer.feature_producers), ["policy_producer"]
    )
    self.assertEqual(deploy_config.sim.nworld, 1)

    # The resetters stage the scene in simulation and are ignored on hardware,
    # so deployment takes them as they are.
    self.assertEqual(list(deploy_config.resetters), ["randomize"])

    # Only the groups the policy consumes survive, without their noise.
    self.assertEqual(list(deploy_config.observation_adapter), ["policy"])
    self.assertFalse(deploy_config.observation_adapter["policy"].enable_noise)
    self.assertNotIn(
        "privileged_measurements",
        deploy_config.device_layer.devices["robot"].runtime_params,
    )
    self.assertEqual(
        list(deploy_config.device_layer.command_processors), ["cmd_proc"]
    )
    self.assertEqual(
        list(deploy_config.device_layer.substep_measurement_processors),
        ["meas_proc"],
    )
    self.assertEqual(
        list(deploy_config.device_layer.command_measurement_processors),
        ["io_proc"],
    )

  def test_leaves_the_training_config_alone(self):
    env_config = self._training_config()
    env_config.nan_termination = True
    deploy_config = build.make_deployment_config(
        env_config, observation_groups=["policy"]
    )

    self.assertTrue(deploy_config.nan_termination)
    self.assertNotEmpty(env_config.task_layer.rewards)
    self.assertNotEmpty(env_config.task_layer.metrics)
    self.assertEqual(
        list(env_config.task_layer.feature_producers),
        ["policy_producer", "privileged_producer"],
    )
    self.assertEqual(env_config.sim.nworld, 4096)
    self.assertTrue(env_config.observation_adapter["policy"].enable_noise)
    self.assertEqual(
        env_config.device_layer.devices["robot"].runtime_params[
            "privileged_measurements"
        ],
        ["joint_pos"],
    )
    self.assertEqual(
        list(env_config.device_layer.command_processors),
        ["cmd_proc", "priv_cmd_proc"],
    )
    self.assertEqual(
        list(env_config.device_layer.substep_measurement_processors),
        ["meas_proc", "priv_meas_proc"],
    )
    self.assertEqual(
        list(env_config.device_layer.command_measurement_processors),
        ["io_proc", "priv_io_proc"],
    )

  def test_drops_privileged_command_processors(self):
    env_config = self._training_config()
    env_config.task_layer.feature_producers = {}
    env_config.task_layer.command_processors = {
        "exploration_noise": (
            config.Component(
                processors.CommandNoise,
                key="actions",
                noise=noise.uniform(0.5, 1.0, op="add"),
                noise_free_fraction=0.25,
            ).mark_privileged()
        ),
        "transform": config.Component(
            processors.TransformActions,
            output_key="robot/ctrl",
            scale=(2.0, 2.0),
            offset=(1.0, 1.0),
        ),
    }

    deploy_config = build.make_deployment_config(
        env_config, observation_groups=["policy"]
    )

    self.assertEqual(
        list(deploy_config.task_layer.command_processors), ["transform"]
    )
    self.assertEqual(
        list(env_config.task_layer.command_processors),
        ["exploration_noise", "transform"],
    )
    task_layer = build.build_task_layer(deploy_config)
    out = task_layer.compute_final_commands({"actions": torch.zeros((1, 2))})
    torch.testing.assert_close(out["robot/ctrl"], torch.ones((1, 2)))


class ConfigTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="term",
          obj=config.Term(lambda f, k: f["x"] * k, k=1.0),
          changes={"output_shape": (2,)},
          primary_change={"func": lambda f: f["x"]},
      ),
      dict(
          testcase_name="obs",
          obj=config.Obs(lambda f, k: f["x"] * k, k=1.0).configure(
              scale=2.0, output_shape=(1,)
          ),
          changes={"scale": 3.0},
          primary_change={"func": lambda f: f["x"]},
      ),
      dict(
          testcase_name="reward",
          obj=config.Reward(lambda f, k: f["x"] * k, weight=1.0, k=2.0),
          changes={"weight": 0.5},
          primary_change={"func": lambda f: f["x"]},
      ),
      dict(
          testcase_name="metric",
          obj=config.Metric(lambda f, k: f["x"] * k, reduce="mean", k=2.0),
          changes={"reduce": "max"},
          primary_change={"func": lambda f: f["x"]},
      ),
      dict(
          testcase_name="component",
          obj=config.Component(
              clock_device.ClockDevice, time_output_name="t"
          ).mark_privileged(),
          changes={"privileged": False},
          primary_change={"component_type": clock_device.ClockDevice},
      ),
  )
  def test_dataclasses_replace_rejects_custom_init_configs(
      self,
      obj,
      changes: dict[str, object],
      primary_change: dict[str, object],
  ):
    # Python 3.12 raises ValueError for init=False fields; 3.13+ raises
    # TypeError.
    with self.assertRaisesRegex((TypeError, ValueError), "init=False"):
      dataclasses.replace(obj, **changes)
    with self.assertRaisesRegex((TypeError, ValueError), "init=False"):
      dataclasses.replace(obj, **primary_change)
    with self.assertRaises(TypeError):
      dataclasses.replace(obj)
    with self.assertRaises(TypeError):
      dataclasses.replace(obj, k=2.0)
    with self.assertRaises(TypeError):
      dataclasses.replace(obj, func_or_key=lambda f: f["x"])
    self.assertEqual(copy.copy(obj), obj)
    self.assertEqual(copy.deepcopy(obj), obj)
    self.assertTrue(dataclasses.is_dataclass(obj))
    self.assertNotEmpty(dataclasses.fields(obj))

  def test_obs_group_rejects_non_obs_kwargs_and_supports_replace(self):
    obs = config.Obs("time").configure(output_shape=(1,))
    group = config.ObsGroup(terms={"t": obs}, enable_noise=True)
    replaced = dataclasses.replace(group, enable_noise=False)
    self.assertFalse(replaced.enable_noise)
    self.assertEqual(replaced.terms, {"t": obs})
    with self.assertRaisesRegex(TypeError, "must be an Obs"):
      config.ObsGroup(enable_nois=False)  # pyrefly: ignore[bad-argument-type]
    with self.assertRaisesRegex(TypeError, "must be an Obs"):
      config.ObsGroup(terms={"t": "time"})  # pyrefly: ignore[bad-assignment]
    with self.assertRaisesRegex(TypeError, "must be an Obs"):
      dataclasses.replace(
          group, enable_nois=False  # pyrefly: ignore[unexpected-keyword]
      )
    with self.assertRaisesRegex(TypeError, "must be an Obs"):
      dataclasses.replace(
          group, terms={"t": "time"}  # pyrefly: ignore[bad-assignment]
      )

  def test_obs_rejects_positional_args_and_string_key_kwargs(self):
    with self.assertRaises(TypeError):
      config.Obs(lambda features: None, 123)
    with self.assertRaises(TypeError):
      config.Obs("joint_pos", extra_kwarg=1)  # pyrefly: ignore[bad-argument-type]
    with self.assertRaises(TypeError):
      config.Metric("joint_pos", extra_kwarg=1)
    with self.assertRaises(TypeError):
      config.Obs(key="time")  # pyrefly: ignore[no-matching-overload]
    with self.assertRaises(TypeError):
      config.Obs(func_or_key="time")  # pyrefly: ignore[no-matching-overload]
    with self.assertRaises(TypeError):
      config.Metric(func_or_key="time")  # pyrefly: ignore[bad-argument-count]
    with self.assertRaises(TypeError):
      dataclasses.replace(
          config.Obs("time"),
          func_or_key="other",  # pyrefly: ignore[unexpected-keyword]
      )

  def test_misspelled_term_kwargs_raise_type_error(self):
    def scale_time(features, scale: float = 1.0) -> torch.Tensor:
      return features["time"] * scale

    default_obs = {"time": config.Obs("time").configure(output_shape=(1,))}
    bad_reward = config.Reward(
        scale_time, wieght=3.0  # pyrefly: ignore[unexpected-keyword]
    )
    bad_metric = config.Metric(
        scale_time, reduc="last"  # pyrefly: ignore[unexpected-keyword]
    )
    bad_obs = config.Obs(
        scale_time, scal=2.0  # pyrefly: ignore[unexpected-keyword]
    ).configure(output_shape=(1,))

    cases = (
        (config.TaskLayer(rewards={"r": bad_reward}), default_obs),
        (config.TaskLayer(metrics={"m": bad_metric}), default_obs),
        (config.TaskLayer(), {"o": bad_obs}),
    )
    for task_layer, obs_terms in cases:
      env = build.build_env(
          config.Environment(
              base_scene=mujoco.MjSpec(),
              sim=builders_config.Sim(xpu_device="cpu", impl="cpp"),
              task_layer=task_layer,
              observation_adapter={"policy": config.ObsGroup(terms=obs_terms)},
          )
      )
      with self.assertRaisesRegex(
          TypeError, "got an unexpected keyword argument"
      ):
        env.step({})

  def test_component_configure_spec_rejects_positional_args(self):
    comp = config.Component(clock_device.ClockDevice)
    with self.assertRaises(TypeError):
      comp.configure_spec(123)  # pyrefly: ignore[bad-argument-count]

  def test_component_attach_requires_non_empty_prefix(self):
    comp = config.Component(clock_device.ClockDevice)
    with self.assertRaises(ValueError):
      comp.attach(mujoco.MjSpec, prefix="")

  def test_rejects_curricula_on_unsupported_components_and_metrics(self):
    sched = curriculum.Stages([(10, 0.5)])
    term = config.Term(lambda f, k: f["time"] * k, k=1.0).curriculum(k=sched)

    class _UnsupportedComponent:

      def __init__(self, terms):
        self.terms = terms

    with self.assertRaisesRegex(ValueError, "does not support curriculum"):
      build.build_env(
          config.Environment(
              base_scene=mujoco.MjSpec(),
              sim=builders_config.Sim(xpu_device="cpu", impl="cpp"),
              resetters={
                  "custom": config.Component(
                      _UnsupportedComponent, terms=[term]
                  ),
              },
          )
      )

    metric = config.Metric(lambda f, k: f["time"] * k, k=1.0).curriculum(
        k=sched
    )
    with self.assertRaisesRegex(ValueError, "does not support curriculum"):
      build.build_task_layer(
          config.Environment(
              base_scene=mujoco.MjSpec(),
              sim=builders_config.Sim(xpu_device="cpu", impl="cpp"),
              task_layer=config.TaskLayer(metrics={"m": metric}),
          )
      )

    obs = (
        config.Obs(lambda f, k: f["time"] * k, k=1.0)
        .configure(output_shape=(1,))
        .curriculum(k=sched)
    )
    with self.assertRaisesRegex(ValueError, "does not support curriculum"):
      build.build_env(
          config.Environment(
              base_scene=mujoco.MjSpec(),
              sim=builders_config.Sim(xpu_device="cpu", impl="cpp"),
              observation_adapter={"policy": config.ObsGroup(terms={"o": obs})},
          )
      )

  def _single_joint_spec(self) -> mujoco.MjSpec:
    return mujoco.MjSpec.from_string("""
    <mujoco>
      <worldbody>
        <body name="link">
          <joint name="j0" type="hinge" axis="0 0 1"/>
          <geom type="capsule" size="0.05 0.2"/>
        </body>
      </worldbody>
      <actuator>
        <position name="a0" joint="j0" kp="10"/>
      </actuator>
    </mujoco>
    """)

  def test_privileged_measurements(self):
    offset = 0.05
    device_layer = build.build_device_layer(
        config.Environment(
            base_scene=self._single_joint_spec(),
            device_layer=config.DeviceLayer(
                devices={
                    "robot": config.Component(
                        actuator_device.ActuatorDevice,
                        targets=["a0"],
                        measurements=["joint_pos", "joint_vel"],
                        privileged_measurements=["joint_pos"],
                    ),
                },
                substep_measurement_processors={
                    "bias": config.Component(
                        processors.StochasticSubstepMeasurements,
                        keys="robot/joint_pos",
                        bias=noise.uniform(offset, offset),
                    ),
                },
            ),
            sim=builders_config.Sim(
                xpu_device="cpu",
                impl="cpp",
                nworld=1,
                control_timestep=0.02,
                simulation_timestep=0.002,
            ),
        )
    )
    self.assertIn(
        "privileged/robot/joint_pos", device_layer.measurements_spec()
    )
    self.assertNotIn(
        "privileged/robot/joint_vel", device_layer.measurements_spec()
    )

    meas = device_layer.begin_stepping()
    torch.testing.assert_close(
        meas["robot/joint_pos"].float(),
        meas["privileged/robot/joint_pos"].float() + offset,
        atol=1e-5,
        rtol=1e-5,
    )

    meas = device_layer.step({"robot/ctrl": torch.full((1, 1), 0.3)})
    torch.testing.assert_close(
        meas["robot/joint_pos"].float(),
        meas["privileged/robot/joint_pos"].float() + offset,
        atol=1e-5,
        rtol=1e-5,
    )

  def test_command_measurement_processors(self):
    bias_val = 0.05
    init_calls = []

    class _CountingEncoderBias(processors.EncoderBias):

      def initialize(self, simulator):
        init_calls.append(simulator)
        super().initialize(simulator)

    device_layer = build.build_device_layer(
        config.Environment(
            base_scene=self._single_joint_spec(),
            device_layer=config.DeviceLayer(
                devices={
                    "robot": config.Component(
                        actuator_device.ActuatorDevice,
                        targets=["a0"],
                        measurements=["joint_pos"],
                    ),
                },
                command_processors={
                    "cmd_scale": config.Component(
                        processors.StochasticSubstepCommands,
                        keys="robot/ctrl",
                        bias=noise.uniform(2.0, 2.0, op="scale"),
                    ),
                },
                substep_measurement_processors={
                    "meas_scale": config.Component(
                        processors.StochasticSubstepMeasurements,
                        keys="robot/joint_pos",
                        bias=noise.uniform(2.0, 2.0, op="scale"),
                    ),
                },
                command_measurement_processors={
                    "encoder_bias": config.Component(
                        _CountingEncoderBias,
                        measurement_key="robot/joint_pos",
                        command_key="robot/ctrl",
                        bias=noise.uniform(bias_val, bias_val),
                    ),
                },
            ),
            sim=builders_config.Sim(
                xpu_device="cpu",
                impl="cpp",
                nworld=1,
                control_timestep=0.02,
                simulation_timestep=0.002,
            ),
        )
    )
    self.assertLen(init_calls, 1)
    self.assertIn("privileged/encoder_bias", device_layer.measurements_spec())

    meas = device_layer.begin_stepping()
    torch.testing.assert_close(
        meas["robot/joint_pos"].float(),
        2.0 * (device_layer.sim.data.qpos.float() + bias_val),
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        meas["privileged/encoder_bias"], torch.full((1, 1), bias_val)
    )

    cmd = torch.full((1, 1), 0.3)
    meas = device_layer.step({"robot/ctrl": cmd})
    torch.testing.assert_close(
        device_layer.sim.data.ctrl.float(),
        2.0 * cmd - bias_val,
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        meas["robot/joint_pos"].float(),
        2.0 * (device_layer.sim.data.qpos.float() + bias_val),
        atol=1e-5,
        rtol=1e-5,
    )

  def test_privileged_measurements_articulated_and_validation(self):
    spec = self._single_joint_spec()
    free_body = spec.worldbody.add_body(name="obj", pos=[0, 0, 1])
    free_body.add_freejoint(name="obj_free")
    free_body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.05], mass=0.1
    )
    device_layer = build.build_device_layer(
        config.Environment(
            base_scene=spec,
            device_layer=config.DeviceLayer(
                devices={
                    "robot": config.Component(
                        articulated_device.ArticulatedDevice,
                        joint_names=["j0"],
                        measurements=["joint_pos"],
                        privileged_measurements=["joint_pos"],
                    ),
                    "obj": config.Component(
                        free_device.FreeDevice,
                        body_name="obj",
                        joint_name="obj_free",
                        measurements=["xpos"],
                        privileged_measurements=["xpos"],
                    ),
                },
            ),
            sim=builders_config.Sim(xpu_device="cpu", impl="cpp", nworld=1),
        )
    )
    self.assertIn(
        "privileged/robot/joint_pos", device_layer.measurements_spec()
    )
    self.assertIn("privileged/obj/xpos", device_layer.measurements_spec())

    with self.assertRaises(ValueError):
      build.build_device_layer(
          config.Environment(
              base_scene=self._single_joint_spec(),
              device_layer=config.DeviceLayer(
                  devices={
                      "robot": config.Component(
                          articulated_device.ArticulatedDevice,
                          joint_names=["j0"],
                          measurements=["joint_pos"],
                          privileged_measurements=["missing"],
                      ),
                  },
              ),
              sim=builders_config.Sim(xpu_device="cpu", impl="cpp", nworld=1),
          )
      )

    with self.assertRaises(TypeError):
      articulated_device.ArticulatedDevice(
          name="robot",
          joint_names=["j0"],
          measurements=["joint_pos"],
          privileged_measurements="joint_pos",
      )

  def test_command_measurement_processors_rejects_single_interface_processor(
      self,
  ):
    with self.assertRaisesRegex(TypeError, "SubstepCommandsProcessor"):
      build.build_device_layer(
          config.Environment(
              base_scene=self._single_joint_spec(),
              device_layer=config.DeviceLayer(
                  devices={
                      "robot": config.Component(
                          actuator_device.ActuatorDevice,
                          targets=["a0"],
                          measurements=["joint_pos"],
                      ),
                  },
                  command_measurement_processors={
                      "bad": config.Component(
                          processors.StochasticSubstepCommands,
                          keys="robot/ctrl",
                      ),
                  },
              ),
              sim=builders_config.Sim(xpu_device="cpu", impl="cpp", nworld=1),
          )
      )


if __name__ == "__main__":
  absltest.main()
