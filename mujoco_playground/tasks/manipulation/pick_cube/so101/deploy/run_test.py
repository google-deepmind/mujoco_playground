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

"""Tests the SO-101 pick-cube deploy script."""

import copy
import importlib.util
import os
import sys
import tempfile
import types
from unittest import mock

from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
from dm_env import specs
from etils import epath
from mujoco_playground.tasks.manipulation.pick_cube.so101.deploy import env as pick_cube_env
from mujoco_playground.tasks.manipulation.pick_cube.so101.deploy import run as deploy_run
import numpy as np
import torch


class _Actor(torch.nn.Module):
  """Takes inputs like RSL-RL's export: 1D observations, then an image."""

  def __init__(self):
    super().__init__()
    self.linear = torch.nn.Linear(8, 6)

  def forward(self, obs: torch.Tensor, camera: torch.Tensor) -> torch.Tensor:
    # Channel 0 alone, so pixels read in the wrong layout change the action.
    return self.linear(obs) - camera[:, 0].mean()


def _env(
    obs: dict[str, torch.Tensor],
    action_shape: tuple[int, ...] = (1, 6),
    device: str = "cpu",
) -> mock.Mock:
  return mock.Mock(
      xpu_device=device,
      **{
          "observation_spec.return_value": {
              k: specs.Array(tuple(v.shape), np.float32) for k, v in obs.items()
          },
          "action_spec.return_value": {
              "action": specs.Array(action_shape, np.float32)
          },
      },
  )


class MainTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    flags.FLAGS.mark_as_parsed()
    log_dir = self.enterContext(tempfile.TemporaryDirectory())
    self.enterContext(flagsaver.flagsaver(mcap_log_dir=log_dir))

  def test_says_how_to_add_executorch_before_the_env(self):
    directory = epath.Path(self.enterContext(tempfile.TemporaryDirectory()))
    path = directory / "policy.pte"
    path.write_bytes(b"")
    broken = types.ModuleType("executorch.runtime")
    with (
        flagsaver.flagsaver(checkpoint=str(path)),
        mock.patch.dict(sys.modules, {"executorch.runtime": broken}),
        mock.patch.object(deploy_run, "create_env") as create_env,
    ):
      with self.assertRaisesRegex(ImportError, "--with"):
        deploy_run.main([])
    create_env.assert_not_called()

  def test_closes_the_env_when_the_policy_fails_to_load(self):
    env = mock.Mock()
    with (
        mock.patch.object(deploy_run, "create_env", return_value=env),
        mock.patch.object(
            deploy_run,
            "create_policy",
            side_effect=ValueError("bad checkpoint"),
        ),
    ):
      with self.assertRaisesRegex(ValueError, "bad checkpoint"):
        deploy_run.main([])
    env.close.assert_called_once()

  @parameterized.product(viewer=(True, False), error=(None, KeyboardInterrupt))
  def test_closes_the_logger_and_then_the_env(self, viewer, error):
    calls = mock.Mock()
    calls.launch.side_effect = error
    calls.Runloop.return_value.run.side_effect = error
    calls.logger.close.side_effect = OSError("disk full")
    with (
        flagsaver.flagsaver(viewer=viewer),
        mock.patch.object(deploy_run, "create_env", return_value=calls.env),
        mock.patch.object(deploy_run, "create_policy"),
        mock.patch.object(
            deploy_run, "create_logger", return_value=calls.logger
        ),
        mock.patch.object(deploy_run.deploy_viewer, "launch", calls.launch),
        mock.patch.object(deploy_run.runloop_lib, "Runloop", calls.Runloop),
    ):
      with self.assertRaisesRegex(BaseException, "disk full"):
        deploy_run.main([])

    run = ["launch"] if viewer else ["Runloop", "Runloop().run"]
    names = [name for name, _, _ in calls.mock_calls]
    self.assertEqual(names, [*run, "logger.close", "env.close"])
    self.assertEqual(calls.mock_calls[0].kwargs["loggers"], [calls.logger])


class LoadRunnerTest(absltest.TestCase):

  @absltest.skipUnless(importlib.util.find_spec("rsl_rl"), "Requires rsl_rl.")
  def test_main_runs_a_checkpoint(self):
    from rsl_rl import runners  # pylint: disable=g-import-not-at-top
    import tensordict  # pylint: disable=g-import-not-at-top

    env = pick_cube_env.create_sim_env(episode_length_secs=1.0)
    with mock.patch.object(runners.OnPolicyRunner, "load"):
      saved = deploy_run.load_runner(env, "unused.pt")
    directory = self.enterContext(tempfile.TemporaryDirectory())
    saved.save(os.path.join(directory, "model_1.pt"))
    timestep = env.reset()

    flags.FLAGS.mark_as_parsed()
    with (
        flagsaver.flagsaver(
            checkpoint=directory, action_scale=0.5, mcap_log_dir=""
        ),
        mock.patch.object(deploy_run, "create_env", return_value=env),
        mock.patch.object(deploy_run.deploy_viewer, "launch") as launch,
    ):
      deploy_run.main([])
    (_, policy), _ = launch.call_args
    (action, _), _ = policy.step(timestep)
    want = saved.get_inference_policy(device=env.xpu_device)(
        tensordict.TensorDict(dict(timestep.observation), batch_size=[1])
    )
    torch.testing.assert_close(action["actions"], 0.5 * want)


@absltest.skipUnless(
    importlib.util.find_spec("executorch"),
    "Requires executorch, see `make test-executorch`.",
)
class ExecuTorchActorTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.actor = _Actor()
    self.obs = {"policy": torch.randn(1, 8), "camera": torch.rand(1, 3, 8, 8)}

  def _export(
      self, weights_in_ptd: bool = False, xnnpack: bool = False
  ) -> epath.Path:
    from executorch import exir  # pyrefly: ignore[missing-import]  # pylint: disable=g-import-not-at-top
    from executorch.backends.xnnpack.partition import xnnpack_partitioner  # pyrefly: ignore[missing-import]  # pylint: disable=g-import-not-at-top

    program = exir.to_edge_transform_and_lower(
        torch.export.export(self.actor, tuple(self.obs.values())),
        partitioner=[xnnpack_partitioner.XnnpackPartitioner()]
        if xnnpack
        else None,
    ).to_executorch(
        exir.ExecutorchBackendConfig(external_constants=weights_in_ptd)
    )
    directory = epath.Path(self.enterContext(tempfile.TemporaryDirectory()))
    path = directory / "policy.pte"
    path.write_bytes(program.buffer)
    if weights_in_ptd:
      program.write_tensor_data_to_file(str(directory))
      # RSL-RL's CUDA export names the weights file after the program.
      (directory / "_default_external_constant.ptd").rename(
          directory / "policy.ptd"
      )
    return path

  @parameterized.named_parameters(
      ("weights_in_pte", False, False),
      ("weights_in_ptd", True, False),
      ("xnnpack", False, True),
  )
  def test_main_runs_the_program_it_loaded_before_the_env(
      self, weights_in_ptd, xnnpack
  ):
    path = self._export(weights_in_ptd=weights_in_ptd, xnnpack=xnnpack)
    self.assertEqual(b"XnnpackBackend" in path.read_bytes(), xnnpack)

    def create_env(**kwargs):
      del kwargs
      # Overwriting the files, as a new export does, must not change the policy.
      for file in path.parent.iterdir():
        file.write_bytes(b"")
      return _env(self.obs)

    flags.FLAGS.mark_as_parsed()
    with (
        flagsaver.flagsaver(checkpoint=str(path), mcap_log_dir=""),
        # A .pte has to run without RSL-RL and tensordict.
        mock.patch.dict(sys.modules, {"rsl_rl": None, "tensordict": None}),
        mock.patch.object(deploy_run, "create_env", side_effect=create_env),
        mock.patch.object(deploy_run.deploy_viewer, "launch") as launch,
    ):
      deploy_run.main([])
    (_, policy), _ = launch.call_args
    (action, _), _ = policy.step(mock.Mock(observation=self.obs))

    torch.testing.assert_close(action["action"], self.actor(*self.obs.values()))

  def test_takes_an_image_with_gaps(self):
    path = self._export()
    network = deploy_run.load_executorch_actor(
        _env(self.obs), path, deploy_run.load_executorch_program(path)
    )
    # A cropped image is a view with gaps, which ExecuTorch only takes copied.
    camera = torch.cat([self.obs["camera"]] * 2, dim=-1)[..., :8]

    action = network(dict(self.obs, camera=camera))

    torch.testing.assert_close(action, self.actor(*self.obs.values()))

  @parameterized.named_parameters(
      ("image_size", (1, 3, 4, 4), (1, 6), "does not take"),
      ("image_rank", (3, 8, 8), (1, 6), "does not take"),
      ("action_shape", (1, 3, 8, 8), (1, 2), r"shape \(1, 6\)"),
  )
  def test_rejects_a_program_for_another_env(
      self, image_shape, action_shape, error
  ):
    path = self._export()
    program = deploy_run.load_executorch_program(path)
    env = _env(dict(self.obs, camera=torch.zeros(image_shape)), action_shape)

    with self.assertRaisesRegex(ValueError, error):
      deploy_run.load_executorch_actor(env, path, program)

  def test_names_the_weights_file_only_when_it_is_missing(self):
    path = self._export(weights_in_ptd=True)
    program = path.read_bytes()
    path.write_bytes(b"")
    with self.assertRaises(ValueError) as broken:
      deploy_run.load_executorch_program(path)
    self.assertNotIn("policy.ptd", str(broken.exception))

    path.write_bytes(program)
    path.with_suffix(".ptd").unlink()
    with self.assertRaisesRegex(ValueError, "policy.ptd"):
      deploy_run.load_executorch_program(path)

  @parameterized.parameters(("TensorRTBackend", True), ("CudaBackend", False))
  def test_names_the_tensorrt_package_only_for_its_backend(
      self, backend, named
  ):
    path = self._export(weights_in_ptd=True)
    error = RuntimeError(f"Backend {backend} is not registered.")
    with mock.patch(
        "executorch.runtime.Runtime.load_program", side_effect=error
    ):
      with self.assertRaises(ValueError) as raised:
        deploy_run.load_executorch_program(path)
    self.assertEqual("torch_tensorrt" in str(raised.exception), named)

  def test_imports_the_tensorrt_runtime_before_loading(self):
    name = "torch_tensorrt_executorch_runtime"
    directory = epath.Path(self.enterContext(tempfile.TemporaryDirectory()))
    (directory / f"{name}.py").write_text("raise ImportError('no TensorRT')")
    with (
        mock.patch.object(sys, "path", [str(directory), *sys.path]),
        mock.patch.dict(sys.modules),
    ):
      sys.modules.pop(name, None)
      with self.assertRaisesRegex(ImportError, "no TensorRT"):
        deploy_run.load_executorch_program(directory / "missing.pte")

  @absltest.skipUnless(
      torch.cuda.is_available(),
      "Requires a CUDA GPU, and `make test-executorch` without its `--index`.",
  )
  def test_returns_the_action_on_the_env_device(self):
    path = self._export()
    network = deploy_run.load_executorch_actor(
        _env(self.obs, device="cuda"),
        path,
        deploy_run.load_executorch_program(path),
    )

    action = network({k: v.cuda() for k, v in self.obs.items()})

    self.assertEqual(action.device.type, "cuda")
    torch.testing.assert_close(action.cpu(), self.actor(*self.obs.values()))

  @absltest.skipUnless(
      importlib.util.find_spec("torch_tensorrt")
      and importlib.util.find_spec("torch_tensorrt_executorch_runtime")
      and torch.cuda.is_available(),
      'Requires a CUDA GPU and `uv run --with "torch_tensorrt[executorch]"`.',
  )
  def test_runs_a_tensorrt_program(self):
    import torch_tensorrt  # pyrefly: ignore[missing-import]  # pylint: disable=g-import-not-at-top

    inputs = [x.cuda() for x in self.obs.values()]
    directory = epath.Path(self.enterContext(tempfile.TemporaryDirectory()))
    compiled = torch_tensorrt.dynamo.compile(
        torch.export.export(copy.deepcopy(self.actor).cuda(), tuple(inputs)),
        inputs=inputs,
        min_block_size=1,
        disable_tf32=True,
        # The default cache is one shared file under the system temp folder.
        timing_cache_path=str(directory / "timing_cache.bin"),
    )
    path = directory / "policy.pte"
    torch_tensorrt.save(compiled, str(path), output_format="executorch")
    self.assertIn(b"TensorRTBackend", path.read_bytes())

    network = deploy_run.load_executorch_actor(
        _env(self.obs), path, deploy_run.load_executorch_program(path)
    )

    torch.testing.assert_close(
        network(self.obs), self.actor(*self.obs.values())
    )


if __name__ == "__main__":
  absltest.main()
