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

"""Unit tests for RangefinderDevice."""

from collections.abc import Mapping

from absl.testing import absltest
from absl.testing import parameterized
import mujoco
from reaf.simulation.torch._src.common import rangefinder_device
from reaf.simulation.torch._src.core import device_layer as device_layer_module
from reaf.simulation.torch._src.core import simulator as simulator_module
from reaf.simulation.torch._src.core import types
import torch


def _make_spec() -> mujoco.MjSpec:
  """Mount with two sites and a camera facing a wall 2.8 m along +x."""
  spec = mujoco.MjSpec()
  mount = spec.worldbody.add_body(name="mount", pos=(0.0, 0.0, 1.0))
  mount.add_site(name="front", zaxis=(1.0, 0.0, 0.0))
  mount.add_site(name="back", zaxis=(-1.0, 0.0, 0.0))
  mount.add_camera(name="cam", zaxis=(-1.0, 0.0, 0.0), resolution=(2, 2))
  wall = spec.worldbody.add_body(name="wall", pos=(3.0, 0.0, 1.0))
  wall.add_geom(
      name="wall_geom",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(0.2, 5.0, 2.0),
  )
  return spec


def _make_layer(
    spec: mujoco.MjSpec,
    devices: tuple[rangefinder_device.RangefinderDevice, ...],
    impl: types.Impl,
) -> device_layer_module.DeviceLayer:
  for dev in devices:
    dev.configure_spec(spec)
  sim = simulator_module.Simulator(
      mj_spec=spec,
      nworld=1 if impl == types.Impl.CPP else 2,
      impl=impl,
      xpu_device=(
          "cuda:0"
          if impl == types.Impl.WARP and torch.cuda.is_available()
          else "cpu"
      ),
  )
  layer = device_layer_module.DeviceLayer(
      simulator=sim,
      devices=list(devices),
      control_timestep=float(spec.option.timestep),
  )
  layer.forward()
  layer.begin_stepping()
  return layer


class RangefinderDeviceTest(parameterized.TestCase):

  @parameterized.product(
      impl=(types.Impl.CPP, types.Impl.WARP),
      case=(
          (None, (2.8, -1.0), (2.8,) * 4),
          (1.5, (1.5, -1.0), (1.5,) * 4),
      ),
  )
  def test_measurements(
      self,
      impl: types.Impl,
      case: tuple[float | None, tuple[float, float], tuple[float, ...]],
  ) -> None:
    cutoff, expected_site, expected_cam = case
    devices = (
        rangefinder_device.RangefinderDevice(
            name="rf", site=("front", "back"), cutoff=cutoff
        ),
        rangefinder_device.RangefinderDevice(
            name="depth", camera="cam", cutoff=cutoff
        ),
    )
    layer = _make_layer(_make_spec(), devices, impl)
    sim = layer.sim
    meas = layer.get_measurements()

    # 3 native mjSENS_RANGEFINDER sensors (2 site + 1 camera).
    self.assertEqual(sim.mj_model.nsensor, 3)

    for dev, (key, vals) in zip(
        devices, (("rf/depth", expected_site), ("depth/depth", expected_cam))
    ):
      self.assertEqual(dev.substep_measurements_spec()[key].shape, (len(vals),))
      out = meas[key]
      self.assertEqual(out.shape, (sim.nworld, len(vals)))
      self.assertEqual(out.dtype, sim.data.sensordata.dtype)
      self.assertEqual(out.device.type, sim.data.sensordata.device.type)
      target = torch.tensor(vals, dtype=out.dtype, device=out.device).expand_as(
          out
      )
      torch.testing.assert_close(out, target)

    # Verify step() and reset() preserve valid measurements.
    init_depth = meas["depth/depth"].clone()
    torch.testing.assert_close(layer.step({})["depth/depth"], init_depth)
    layer.reset()
    layer.forward()
    torch.testing.assert_close(
        layer.begin_stepping()["depth/depth"], init_depth
    )

  @parameterized.named_parameters(
      ("cpp", types.Impl.CPP), ("warp", types.Impl.WARP)
  )
  def test_multifield_and_xml_sensor_reuse(self, impl: types.Impl) -> None:
    # Interleave two existing rangefinders with a framepos sensor to exercise
    # existing-sensor reuse and non-contiguous sensordata gathering.
    spec = _make_spec()
    intprm = [
        (1 << int(mujoco.mjtRayDataField.mjRAYDATA_DIST))
        | (1 << int(mujoco.mjtRayDataField.mjRAYDATA_NORMAL))
        | (1 << int(mujoco.mjtRayDataField.mjRAYDATA_DEPTH)),
        0,
        0,
    ]
    spec.add_sensor(
        name="xml_front",
        type=mujoco.mjtSensor.mjSENS_RANGEFINDER,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="front",
        cutoff=2.0,
        intprm=intprm,
    )
    spec.add_sensor(
        name="mount_pos",
        type=mujoco.mjtSensor.mjSENS_FRAMEPOS,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="front",
    )
    spec.add_sensor(
        name="xml_back",
        type=mujoco.mjtSensor.mjSENS_RANGEFINDER,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="back",
        cutoff=2.0,
        intprm=intprm,
    )
    site_dev = rangefinder_device.RangefinderDevice(
        name="rf", site=("front", "back")
    )
    cam_dev = rangefinder_device.RangefinderDevice(
        name="cam_rf",
        camera="cam",
        data=(
            mujoco.mjtRayDataField.mjRAYDATA_POINT,
            mujoco.mjtRayDataField.mjRAYDATA_DEPTH,
        ),
        cutoff=3.0,
        noise=0.05,
        nsample=4,
        interp="linear",
        delay=0.01,
        interval=(0.02, 0.0),
        user=(1.0, 2.0),
    )
    layer = _make_layer(spec, (site_dev, cam_dev), impl)
    sim = layer.sim
    mjm = sim.mj_model
    meas = layer.get_measurements()

    # Reused xml_front and xml_back (3 original + 1 new camera sensor = 4).
    self.assertEqual(mjm.nsensor, 4)
    self.assertIsInstance(site_dev._sensor_indices, torch.Tensor)
    self.assertIsInstance(cam_dev._sensor_indices, slice)

    # Reused sensors preserved cutoff=2.0 and all three data fields.
    self.assertEqual(
        site_dev.substep_measurements_spec()["rf/dist"].shape, (2,)
    )
    self.assertEqual(
        site_dev.substep_measurements_spec()["rf/normal"].shape, (2, 3)
    )
    self.assertEqual(
        site_dev.substep_measurements_spec()["rf/depth"].shape, (2,)
    )
    expected_dist = torch.tensor(
        (2.0, -1.0),
        dtype=meas["rf/depth"].dtype,
        device=meas["rf/depth"].device,
    ).expand(sim.nworld, 2)
    torch.testing.assert_close(meas["rf/dist"], expected_dist)
    torch.testing.assert_close(meas["rf/depth"], expected_dist)
    self.assertEqual(meas["rf/normal"].shape, (sim.nworld, 2, 3))

    # New camera sensor propagated XML/MjSpec parameters to compiled model.
    cam_sid = int(mjm.sensor("cam_rf_cam_rangefinder").id)
    self.assertAlmostEqual(float(mjm.sensor_cutoff[cam_sid]), 3.0)
    self.assertAlmostEqual(float(mjm.sensor_noise[cam_sid]), 0.05)
    self.assertEqual(int(mjm.sensor_history[cam_sid, 0]), 4)
    self.assertEqual(int(mjm.sensor_history[cam_sid, 1]), 1)
    self.assertAlmostEqual(float(mjm.sensor_delay[cam_sid]), 0.01)
    self.assertAlmostEqual(float(mjm.sensor_interval[cam_sid, 0]), 0.02)
    self.assertEqual(meas["cam_rf/point"].shape, (sim.nworld, 4, 3))
    self.assertEqual(meas["cam_rf/depth"].shape, (sim.nworld, 4))

  @parameterized.named_parameters(
      ("none", {}, "exactly one"),
      ("empty_sites", {"site": ()}, "exactly one"),
      ("empty_site_str", {"site": ""}, "non-empty"),
      ("empty_camera_str", {"camera": ""}, "non-empty"),
      ("both", {"site": "front", "camera": "cam"}, "exactly one"),
      ("duplicate_sites", {"site": ("front", "front")}, "duplic"),
      ("empty_data", {"site": "front", "data": ""}, "non-empty"),
      ("bad_data", {"site": "front", "data": "bogus"}, "unknown"),
      ("negative_cutoff", {"site": "front", "cutoff": -1.0}, "non-negative"),
      ("inf_cutoff", {"site": "front", "cutoff": float("inf")}, "non-negative"),
      ("nan_cutoff", {"site": "front", "cutoff": float("nan")}, "non-negative"),
      ("bad_interp", {"site": "front", "interp": "spline"}, "interp"),
      ("bad_interp_int", {"site": "front", "interp": 3}, "interp"),
      ("bad_interval_len", {"site": "front", "interval": (0.1,)}, "2-tuple"),
  )
  def test_invalid_arguments(
      self,
      kwargs: Mapping[str, object],
      error_regex: str,
  ) -> None:
    with self.assertRaisesRegex(ValueError, error_regex):
      rangefinder_device.RangefinderDevice(
          name="rf", **kwargs  # pyrefly: ignore[bad-argument-type]
      )


if __name__ == "__main__":
  absltest.main()
