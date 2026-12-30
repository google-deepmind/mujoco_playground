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

"""Tests for model_randomization utilities."""

import functools

from absl.testing import absltest
from absl.testing import parameterized
import mujoco
import mujoco_warp as mjw
from reaf.simulation.torch._src.common import model_randomization
from reaf.simulation.torch._src.common import noise
from reaf.simulation.torch._src.core import torch_wrapper
import torch
import warp as wp

XML = """
<mujoco model="randomization_test">
  <worldbody>
    <body name="floor">
      <geom name="floor" type="plane" size="1 1 0.1" friction="0.5 0.1 0.01"/>
    </body>
    <body name="box1" pos="0 0 1">
      <freejoint/>
      <geom name="box1_geom" type="box" size="0.1 0.1 0.1" friction="0.8 0.2 0.02"/>
    </body>
    <body name="box2" pos="0 0 2">
      <freejoint/>
      <geom name="box2_geom" type="box" size="0.1 0.1 0.1" friction="0.6 0.15 0.015"/>
    </body>
    <body name="robot_link1" pos="1 0 1">
      <joint name="joint1" type="hinge" axis="0 0 1"/>
      <geom name="robot_geom1" type="capsule" size="0.05 0.2" friction="0.7 0.1 0.01"/>
      <body name="robot_link2" pos="0.4 0 0">
        <joint name="joint2" type="hinge" axis="0 0 1"/>
        <geom name="robot_geom2" type="capsule" size="0.05 0.2" friction="0.7 0.1 0.01"/>
      </body>
    </body>
    <camera name="wrist_cam" pos="0 -1 1" fovy="61"/>
  </worldbody>
  <actuator>
    <general name="test_actuator" joint="joint1" biastype="affine" gainprm="10" biasprm="0 -10 0.1"/>
    <pid name="test_pid" joint="joint2" kp="20" kv="2" ki="3"/>
    <pid name="pid_slew_no_ki" joint="joint2" kp="20" kv="2" slewmax="5"/>
  </actuator>
  <contact>
    <pair name="box1_box2" geom1="box1_geom" geom2="box2_geom" friction="0.5 0.5 0.01 0.001 0.001" solref="0.02 1.0"/>
  </contact>
</mujoco>
"""


_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


class RandomizeFieldTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    wp.init()
    wp.set_device(_DEVICE)
    wp.config.kernel_cache_dir = "/tmp/kernel_cache"
    self.nworld = 4
    self.spec = mujoco.MjSpec.from_string(XML)
    self.mj_model = self.spec.compile()
    self.mjw_model = mjw.put_model(self.mj_model)
    self.mj_data = mujoco.MjData(self.mj_model)
    self.mjw_data = mjw.put_data(
        self.mj_model, self.mj_data, nworld=self.nworld
    )
    self.model = torch_wrapper.TorchWrapper(self.mjw_model, nworld=self.nworld)
    self.device = self.model.geom_friction.device

  def test_randomize_geom_friction_all_axes(self):
    """Test randomizing all friction axes for matched geoms."""
    original = self.model.geom_friction[:].clone()

    model_randomization.randomize_field(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        field="geom_friction",
        pattern="box.*",
        noise=noise.Noise(dist=noise.Uniform(low=0.1, high=0.9), op="replace"),
    )
    self.assertEqual(
        self.model.pending_set_const, torch_wrapper.SetConstLevel.NONE
    )

    new = self.model.geom_friction[:]
    # Match box1_geom and box2_geom (IDs 1 and 2).
    box_ids = [
        self.mj_model.geom("box1_geom").id,
        self.mj_model.geom("box2_geom").id,
    ]
    for geom_id in box_ids:
      for axis in range(3):
        # Values should be changed.
        self.assertFalse(
            torch.allclose(original[:, geom_id, axis], new[:, geom_id, axis])
        )
        # Values should be in range.
        self.assertTrue((new[:, geom_id, axis] >= 0.1).all())
        self.assertTrue((new[:, geom_id, axis] <= 0.9).all())

    # Floor geom should be unchanged.
    floor_id = self.mj_model.geom("floor").id
    torch.testing.assert_close(original[:, floor_id], new[:, floor_id])

  def test_randomize_geom_friction_single_axis(self):
    """Test randomizing only slide friction (axis 0)."""
    original = self.model.geom_friction[:].clone()

    model_randomization.randomize_field(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        field="geom_friction",
        pattern="robot_geom.*",
        noise={
            0: noise.Noise(dist=noise.Uniform(low=0.3, high=1.5), op="replace")
        },
    )
    self.assertEqual(
        self.model.pending_set_const, torch_wrapper.SetConstLevel.NONE
    )

    new = self.model.geom_friction[:]
    robot_ids = [
        self.mj_model.geom("robot_geom1").id,
        self.mj_model.geom("robot_geom2").id,
    ]
    for geom_id in robot_ids:
      # Slide friction (axis 0) should be randomized.
      self.assertTrue((new[:, geom_id, 0] >= 0.3).all())
      self.assertTrue((new[:, geom_id, 0] <= 1.5).all())
      # Spin and roll friction (axes 1, 2) should be unchanged.
      torch.testing.assert_close(original[:, geom_id, 1:], new[:, geom_id, 1:])

  def test_randomize_pair_solref_and_friction(self):
    """Test per-axis randomization of pair_solref and pair_friction."""
    orig_solref = self.model.pair_solref[:].clone()
    orig_friction = self.model.pair_friction[:].clone()

    pair_id = self.mj_model.pair("box1_box2").id
    self.assertTrue((orig_solref[:, pair_id, 1] >= 0.5).all())
    self.assertTrue((orig_friction[:, pair_id, 0] < 1.2).all())
    model_randomization.randomize_field(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        field="pair_solref",
        pattern="box1_box2",
        noise={
            1: noise.Noise(dist=noise.Uniform(low=0.1, high=0.5), op="replace")
        },
    )
    model_randomization.randomize_field(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        field="pair_friction",
        pattern="box1_box2",
        noise={
            0: noise.Noise(dist=noise.Uniform(low=1.2, high=2.5), op="replace")
        },
    )
    self.assertEqual(
        self.model.pending_set_const, torch_wrapper.SetConstLevel.NONE
    )

    new_solref = self.model.pair_solref[:]
    dampratio = new_solref[:, pair_id, 1]
    torch.testing.assert_close(
        orig_solref[:, pair_id, 0], new_solref[:, pair_id, 0]
    )
    self.assertTrue((dampratio >= 0.1).all())
    self.assertTrue((dampratio < 0.5).all())
    self.assertTrue((dampratio != orig_solref[:, pair_id, 1]).all())
    self.assertTrue((dampratio != dampratio[0]).any())

    new_friction = self.model.pair_friction[:]
    tangent1 = new_friction[:, pair_id, 0]
    self.assertTrue((tangent1 >= 1.2).all())
    self.assertTrue((tangent1 < 2.5).all())
    self.assertTrue((tangent1 != orig_friction[:, pair_id, 0]).all())
    self.assertTrue((tangent1 != tangent1[0]).any())
    torch.testing.assert_close(
        orig_friction[:, pair_id, 1:], new_friction[:, pair_id, 1:]
    )

  def test_randomize_pair_friction_isotropic(self):
    """Test shared random draw across tangent1 and tangent2 via tuple key."""
    orig_friction = self.model.pair_friction[:].clone()

    pair_id = self.mj_model.pair("box1_box2").id
    self.assertTrue((orig_friction[:, pair_id, 0] < 1.2).all())
    model_randomization.randomize_field(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        field="pair_friction",
        pattern="box1_box2",
        noise={
            (0, 1): noise.Noise(
                dist=noise.Uniform(low=1.2, high=2.5), op="replace"
            )
        },
    )

    new_friction = self.model.pair_friction[:]
    tangent1 = new_friction[:, pair_id, 0]
    tangent2 = new_friction[:, pair_id, 1]
    self.assertTrue((tangent1 >= 1.2).all())
    self.assertTrue((tangent1 < 2.5).all())
    # Must actually draw distinct per-world values (not stay unchanged/const).
    self.assertTrue((tangent1 != orig_friction[:, pair_id, 0]).all())
    self.assertTrue((tangent1 != tangent1[0]).any())
    # Both tangent axes share the exact same sampled draw per world.
    self.assertTrue(torch.equal(tangent1, tangent2))
    # Spin and rolling friction remain unchanged.
    torch.testing.assert_close(
        orig_friction[:, pair_id, 2:], new_friction[:, pair_id, 2:]
    )
    self.assertEqual(
        self.model.pending_set_const, torch_wrapper.SetConstLevel.NONE
    )

  def test_randomize_pair_friction_isotropic_broadcast_scale(self):
    """Test shared scale draw broadcast across worlds via tuple key."""
    orig_friction = self.model.pair_friction[:].clone()
    pair_id = self.mj_model.pair("box1_box2").id
    self.assertTrue((orig_friction[:, pair_id, 0] > 0.0).all())
    model_randomization.randomize_field(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        field="pair_friction",
        pattern="box1_box2",
        noise={(0, 1): noise.uniform(2.0, 3.0, op="scale")},
        broadcast_axes=(0,),
    )
    new_friction = self.model.pair_friction[:]
    t1 = new_friction[:, pair_id, 0]
    t2 = new_friction[:, pair_id, 1]
    self.assertTrue(torch.equal(t1, t2))
    # Broadcast along world axis gives every world the same scaled value.
    self.assertTrue((t1 == t1[0]).all())
    self.assertTrue((t1 >= 2.0 * orig_friction[:, pair_id, 0]).all())
    self.assertTrue((t1 < 3.0 * orig_friction[:, pair_id, 0]).all())

  def test_randomize_field_invalid_axis_groups(self):
    """Test validation of empty, overlapping, and rotation per-axis dicts."""
    with self.assertRaisesRegex(ValueError, "Empty axis group"):
      model_randomization.randomize_field(
          self.model,  # pyrefly: ignore[bad-argument-type]
          self.spec,
          self.device,
          field="pair_friction",
          pattern="box1_box2",
          noise={(): noise.uniform(0.1, 0.2, op="replace")},
      )
    with self.assertRaisesRegex(ValueError, "Duplicate or overlapping axis"):
      model_randomization.randomize_field(
          self.model,  # pyrefly: ignore[bad-argument-type]
          self.spec,
          self.device,
          field="pair_friction",
          pattern="box1_box2",
          noise={(0, 1): noise.uniform(0.1, 0.2), 0: noise.uniform(0.1, 0.2)},
      )
    with self.assertRaisesRegex(ValueError, "Rotation noise"):
      model_randomization.randomize_field(
          self.model,  # pyrefly: ignore[bad-argument-type]
          self.spec,
          self.device,
          field="pair_friction",
          pattern="box1_box2",
          noise={(0, 1): noise.Noise(dist=noise.SO3Uniform(low=0.0, high=0.1))},
      )

  def test_randomize_body_mass(self):
    """Test randomizing body mass with scale operation."""
    original = self.model.body_mass[:].clone()

    model_randomization.randomize_field(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        field="body_mass",
        pattern="box.*",
        noise=noise.Noise(dist=noise.Uniform(low=0.8, high=1.2), op="scale"),
    )
    self.assertEqual(
        self.model.pending_set_const, torch_wrapper.SetConstLevel.FULL
    )

    new = self.model.body_mass[:]
    box_ids = [self.mj_model.body("box1").id, self.mj_model.body("box2").id]
    for body_id in box_ids:
      # Mass should be scaled within 0.8-1.2x.
      ratio = new[:, body_id] / original[:, body_id]
      self.assertTrue((ratio >= 0.8).all())
      self.assertTrue((ratio <= 1.2).all())

  def test_randomize_cam_fovy(self):
    """Test randomizing camera fovy, the field the renderer reads.

    A camera that declares fovy (rather than sensorsize/focal) is rendered
    from cam_fovy alone, so this is the only FOV field worth randomizing for
    such a camera. Assert the values both land in range and actually differ
    across worlds, so a term that silently fails to bind is caught.
    """
    cam_id = self.mj_model.camera("wrist_cam").id
    original = self.model.cam_fovy[:].clone()

    model_randomization.randomize_field(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        field="cam_fovy",
        pattern="wrist_cam",
        noise=noise.Noise(dist=noise.Uniform(low=0.9, high=1.1), op="scale"),
    )
    self.assertEqual(
        self.model.pending_set_const, torch_wrapper.SetConstLevel.NONE
    )

    new = self.model.cam_fovy[:, cam_id]
    ratio = new / original[:, cam_id]
    self.assertTrue((ratio >= 0.9).all())
    self.assertTrue((ratio <= 1.1).all())
    # Ensure randomization actually changed values from original.
    self.assertFalse(torch.allclose(new, original[:, cam_id]))
    # Every world must get its own draw.
    self.assertLen(torch.unique(new), self.nworld)

  def test_randomize_geom_size_recomputes_bounds(self):
    """Test that randomizing geom_size updates rbound and aabb via set_const."""
    original_size = self.model.geom_size[:].clone()

    model_randomization.randomize_field(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        field="geom_size",
        pattern="box.*",
        noise=noise.Noise(dist=noise.Uniform(low=1.5, high=1.5), op="scale"),
    )
    self.assertEqual(
        self.model.pending_set_const, torch_wrapper.SetConstLevel.FIXED
    )
    self.assertCountEqual(self.model._defaults.keys(), ["geom_size"])

    mjw.set_const(self.model.obj, self.mjw_data, groups=mjw.SetConstGroup.FIXED)

    new_size = self.model.geom_size[:]
    new_rbound = self.model.geom_rbound[:]
    new_aabb = self.model.geom_aabb[:]

    box_ids = [
        self.mj_model.geom("box1_geom").id,
        self.mj_model.geom("box2_geom").id,
    ]

    for geom_id in box_ids:
      # Size should be exactly 1.5x scaled
      torch.testing.assert_close(
          new_size[:, geom_id], original_size[:, geom_id] * 1.5
      )

      # Box geometry bounds recomputation:
      # rbound = sqrt(s0^2 + s1^2 + s2^2)
      s = new_size[:, geom_id]
      expected_rbound = torch.sqrt((s * s).sum(dim=-1))
      torch.testing.assert_close(new_rbound[:, geom_id], expected_rbound)

      # aabb index 1 (half-size) should match size
      torch.testing.assert_close(new_aabb[:, geom_id, 1], s)

  @parameterized.named_parameters(
      dict(
          testcase_name="omitted_uses_defaults",
          use_default_post_processors=None,
          use_custom=False,
          expected_inertia_scale=2.0,
          expected_defaults=("body_mass", "body_inertia"),
      ),
      dict(
          testcase_name="default_post_processors",
          use_default_post_processors=True,
          use_custom=False,
          expected_inertia_scale=2.0,
          expected_defaults=("body_mass", "body_inertia"),
      ),
      dict(
          testcase_name="disable_default_post_processors",
          use_default_post_processors=False,
          use_custom=False,
          expected_inertia_scale=1.0,
          expected_defaults=("body_mass",),
      ),
      dict(
          testcase_name="custom_overrides_defaults",
          use_default_post_processors=True,
          use_custom=True,
          expected_inertia_scale=1.0,
          expected_defaults=("body_mass",),
      ),
      dict(
          testcase_name="custom_with_defaults_disabled",
          use_default_post_processors=False,
          use_custom=True,
          expected_inertia_scale=1.0,
          expected_defaults=("body_mass",),
      ),
  )
  def test_randomize_body_mass_post_processors(
      self,
      use_default_post_processors: bool | None,
      use_custom: bool,
      expected_inertia_scale: float,
      expected_defaults: tuple[str, ...],
  ):
    """Test default and custom post-processor handling on body_mass."""
    called = []

    def custom_fn(model, spec, bound, env_mask, current, result):
      del model, spec, bound, env_mask, current, result
      called.append(True)

    box1_id = self.mj_model.body("box1").id
    orig_mass = self.model.body_mass[:, box1_id].clone()
    orig_inertia = self.model.body_inertia[:, box1_id].clone()

    randomize = functools.partial(
        model_randomization.randomize_field,
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        field="body_mass",
        pattern="box1",
        noise=noise.Noise(dist=noise.Uniform(low=2.0, high=2.0), op="scale"),
        custom_post_processors=custom_fn if use_custom else None,
    )
    # Omit the flag when None to exercise the default parameter value directly.
    if use_default_post_processors is None:
      randomize()
    else:
      randomize(use_default_post_processors=use_default_post_processors)
    self.assertEqual(
        self.model.pending_set_const, torch_wrapper.SetConstLevel.FULL
    )
    self.assertCountEqual(self.model._defaults.keys(), expected_defaults)
    self.assertLen(called, int(use_custom))
    torch.testing.assert_close(
        self.model.body_mass[:, box1_id], orig_mass * 2.0
    )
    torch.testing.assert_close(
        self.model.body_inertia[:, box1_id],
        orig_inertia * expected_inertia_scale,
        rtol=1e-5,
        atol=1e-5,
    )

  def test_randomize_body_mass_preserves_massless_bodies(self):
    """Massless bodies matched by a pattern stay at zero mass and inertia."""
    floor_id = self.mj_model.body("floor").id
    box1_id = self.mj_model.body("box1").id
    orig_box1_mass = self.model.body_mass[:, box1_id].clone()

    model_randomization.randomize_field(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        field="body_mass",
        pattern=".*",
        noise=noise.Noise(dist=noise.Uniform(low=0.5, high=0.5), op="add"),
    )
    torch.testing.assert_close(
        self.model.body_mass[:, floor_id],
        torch.zeros_like(self.model.body_mass[:, floor_id]),
    )
    torch.testing.assert_close(
        self.model.body_inertia[:, floor_id],
        torch.zeros_like(self.model.body_inertia[:, floor_id]),
    )
    torch.testing.assert_close(
        self.model.body_mass[:, box1_id], orig_box1_mass + 0.5
    )

  def test_randomize_field_with_custom_post_processor(self):
    """Test that passing a custom post-processor list works perfectly."""
    called_args = []

    def mock_processor(model, spec, bound, env_mask, current, result):
      # Actively apply a post-processing side-effect on a derived field
      bound.set("rbound", result[..., 0] * 2.0, env_mask=env_mask)
      called_args.append((model, spec, bound, env_mask, current, result))

    model_randomization.randomize_field(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        field="geom_friction",
        pattern="box1_geom",
        noise=noise.Noise(
            dist=noise.Uniform(low=0.15, high=0.15), op="replace"
        ),
        custom_post_processors=mock_processor,
    )
    self.assertEqual(
        self.model.pending_set_const, torch_wrapper.SetConstLevel.NONE
    )

    # Verify that the custom processor was called exactly once.
    self.assertEqual(len(called_args), 1)
    model, spec, _, env_mask, current, _ = called_args[0]
    self.assertEqual(model, self.model)
    self.assertEqual(spec, self.spec)
    self.assertIsNone(env_mask)

    # The custom post-processor should have updated rbound from result.
    geom_id = self.mj_model.geom("box1_geom").id
    torch.testing.assert_close(
        self.model.geom_rbound[:, geom_id],
        torch.full_like(current[:, 0, 0], 0.3),
    )

  def test_randomize_with_env_mask(self):
    """Test randomizing only a subset of environments."""
    original = self.model.geom_friction[:].clone()
    env_mask = torch.tensor(
        [False, True, False, True], dtype=torch.bool, device=self.device
    )

    model_randomization.randomize_field(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        field="geom_friction",
        pattern="floor",
        noise=noise.Noise(dist=noise.Uniform(low=0.1, high=0.2), op="replace"),
        env_mask=env_mask,
    )

    new = self.model.geom_friction[:]
    floor_id = self.mj_model.geom("floor").id

    # Envs 0 and 2 should be unchanged.
    torch.testing.assert_close(original[0, floor_id], new[0, floor_id])
    torch.testing.assert_close(original[2, floor_id], new[2, floor_id])

    # Envs 1 and 3 should be randomized.
    self.assertFalse(torch.allclose(original[1, floor_id], new[1, floor_id]))
    self.assertFalse(torch.allclose(original[3, floor_id], new[3, floor_id]))

  def test_unknown_field_raises(self):
    """Test that unknown field prefix raises ValueError."""
    with self.assertRaisesRegex(ValueError, "Unknown field prefix"):
      model_randomization.randomize_field(
          self.model,  # pyrefly: ignore[bad-argument-type]
          self.spec,
          self.device,
          field="invalid_field",
          pattern=".*",
          noise=noise.Noise(
              dist=noise.Uniform(low=0.1, high=0.9), op="replace"
          ),
      )

  def test_caching(self):
    """Test that bind_pattern is cached across calls."""
    self.assertEqual(len(self.model._bound_cache), 0)

    # First call.
    model_randomization.randomize_field(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        field="geom_friction",
        pattern="box.*",
        noise=noise.Noise(dist=noise.Uniform(low=0.1, high=0.9), op="replace"),
    )
    cache_size_1 = len(self.model._bound_cache)

    # Second call with same pattern - should reuse cache.
    model_randomization.randomize_field(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        field="geom_friction",
        pattern="box.*",
        noise=noise.Noise(dist=noise.Uniform(low=0.2, high=0.8), op="replace"),
    )
    cache_size_2 = len(self.model._bound_cache)

    self.assertEqual(cache_size_1, cache_size_2)

  def test_randomize_body_mass_dict_invalid(self):
    """Test that dict ranges with invalid keys for scalar fields raise ValueError."""
    with self.assertRaisesRegex(
        ValueError, "does not support per-axis noise dict"
    ):
      model_randomization.randomize_field(
          self.model,  # pyrefly: ignore[bad-argument-type]
          self.spec,
          self.device,
          field="body_mass",
          pattern="box.*",
          noise={
              1: noise.Noise(dist=noise.Uniform(low=0.8, high=1.2), op="scale")
          },
      )

  def test_randomize_actuator_gains(self):
    """Test randomizing actuator gains."""
    original_gainprm = self.model.actuator_gainprm[:].clone()
    original_biasprm = self.model.actuator_biasprm[:].clone()

    model_randomization.randomize_actuator_gains(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        pattern="test_actuator",
        kp_noise=noise.Noise(dist=noise.Uniform(low=0.8, high=1.2), op="scale"),
        kd_noise=noise.Noise(dist=noise.Uniform(low=0.5, high=1.5), op="scale"),
    )
    self.assertEqual(
        self.model.pending_set_const, torch_wrapper.SetConstLevel.NONE
    )

    new_gainprm = self.model.actuator_gainprm[:]
    new_biasprm = self.model.actuator_biasprm[:]

    actuator_id = self.mj_model.actuator("test_actuator").id

    # kp (gainprm[0]) should be randomized.
    self.assertFalse(
        torch.allclose(
            original_gainprm[:, actuator_id, 0],
            new_gainprm[:, actuator_id, 0],
        )
    )
    # biasprm[1] should be -kp.
    torch.testing.assert_close(
        new_biasprm[:, actuator_id, 1],
        -new_gainprm[:, actuator_id, 0],
    )

    # kd (calculated from biasprm[2] which is -kd) should be randomized.
    self.assertFalse(
        torch.allclose(
            original_biasprm[:, actuator_id, 2],
            new_biasprm[:, actuator_id, 2],
        )
    )

  def test_randomize_pid_actuator_gains(self):
    """Test randomizing kp, kd, and ki on a <pid> actuator."""
    pid_id = self.mj_model.actuator("test_pid").id
    orig_gain = self.model.actuator_gainprm[:, pid_id, 0].clone()
    orig_bias = self.model.actuator_biasprm[:, pid_id, 1:3].clone()

    # Randomize kp and kd only: ki (gainprm[0]) remains unchanged.
    model_randomization.randomize_actuator_gains(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        pattern="test_pid",
        kp_noise=noise.Noise(dist=noise.Uniform(low=1.5, high=1.5), op="scale"),
        kd_noise=noise.Noise(dist=noise.Uniform(low=2.0, high=2.0), op="scale"),
    )
    torch.testing.assert_close(
        self.model.actuator_biasprm[:, pid_id, 1], orig_bias[:, 0] * 1.5
    )
    torch.testing.assert_close(
        self.model.actuator_biasprm[:, pid_id, 2], orig_bias[:, 1] * 2.0
    )
    torch.testing.assert_close(
        self.model.actuator_gainprm[:, pid_id, 0], orig_gain
    )

    # Randomize ki (gainprm[0]), and reject ki_noise on non-PID actuators.
    model_randomization.randomize_actuator_gains(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        pattern="test_pid",
        ki_noise=noise.Noise(dist=noise.Uniform(low=0.5, high=0.5), op="scale"),
    )
    torch.testing.assert_close(
        self.model.actuator_gainprm[:, pid_id, 0], orig_gain * 0.5
    )
    with self.assertRaisesRegex(
        ValueError, "ki_noise is only supported for PID actuators"
    ):
      model_randomization.randomize_actuator_gains(
          self.model,  # pyrefly: ignore[bad-argument-type]
          self.spec,
          self.device,
          pattern="test_actuator",
          ki_noise=noise.Noise(
              dist=noise.Uniform(low=0.5, high=1.5), op="scale"
          ),
      )
    with self.assertRaisesRegex(ValueError, "compiled with ki > 0"):
      model_randomization.randomize_actuator_gains(
          self.model,  # pyrefly: ignore[bad-argument-type]
          self.spec,
          self.device,
          pattern="pid_slew_no_ki",
          ki_noise=noise.Noise(dist=noise.Uniform(low=0.5, high=1.5), op="add"),
      )

  def test_randomize_mixed_actuator_gains_sync_free(self):
    """Test mixed PID/non-PID gain randomization and CUDA sync-free execution."""
    act_id = self.mj_model.actuator("test_actuator").id
    pid_id = self.mj_model.actuator("test_pid").id
    orig_act_kp = self.model.actuator_gainprm[:, act_id, 0].clone()
    orig_pid_kp = -self.model.actuator_biasprm[:, pid_id, 1].clone()
    orig_pid_ki = self.model.actuator_gainprm[:, pid_id, 0].clone()

    # Warm up bind_pattern cache before enabling CUDA sync checks.
    self.model.bind_pattern(self.spec, mujoco.mjtObj.mjOBJ_ACTUATOR, "test_.*")

    prev_mode = None
    if self.device.type == "cuda":
      prev_mode = torch.cuda.get_sync_debug_mode()
      self.addCleanup(torch.cuda.set_sync_debug_mode, prev_mode)
      torch.cuda.set_sync_debug_mode("error")

    # Mixed pattern updates kp on both while leaving PID ki unchanged.
    model_randomization.randomize_actuator_gains(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        pattern="test_.*",
        kp_noise=noise.Noise(dist=noise.Uniform(low=2.0, high=2.0), op="scale"),
    )

    if prev_mode is not None:
      torch.cuda.set_sync_debug_mode(prev_mode)

    torch.testing.assert_close(
        self.model.actuator_gainprm[:, act_id, 0], orig_act_kp * 2.0
    )
    torch.testing.assert_close(
        self.model.actuator_biasprm[:, act_id, 1], -orig_act_kp * 2.0
    )
    torch.testing.assert_close(
        self.model.actuator_biasprm[:, pid_id, 1], -orig_pid_kp * 2.0
    )
    torch.testing.assert_close(
        self.model.actuator_gainprm[:, pid_id, 0], orig_pid_ki
    )

  def test_dcmotor_gainprm_slot_indices_match_mujoco(self):
    dcmotor_xml = """
    <mujoco>
      <worldbody>
        <body name="link" pos="0 0 1">
          <joint name="j" type="hinge" axis="0 1 0"/>
          <geom type="capsule" size="0.05 0.2"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor name="dc" joint="j" motorconst="0.5" resistance="1.0"
                 controller="11 13 17 0 0 29" input="pos"/>
      </actuator>
    </mujoco>
    """
    mj_model = mujoco.MjSpec.from_string(dcmotor_xml).compile()
    dc_id = mj_model.actuator("dc").id
    self.assertEqual(
        mj_model.actuator_gainprm[dc_id, model_randomization._DCMOTOR_KP_COL],
        11.0,
    )
    self.assertEqual(
        mj_model.actuator_gainprm[dc_id, model_randomization._DCMOTOR_KD_COL],
        17.0,
    )
    self.assertEqual(
        mj_model.actuator_gainprm[dc_id, model_randomization._DCMOTOR_VMAX_COL],
        29.0,
    )

  def test_randomize_dcmotor(self):
    dcmotor_xml = """
    <mujoco>
      <worldbody>
        <body name="link1" pos="0 0 1">
          <joint name="j1" type="hinge" axis="0 1 0"/>
          <geom type="capsule" size="0.05 0.2"/>
        </body>
        <body name="link2" pos="1 0 1">
          <joint name="j2" type="hinge" axis="0 1 0"/>
          <geom type="capsule" size="0.05 0.2"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor name="dc1" joint="j1" motorconst="0.5" resistance="1.0"
                 controller="20 0 2 0 0 48" input="pos"/>
        <dcmotor name="dc2" joint="j2" motorconst="0.5" resistance="1.0"
                 controller="20 0 2 0 0 48" input="pos"/>
        <position name="pos_act" joint="j1" kp="10" kv="1"/>
      </actuator>
    </mujoco>
    """
    spec = mujoco.MjSpec.from_string(dcmotor_xml)
    mj_model = spec.compile()
    mjw_model = mjw.put_model(mj_model)
    model = torch_wrapper.TorchWrapper(mjw_model, nworld=4)
    dc1_id = mj_model.actuator("dc1").id
    dc2_id = mj_model.actuator("dc2").id
    orig_gainprm = model.actuator_gainprm[:].clone()
    orig_biasprm = model.actuator_biasprm[:].clone()

    model_randomization.randomize_dcmotor(
        model,  # pyrefly: ignore[bad-argument-type]
        spec,
        self.device,
        pattern=("dc1", "dc2"),
        kp_noise=noise.uniform(1.5, 1.5, op="scale"),
        kd_noise=noise.uniform(2.0, 2.0, op="scale"),
        vmax_noise=noise.uniform(40.0, 56.0, op="replace"),
        shared_vmax=True,
    )
    new_gainprm = model.actuator_gainprm[:]
    torch.testing.assert_close(
        new_gainprm[:, dc1_id, 4], orig_gainprm[:, dc1_id, 4] * 1.5
    )
    torch.testing.assert_close(
        new_gainprm[:, dc1_id, 6], orig_gainprm[:, dc1_id, 6] * 2.0
    )
    # Shared bus voltage: identical across actuators per world, varies across worlds.
    torch.testing.assert_close(
        new_gainprm[:, dc1_id, 7], new_gainprm[:, dc2_id, 7]
    )
    self.assertFalse(
        torch.allclose(
            new_gainprm[:, dc1_id, 7],
            new_gainprm[:1, dc1_id, 7].expand(4),
        )
    )
    torch.testing.assert_close(
        new_gainprm[:, dc1_id, :4], orig_gainprm[:, dc1_id, :4]
    )
    torch.testing.assert_close(model.actuator_biasprm[:], orig_biasprm)

    # Shared bus voltage with op="scale" broadcasts one per-world multiplier.
    prev_vmax = new_gainprm[:, dc1_id, 7].clone()
    model_randomization.randomize_dcmotor(
        model,  # pyrefly: ignore[bad-argument-type]
        spec,
        self.device,
        pattern=("dc1", "dc2"),
        vmax_noise=noise.uniform(0.5, 1.5, op="scale"),
        shared_vmax=True,
    )
    scaled_gainprm = model.actuator_gainprm[:]
    torch.testing.assert_close(
        scaled_gainprm[:, dc1_id, 7], scaled_gainprm[:, dc2_id, 7]
    )
    self.assertFalse(torch.allclose(scaled_gainprm[:, dc1_id, 7], prev_vmax))

    with self.assertRaises(ValueError):
      model_randomization.randomize_dcmotor(
          model,  # pyrefly: ignore[bad-argument-type]
          spec,
          self.device,
          pattern=("dc1", "pos_act"),
          kp_noise=noise.uniform(0.8, 1.2, op="scale"),
      )

  def test_randomize_field_broadcast_axes(self):
    box1_id = self.mj_model.geom("box1_geom").id
    box2_id = self.mj_model.geom("box2_geom").id

    # Rank-3 dict noise + broadcast_axes=1: shared across matched geoms.
    model_randomization.randomize_field(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        field="geom_friction",
        pattern=("box1_geom", "box2_geom"),
        noise={0: noise.uniform(0.1, 2.0, op="replace")},
        broadcast_axes=1,
    )
    f1 = self.model.geom_friction[:, box1_id, 0]
    f2 = self.model.geom_friction[:, box2_id, 0]
    torch.testing.assert_close(f1, f2)
    self.assertFalse(torch.allclose(f1, f1[:1].expand_as(f1)))

    # Rank-3 non-dict noise + broadcast_axes=(1, 2): single scalar per world.
    model_randomization.randomize_field(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        field="geom_friction",
        pattern=("box1_geom", "box2_geom"),
        noise=noise.uniform(0.1, 2.0, op="replace"),
        broadcast_axes=(1, 2),
    )
    fric = self.model.geom_friction[:]
    torch.testing.assert_close(
        fric[:, box1_id, :], fric[:, box1_id, :1].expand(-1, 3)
    )
    torch.testing.assert_close(fric[:, box1_id, :], fric[:, box2_id, :])

    # Single-object match stays (nworld, 1, 3), keeping broadcast_axes=1 off axis 2.
    model_randomization.randomize_field(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        field="geom_friction",
        pattern="box1_geom",
        noise=noise.uniform(0.1, 2.0, op="replace"),
        broadcast_axes=1,
    )
    single = self.model.geom_friction[:, box1_id, :]
    self.assertFalse(torch.allclose(single, single[:, :1].expand(-1, 3)))

    # Rank-2 body_mass + op="replace" + broadcast_axes=1 (in-place post-proc).
    model_randomization.randomize_field(
        self.model,  # pyrefly: ignore[bad-argument-type]
        self.spec,
        self.device,
        field="body_mass",
        pattern=("box1", "box2"),
        noise=noise.uniform(0.5, 1.5, op="replace"),
        broadcast_axes=1,
    )
    b1_id = self.mj_model.body("box1").id
    b2_id = self.mj_model.body("box2").id
    torch.testing.assert_close(
        self.model.body_mass[:, b1_id], self.model.body_mass[:, b2_id]
    )

    # Dict noise rejects broadcasting across the last axis (including -1).
    with self.assertRaisesRegex(ValueError, "last axis"):
      model_randomization.randomize_field(
          self.model,  # pyrefly: ignore[bad-argument-type]
          self.spec,
          self.device,
          field="geom_friction",
          pattern=("box1_geom", "box2_geom"),
          noise={
              0: noise.uniform(0.5, 1.5, op="scale"),
              1: noise.uniform(0.5, 1.5, op="scale"),
          },
          broadcast_axes=-1,
      )


if __name__ == "__main__":
  absltest.main()
