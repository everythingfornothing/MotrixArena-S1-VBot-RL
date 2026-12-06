import math
import unittest

import numpy as np

from motrix_envs import registry
from motrix_envs.math.quaternion import Quaternion
from motrix_envs.navigation.vbot.cfg import VBotSection011EnvCfg
from motrix_envs.navigation.vbot.vbot_section011_np import VBotSection011Env


class Section011SpawnTest(unittest.TestCase):
    def test_independent_spawn_ranges_apply_to_partial_resets(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        np.random.seed(2026)
        cfg = VBotSection011EnvCfg(spawn_x_offsets_m=(-0.08, -0.05), spawn_y_offsets_m=(0.02, 0.07))
        env = VBotSection011Env(cfg, num_envs=16)
        state = env.init_state()
        base = env.model.get_body(cfg.asset.body_name)
        initial = base.get_pose(state.data).copy()
        mask = np.arange(env.num_envs) % 2 == 0
        state.terminated[:] = mask
        env._reset_done_envs()
        current = base.get_pose(state.data)

        for poses in (initial, current[mask]):
            for axis, bounds in enumerate((cfg.spawn_x_offsets_m, cfg.spawn_y_offsets_m)):
                offsets = poses[:, axis] - cfg.init_state.pos[axis]
                self.assertTrue(np.all((bounds[0] <= offsets) & (offsets <= bounds[1])))
                self.assertGreater(np.ptp(offsets), 0)
        np.testing.assert_array_equal(current[~mask], initial[~mask])
        self.assertTrue(np.any(current[mask, :2] != initial[mask, :2]))

    def test_initial_and_partial_resets_face_the_platform(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        for task in ("vbot_navigation_section011", "vbot_navigation_section011_waypoints"):
            with self.subTest(task=task):
                np.random.seed(2026)
                env = registry.make(task, num_envs=4)
                state = env.init_state()
                base = env.model.get_body(env.cfg.asset.body_name)
                arrow = env.model.get_body("robot_heading_arrow")
                platform = env.model.get_geom("C_finish_platform")

                def check_heading():
                    pose = base.get_pose(state.data)
                    delta = platform.get_pose(state.data)[:, :2] - pose[:, :2]
                    target = delta / np.linalg.norm(delta, axis=1, keepdims=True)
                    for quat in (pose[:, 3:7], arrow.get_pose(state.data)[:, 3:7]):
                        forward = Quaternion.rotate_vector(quat, np.array([1.0, 0.0, 0.0]))
                        np.testing.assert_allclose(forward[:, :2], target, atol=1e-6)
                    np.testing.assert_array_equal(state.obs[:, 47], 0.0)  # yaw-rate command

                check_heading()
                initial_pose = base.get_pose(state.data).copy()
                mask = np.array([True, False, True, False])
                state.terminated[:] = mask
                env._reset_done_envs()
                check_heading()
                np.testing.assert_array_equal(base.get_pose(state.data)[~mask], initial_pose[~mask])

    def test_default_pd_holds_standing_pose_for_two_seconds(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        for task in ("vbot_navigation_section011", "vbot_navigation_section011_waypoints"):
            with self.subTest(task=task):
                np.random.seed(2026)
                env = registry.make(task, num_envs=16)
                state = env.init_state()
                for name in env.cfg.asset.foot_names:
                    foot = env.model.get_geom(name)
                    # The START slab surface is at world z = 0.
                    sole_z = foot.get_pose(state.data)[:, 2] - foot.size[0]
                    np.testing.assert_allclose(sole_z, 0.0, atol=1e-5, err_msg=name)

                base = env.model.get_body(env.cfg.asset.body_name)
                start_xy = base.get_pose(state.data)[:, :2].copy()
                # Zero offsets keep the PD target at the default joint angles.
                actions = np.zeros((env.num_envs, *env.action_space.shape), dtype=np.float32)
                for step in range(1, math.ceil(2.0 / env.cfg.ctrl_dt) + 1):
                    state = env.step(actions)
                    when = f"at {step * env.cfg.ctrl_dt:.2f} s"
                    # step() automatically resets finished rows. Reject any such transition.
                    self.assertFalse(state.done.any(), when)
                    xyz = base.get_pose(state.data)[:, :3]
                    self.assertGreaterEqual(xyz[:, 2].min(), 0.20, when)
                    drift = np.linalg.norm(xyz[:, :2] - start_xy, axis=1)
                    self.assertLessEqual(drift.max(), 0.05, when)
                    gravity = state.obs[:, 6:9]
                    tilt = np.arctan2(np.linalg.norm(gravity[:, :2], axis=1), -gravity[:, 2])
                    self.assertLessEqual(np.rad2deg(tilt).max(), 15.0, when)
                    for name in env.cfg.asset.foot_names:
                        normal = env.model.get_sensor_value(f"{name}_foot_contact", state.data)
                        self.assertTrue(np.all(np.linalg.norm(normal, axis=1) > 0.01), f"{name} {when}")
