import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from motrix_envs.math.quaternion import Quaternion
from P_bumper_clearance.original_reward import (
    EXTREME_PLANAR_SPEED_MPS, OriginalCourseRewardEnv, WEIGHTS, reward_components, swing_landing_bonus,
)
from P_bumper_clearance.reward_audit import RewardAudit


class OriginalCourseRewardTest(unittest.TestCase):
    def test_physics_errors_and_tilt_terminate_only_affected_rows(self):
        class InjectedEnv(OriginalCourseRewardEnv):
            def physics_step(self):
                super().physics_step()
                data = self.state.data
                # Inject after physics so the first stage tested is termination handling.
                positions = data.dof_pos.copy()
                positions[4:, 4] = 0.1  # The two tilt probes are in the rough patch.
                positions[4:, 6:10] = Quaternion.from_euler(np.deg2rad([61., 59.]), 0., np.pi / 2)
                data.set_dof_pos(positions, self.model)
                velocities = data.dof_vel.copy()
                velocities[[0, 3], 3] = [EXTREME_PLANAR_SPEED_MPS + 1, EXTREME_PLANAR_SPEED_MPS - 1]
                joint = self.model.get_joint("FR_hip_joint")
                velocities[[1, 2], joint.dof_vel_index] = [np.nan, np.inf]
                data.set_dof_vel(velocities)
                self.model.forward_kinematic(data[np.isfinite(velocities).all(axis=1)])

        self.addCleanup(np.random.set_state, np.random.get_state())
        np.random.seed(42)
        env = InjectedEnv(6, reward_components, body_forward_speed=.5, threshold=.035)
        env.record_replays = True
        initial = env.init_state().data.dof_pos.copy()
        state = env.step(np.zeros((6, 12), dtype=np.float32))
        np.testing.assert_array_equal(state.terminated, [True, True, True, False, True, False])
        np.testing.assert_array_equal(state.truncated, False)
        np.testing.assert_array_equal(env.reward_terms["termination"], [-10., -10., -10., 0., -10., 0.])
        np.testing.assert_array_equal(state.reward[:3], -10.)
        self.assertTrue(np.isfinite(state.obs).all())
        self.assertTrue(np.isfinite(state.reward).all())
        self.assertTrue(np.isfinite(state.data.dof_vel).all())
        np.testing.assert_array_equal(state.info["steps"], [0, 0, 0, 1, 0, 1])
        details = env.last_step["termination_details"]
        np.testing.assert_array_equal(details["tilt_only_in_rough"], [False, False, False, False, True, False])
        np.testing.assert_array_equal(details["nonfinite_state"], [False, True, True, False, False, False])
        np.testing.assert_array_equal(details["extreme_speed"], [True, False, False, False, False, False])
        np.testing.assert_array_equal(env.last_step["dof_pos"][:3], initial[:3])
        np.testing.assert_allclose(details["body_tilt_deg"][4:], [61., 59.], atol=1e-4)

    def test_failure_at_timeout_and_partial_reset(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        np.random.seed(42)
        env = OriginalCourseRewardEnv(3, reward_components, body_forward_speed=.5, threshold=.035)
        state = env.init_state()
        state.info["steps"][:2] = env.cfg.max_episode_steps - 1
        state.info["foot_air_s"][:2] = .2
        poses = state.data.dof_pos.copy()
        poses[0, 4] = -3.6
        state.data.set_dof_pos(poses, env.model)
        env.model.forward_kinematic(state.data)
        state = env.step(np.zeros((3, 12), dtype=np.float32))
        np.testing.assert_array_equal(state.terminated, [True, False, False])
        np.testing.assert_array_equal(state.truncated, [False, True, False])
        np.testing.assert_array_equal(env.reward_terms["termination"], [-10., 0., 0.])
        np.testing.assert_array_equal(state.info["foot_air_s"][:2], 0.)
        self.assertEqual(state.obs.shape, (3, 284))

    def test_navigation_requires_supported_upright_forward_motion_and_command(self):
        # Forward, lateral, turning in place, tilted, failed, no command, airborne, backward.
        rows = 8
        joints = np.zeros((rows, 12))
        command = np.tile([0.5, 0., 0.], (rows, 1))
        command[5] = 0.
        velocity = np.tile([0.5, 0., 0.], (rows, 1))
        velocity[1] = [0., 0.5, 0.]
        velocity[2] = [0., 0., 2.]
        velocity[7] = [-0.5, 0., 0.]
        tilt = np.zeros(rows)
        tilt[3] = np.deg2rad(37.)
        failed = np.arange(rows) == 4
        support = np.arange(rows) != 6
        terms = reward_components(np.full(rows, .01), np.zeros(rows, bool), failed, .01, command, velocity,
            goal_vector_xy=np.tile([1., 0.], (rows, 1)), tilt_rad=tilt, heading=np.zeros(rows),
            body_z_velocity=np.zeros(rows), gyro_xy=np.zeros((rows, 2)), ground_support=support,
            landing_bonus=np.full(rows, .05), torque=joints, joint_velocity=joints, joint_acceleration=joints,
            action_delta=joints, soft_limit_excess=joints, hip_offset=np.zeros((rows, 4)))
        for name in ("forward_progress", "tracking_yaw", "feet_air_time"):
            self.assertGreater(terms[name][0], 0.)
            np.testing.assert_array_equal(terms[name][1:], 0.)
        self.assertGreater(terms["tracking_goal_vel"][0], 0.)
        self.assertLess(terms["tracking_goal_vel"][-1], 0.)
        self.assertLess(terms["lateral_velocity"][1], 0.)
        self.assertLess(terms["yaw_rate_error"][2], 0.)
        self.assertEqual(terms["termination"][4], -10.)
        self.assertFalse(set(terms) & {"reach_all_goal", "step_center_landing", "base_stair_collision"})

    def test_air_time_pays_only_a_supported_advancing_landing_of_reasonable_duration(self):
        times = np.array([[.15] * 4, [.04, .28, .4, .15]])
        advance = np.array([[.04, .04, .01, .04], [.05] * 4])
        touching = np.array([[True, False, True, True], [True] * 4])
        supported = np.array([[True, True, True, False], [True] * 4])
        np.testing.assert_allclose(swing_landing_bonus(times, advance, touching, supported), [.07, .07])

    def test_audit_uses_same_discount_origin_for_progress_and_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            audit = RewardAudit(path, 1, rollout=4, gamma=.9, dt=.5)
            joints = np.zeros((1, 12))
            for step in range(4):
                terms = {name: np.zeros(1, dtype=np.float32) for name in (*WEIGHTS, "bumper_clearance")}
                if step == 3:
                    terms["termination"][0] = -10.
                else:
                    terms["forward_progress"][0] = 1.
                audit.observe_control(joints, joints, joints, joints, np.ones(12), .25)
                audit.record(terms, sum(terms.values()), np.array([step == 3]),
                             dict(fell=[step == 3], outside=[False], wall=[False]))
            with (path / "failure_returns.csv").open() as file:
                row, = list(csv.DictReader(file))
            self.assertAlmostEqual(float(row["positive_forward_progress"]), 1 + .9 + .9**2)
            self.assertAlmostEqual(float(row["failure_cost"]), 10 * .9**3)
            self.assertAlmostEqual(float(row["tail_positive_forward_progress"]), 1.)
            self.assertAlmostEqual(float(row["tail_failure_cost"]), 9.)
            self.assertEqual(audit.lengths[0], 0)
            with (path / "reward_terms.csv").open() as file:
                row, = list(csv.DictReader(file))
            self.assertAlmostEqual(float(row["mean_total"]), -1.75)
