"""Regression checks for per-robot Section 1 route progression in the simulator."""

import unittest

import numpy as np

from motrix_envs import registry


class Section011WaypointsTest(unittest.TestCase):
    def test_independent_routes_and_progress_across_switches(self):
        env = registry.make("vbot_navigation_section011_waypoints", num_envs=3)
        state = env.init_state()
        info = state.info
        np.testing.assert_array_equal(info["pose_commands"][:, :2], np.zeros((3, 2)))

        def move_to(positions):
            previous_target = info["pose_commands"][:, :2].copy()
            previous_distance = info["previous_distance"].copy()
            pose = state.data.dof_pos.copy()
            pose[:, 3:6] = positions
            state.data.set_dof_pos(pose, env.model)
            env.model.forward_kinematic(state.data)
            env.update_state(state)
            self.assertFalse(state.terminated.any())
            old_distance = np.linalg.norm(pose[:, 3:5] - previous_target, axis=1)
            new_distance = np.linalg.norm(pose[:, 3:5] - info["pose_commands"][:, :2], axis=1)
            np.testing.assert_allclose(state.reward, previous_distance - old_distance, atol=2e-6)
            np.testing.assert_allclose(info["previous_distance"], new_distance, atol=2e-6)

        # Wrong zone order, outside a flat face of the scoring mesh, above the volume.
        angle = np.pi / 32
        positions = np.array([
            [0, 4.4, 1.1],
            [0.999 * np.cos(angle), 0.999 * np.sin(angle), 0.65],
            [0, 0, 2.0],
        ])
        move_to(positions)
        np.testing.assert_array_equal(info["bonus_score"], [0, 0, 0])

        positions[0] = [0, -0.8, 0.65]
        move_to(positions)
        move_to(positions)
        np.testing.assert_array_equal(info["bonus_score"], [4, 0, 0])
        np.testing.assert_allclose(info["pose_commands"][0, :2], env.cfg.bonus_zones[1].xy)

        positions[:2] = [[0, 4.1, 1.2], [0.4, 0, 0.65]]
        move_to(positions)
        np.testing.assert_array_equal(info["bonus_score"], [6, 4, 0])
        positions[0] = [0, 0, 0.65]
        move_to(positions)
        np.testing.assert_array_equal(info["bonus_score"], [6, 4, 0])

        state.terminated[:] = [False, True, False]
        env._reset_done_envs()
        np.testing.assert_array_equal(info["waypoint_index"], [2, 0, 0])
        np.testing.assert_array_equal(info["bonus_score"], [6, 0, 0])
        np.testing.assert_allclose(info["pose_commands"][0, :2], env.cfg.finish_xy)
        np.testing.assert_array_equal(info["pose_commands"][1, :2], [0, 0])
