import unittest

import numpy as np

from J_rough_50.reward import gated_speed
from P_bumper_clearance.segmented_environment import ROUGH_Y, SegmentedBumperEnv
from flat_stage import flat_approach_scene


class SegmentedPSpawnTest(unittest.TestCase):
    def test_regions_clearance_and_partial_resets(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        np.random.seed(2026)
        with flat_approach_scene(0.75) as reduced:
            for count, scene, counts in ((256, reduced, (102, 102, 52)), (512, None, (205, 205, 102))):
                with self.subTest(envs=count):
                    env = SegmentedBumperEnv(count, gated_speed, model_file=scene, threshold=0.035,
                                             body_forward_speed=0.5)
                    state = env.init_state()
                    pose = env._body.get_pose(state.data)
                    start, rough, top = (env.regions == region for region in ("start", "rough", "top"))
                    self.assertEqual(tuple(map(np.count_nonzero, (start, rough, top))), counts)
                    self.assertTrue((pose[start, 1] < -2.0).all())
                    for mask, (low, high) in ((rough, ROUGH_Y), (top, env.top_y)):
                        self.assertTrue(((pose[mask, 1] >= low) & (pose[mask, 1] <= high)).all())
                    toward = env.cfg.finish_xy - pose[rough, :2]
                    yaw = env._get_heading_from_quat(pose[rough, 3:7])
                    yaw_offset = yaw - np.arctan2(toward[:, 1], toward[:, 0])
                    self.assertLessEqual(np.max(np.abs(np.rad2deg(yaw_offset))), 10.001)
                    self.assertGreaterEqual(float(env.foot_clearance(state.data)[~start].min()), 0.00799)
                    np.testing.assert_allclose(state.info["previous_distance"],
                                               np.linalg.norm(pose[:, :2] - env.cfg.finish_xy, axis=1), atol=1e-6)
                    for _ in range(2):
                        saturated = np.random.choice((-1.0, 1.0), (count, 12)).astype(np.float32)
                        state = env.step(saturated)
                        self.assertFalse(state.done.any())
                    indices = np.array([0, counts[0], counts[0] + counts[1]])
                    state.info["steps"][indices] = env.cfg.max_episode_steps - 1
                    state = env.step(np.zeros((count, 12), dtype=np.float32))
                    np.testing.assert_array_equal(np.flatnonzero(state.truncated), indices)
                    y = state.data.dof_pos[indices, 4]
                    self.assertLess(y[0], -2.0)
                    self.assertTrue(ROUGH_Y[0] <= y[1] <= ROUGH_Y[1])
                    self.assertTrue(env.top_y[0] <= y[2] <= env.top_y[1])
                    common = state.obs[indices, :71]
                    for i in range(1, 4):
                        np.testing.assert_array_equal(state.obs[indices, i * 71:(i + 1) * 71], common)
