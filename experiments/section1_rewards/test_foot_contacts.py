import unittest

import numpy as np

from J_rough_50.reward import gated_speed
from K_foot_contacts.environment import FootContactEnv


class FootContactTest(unittest.TestCase):
    def test_ground_air_and_partial_reset(self):
        env = FootContactEnv(3, gated_speed, body_forward_speed=0.5)
        state = env.init_state()
        self.assertEqual(state.obs.shape, (3, 71))
        np.testing.assert_array_equal(state.obs[:, -4:], np.ones((3, 4)))

        # Lift two robots, then reset just one of them while both are in midair.
        pose = state.data.dof_pos.copy()
        pose[:2, 5] += 0.5
        state.data.set_dof_pos(pose, env.model)
        env.model.forward_kinematic(state.data)
        actions = np.zeros((3, 12), dtype=np.float32)
        state = env.step(actions)
        np.testing.assert_array_equal(state.obs[:2, -4:], np.zeros((2, 4)))
        state.info["steps"][0] = env.cfg.max_episode_steps - 1
        state = env.step(actions)
        np.testing.assert_array_equal(state.truncated, [True, False, False])
        np.testing.assert_array_equal(state.obs[0, -4:], np.ones(4))
        np.testing.assert_array_equal(state.obs[1, -4:], np.zeros(4))
