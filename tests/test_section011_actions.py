import unittest

import numpy as np

from motrix_envs import registry


class Section011ActionTest(unittest.TestCase):
    def test_clips_each_joint_before_filtering(self):
        env = registry.make("vbot_navigation_section011", num_envs=2)
        state = env.init_state()
        raw = np.array([-8.0, -1.0, -0.5, 0.0, 0.25, 1.0, 4.0, 0.8, -3.0, 0.1, 1.2, -0.7], dtype=np.float32)
        actions = np.stack([raw, -raw])
        bounded = np.clip(actions, -1.0, 1.0)
        expected = np.zeros_like(actions)
        for sign in (1, 1, -1):
            command = sign * actions
            expected = env.action_filter_alpha * sign * bounded + (1 - env.action_filter_alpha) * expected
            expected_torques = env._compute_torques(expected, state.data)
            state = env.step(command)
            self.assertFalse(state.done.any())
            np.testing.assert_allclose(state.info["current_actions"], expected, atol=1e-6)
            np.testing.assert_allclose(state.data.actuator_ctrls, expected_torques, atol=1e-5)
            np.testing.assert_array_equal(command, sign * actions)
