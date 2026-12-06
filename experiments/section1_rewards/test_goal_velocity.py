import unittest

import numpy as np

from F_posture.reward import reward as posture_reward
from G_goal_velocity.reward import reward
from environment import ExperimentEnv
from motrix_envs.math.quaternion import Quaternion


class GoalVelocityTest(unittest.TestCase):
    def test_increment_tracks_only_the_requested_world_goal_component(self):
        goals = np.array([[0, 2]] * 7 + [[0, 0], [3, 4], [-1, 0]])
        commands = np.array([[0, 0.5, 0]] * 8 + [[0, 1, 0], [-0.5, 0, 0]])
        commands[5] = [0, 0, 1]  # Turn in place.
        velocities = np.array([
            [0.4, 0.1, 0], [0.4, 0, 0], [0, 0.9, 0], [0.4, -0.25, 0], [0, 0, 1],
            [0, 0.5, 0], [0, 0.5, 0], [0, 0.5, 0], [0.2, 0.1, 0], [-0.25, 0.9, 0],
        ])
        failed = np.zeros(10, dtype=bool)
        failed[6] = True
        args = (np.linspace(-0.1, 0.3, 10), np.zeros(10, dtype=bool), failed, 0.01, commands, velocities)
        tilt = np.linspace(0, 0.7, 10)
        increment = reward(*args, tilt_rad=tilt, goal_vector_xy=goals, world_command=True) - posture_reward(*args, tilt_rad=tilt)
        expected_fraction = np.array([0.2, 0, 1, -0.5, 0, 0, 0, 0, 0.25, 0.5])
        np.testing.assert_allclose(increment, 2 * 0.01 * expected_fraction, atol=1e-8)

    def test_body_speed_is_a_scalar_and_measured_speed_follows_the_waypoint(self):
        goals = np.array([[0., 2.], [-2., 0.], [0., 2.], [0., 2.], [0., 0.], [0., 2.]])
        commands = np.array([[0.5, 0., 1.]] * len(goals))
        commands[3, 0] = 0.
        vel = np.array([[0., 0.25, 0.], [-1., 0., 0.], [0., -0.25, 0.],
                        [0., 0.5, 0.], [0., 0.5, 0.], [0., 0.5, 0.]])
        failed = np.array([False] * 5 + [True])
        z = np.zeros(len(goals))
        args = (z, z, failed, .01, commands, vel)
        extra = reward(*args, tilt_rad=z, goal_vector_xy=goals) - posture_reward(*args, tilt_rad=z)
        np.testing.assert_allclose(extra, [.01, .02, -.01, 0, 0, 0])

    def test_body_commands_at_spawn_while_turning_and_at_goal(self):
        env = ExperimentEnv(4, reward, body_forward_speed=.5)
        state = env.init_state()
        np.testing.assert_allclose(state.obs[:, 45:48] / env.commands_scale, [[.5, 0, 0]] * 4)
        pose = state.data.dof_pos.copy()
        target = state.info["pose_commands"][:, :2]
        pose[:, 3:5] = target - [[0, 2], [0, 2], [0, 2], [0, .1]]
        pose[:, 6:10] = Quaternion.from_euler(0., 0., np.array([np.pi/2, 0., np.pi, 0.]))
        state.data.set_dof_pos(pose, env.model)
        env.model.forward_kinematic(state.data)
        env.update_state(state)
        np.testing.assert_allclose(state.obs[:, 45:48] / env.commands_scale,
                                   [[.5, 0, 0], [.5, 0, 1], [.5, 0, -1], [0, 0, 0]], atol=1e-6)
