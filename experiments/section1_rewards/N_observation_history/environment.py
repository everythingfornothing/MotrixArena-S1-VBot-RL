"""Give the policy the current K observation and three earlier control observations."""
import gymnasium as gym
import numpy as np

from K_foot_contacts.environment import FootContactEnv


LAGS = (0, 5, 10, 15)


class FootHistoryEnv(FootContactEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        frame = self.observation_space
        self._observation_space = gym.spaces.Box(np.tile(frame.low, len(LAGS)), np.tile(frame.high, len(LAGS)))
        self._frames = np.empty((max(LAGS) + 1, self.num_envs, *frame.shape), dtype=np.float32)
        self._cursor = 0

    def reset(self, data, done=None):
        frame, info = super().reset(data, done)
        return np.tile(frame, (1, len(LAGS))), info

    def _reset_done_envs(self):
        done = self.state.done
        super()._reset_done_envs()
        if np.any(done):
            width = self._frames.shape[-1]
            self._frames[:, done] = self.state.obs[done, :width]

    def update_state(self, state):
        # Current frame is first, so the inherited reward reads its usual inputs.
        state = super().update_state(state)
        self._cursor = (self._cursor + 1) % len(self._frames)
        self._frames[self._cursor] = state.obs
        state.obs = np.concatenate([self._frames[(self._cursor - lag) % len(self._frames)] for lag in LAGS], axis=1)
        return state
