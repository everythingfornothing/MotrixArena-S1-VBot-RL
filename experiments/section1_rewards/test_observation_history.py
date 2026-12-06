import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from skrl.utils import set_seed

from H_terrain_curriculum.curriculum import CONFIG, VARIANT
from J_rough_50.reward import gated_speed
from K_foot_contacts.environment import FootContactEnv
from N_observation_history.environment import FootHistoryEnv, LAGS
from N_observation_history.experiment import PARENT, expand_checkpoint
from run import load_for_evaluation


class HistoryTest(unittest.TestCase):
    def test_lags_and_row_reset(self):
        set_seed(42)
        env = FootHistoryEnv(4, gated_speed, body_forward_speed=0.5)
        obs = env.init_state().obs
        initial = obs[:, :71].copy()
        history = [initial]
        episode_start = np.zeros(env.num_envs, dtype=int)
        actions = np.zeros((env.num_envs, 12), dtype=np.float32)
        resets = {4: [1, 3], 9: [0, 2], 17: [1], 24: [0, 3]}
        for step in range(42):
            reset_rows = resets.get(step, [])
            env.state.info["steps"][reset_rows] = env.cfg.max_episode_steps - 1
            state = env.step(actions)
            np.testing.assert_array_equal(np.flatnonzero(state.done), reset_rows)
            episode_start[reset_rows] = step + 1
            history.append(state.obs[:, :71].copy())
            for row, beginning in enumerate(episode_start):
                frames = [history[max(beginning, step + 1 - lag)][row] for lag in LAGS]
                np.testing.assert_array_equal(state.obs[row], np.concatenate(frames))
        self.assertFalse(np.array_equal(history[-1], initial))
        reset = env.init_state().obs
        np.testing.assert_array_equal(reset, np.tile(reset[:, :71], (1, len(LAGS))))
        np.testing.assert_array_equal(env._frames, np.broadcast_to(reset[:, :71], env._frames.shape))

    @torch.no_grad()
    def test_loaded_policy_and_value_match_with_real_history(self):
        with tempfile.TemporaryDirectory() as temp:
            expanded = Path(temp) / "four.pt"
            expand_checkpoint(PARENT, expanded)
            results = []
            for cls, checkpoint in ((FootContactEnv, PARENT), (FootHistoryEnv, expanded)):
                env, wrapped, agent = load_for_evaluation(VARIANT, checkpoint.parent, CONFIG, checkpoint=checkpoint,
                                                         reward_fn=gated_speed, env_cls=cls)
                obs, _ = wrapped.reset()
                # Drive both worlds with identical actions, then compare normalized
                # policy/value predictions when the lagged frames differ.
                for _ in range(18):
                    obs, *_ = wrapped.step(torch.zeros((env.num_envs, 12), device=wrapped.device))
                model = agent.models["policy"]
                inputs = {"states": agent._state_preprocessor(obs)}
                mean, log_std, _ = model.compute(inputs, role="policy")
                value, _ = model.compute(inputs, role="value")
                results.append((obs[:, :71], mean, log_std, value))
            for single, four in zip(*results):
                torch.testing.assert_close(single, four, rtol=1e-5, atol=1e-5)
