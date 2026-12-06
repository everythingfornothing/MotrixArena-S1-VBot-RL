"""332-dim body-frame 3D foot contact-force observations and self-contained evaluation pose banks for R."""
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from K_foot_contacts.curriculum import read
from K_foot_contacts.environment import FOOT_NAMES
from N_observation_history.environment import LAGS
from motrix_envs.math.quaternion import Quaternion
from motrix_rl.skrl.torch.wrap_np import SkrlNpWrapper


EVAL_SEEDS = (2026, 2027, 2028, 2029)
FRESH_START_X_OFFSETS_M = (-0.1, 0.1)
FRESH_START_Y_OFFSETS_M = (-0.1, 0.1)
FRESH_MODEL = dict(
    policy_hidden_layer_sizes=(512, 256, 128),
    value_hidden_layer_sizes=(512, 256, 128),
    activation="ELU",
    share_policy_value_features=False,
)
Q_CLEARANCE_THRESHOLD_M = 0.035

OLD_DIM = 71 * len(LAGS)
FORCE_SIZE = 3 * len(FOOT_NAMES)
FORCE_DIM = FORCE_SIZE * len(LAGS)
FORCE_SCALE_N = 100.0
FORCE_SAMPLES = 4
FORCE_NAMES = tuple(f"{name}_foot_force_r2" for name in FOOT_NAMES)
SENSORS = tuple((f"{foot}_contact_force_basis_r3", foot, "force normal tangent") for foot in FOOT_NAMES)
ROUGH_SEED = 90714
EVAL_BANK_DIR = Path(__file__).resolve().parent / "eval_banks"


class FootForceWrapper(SkrlNpWrapper):
    """Preserve the 284-dim four-frame observation and append 48-dim body-frame 3D foot contact forces."""

    def __init__(self, env):
        super().__init__(env)
        self.history = np.zeros((max(LAGS) + 1, env.num_envs, FORCE_SIZE), dtype=np.float32)
        self.cursor = 0
        old = env.observation_space
        if old.shape != (OLD_DIM,):
            raise ValueError(f"Expected {OLD_DIM} base observations, got {old.shape}")
        self.space = gym.spaces.Box(
            np.r_[old.low, np.full(FORCE_DIM, -np.inf, dtype=np.float32)],
            np.r_[old.high, np.full(FORCE_DIM, np.inf, dtype=np.float32)],
            dtype=np.float32,
        )

    @property
    def observation_space(self):
        return self.space

    def _forces(self):
        env = self._env
        data = env.state.data
        readings = np.stack(
            [env.model.get_sensor_value(name, data).reshape(-1, FORCE_SAMPLES, 9) for name, _, _ in SENSORS],
            axis=1,
        )
        force, normal, tangent = np.split(readings, 3, axis=-1)
        bitangent = np.cross(normal, tangent)
        world = (force[..., :1] * normal + force[..., 1:2] * tangent + force[..., 2:] * bitangent).sum(axis=2)
        quat = env._body.get_pose(data)[:, 3:7]
        local = Quaternion.rotate_inverse(np.repeat(quat, len(FOOT_NAMES), axis=0), world.reshape(-1, 3))
        local = np.nan_to_num(local.reshape(env.num_envs, FORCE_SIZE), nan=0.0, posinf=0.0, neginf=0.0)
        return local / FORCE_SCALE_N

    def _append(self, obs):
        lagged = self.history[(self.cursor - np.asarray(LAGS)) % len(self.history)]
        additional = torch.as_tensor(
            lagged.transpose(1, 0, 2).reshape(-1, FORCE_DIM).copy(),
            dtype=obs.dtype,
            device=obs.device,
        )
        return torch.cat((obs, additional), dim=1)

    def reset(self):
        obs, info = super().reset()
        self.cursor = 0
        self.history.fill(0)
        return self._append(obs), info

    def step(self, actions):
        obs, reward, terminated, truncated, info = super().step(actions)
        self.cursor = (self.cursor + 1) % len(self.history)
        self.history[self.cursor] = self._forces()
        done = self._env.state.done
        if done.any():
            self.history[:, done] = 0.0
        return self._append(obs), reward, terminated, truncated, info


def state_matches(actual, expected):
    if torch.is_tensor(expected):
        return torch.equal(actual.detach().cpu(), expected)
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(state_matches(actual[k], v) for k, v in expected.items())
    if isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(state_matches(a, b) for a, b in zip(actual, expected, strict=True))
    return actual == expected


def load_eval_banks():
    """Load the paired START (64), rough (64), and top (64) evaluation pose banks."""
    start = {seed: read(EVAL_BANK_DIR / f"Q100_start_{seed}.json") for seed in EVAL_SEEDS}
    all_fixed = np.asarray(read(EVAL_BANK_DIR / "heldout_starts.json")["rough_then_top"], dtype=np.float32)
    if sum(map(len, start.values())) != 64 or all_fixed.shape != (128, 7):
        raise RuntimeError("Unexpected evaluation pose bank layout in R/eval_banks")
    return start, all_fixed[:64], all_fixed[64:]


def validate_start_spawns(env):
    state = env.init_state()
    poses = env._body.get_pose(state.data)
    feet = np.stack([foot.get_pose(state.data)[:, :3] for foot in env.feet], axis=1)
    radii = np.array([foot.size[0] for foot in env.feet])
    floor_center = env.start_floor.get_pose(state.data)[:, :3]
    feet_margin = env.start_floor.size[:2] - np.abs(feet[:, :, :2] - floor_center[:, None, :2])
    gaps = feet[:, :, 2] - radii - (floor_center[:, 2] + env.start_floor.size[2])[:, None]
    if np.any(feet_margin < radii[None, :, None]) or np.any(np.abs(gaps) > 1e-5):
        raise RuntimeError("START reset placed a foot off the platform or away from its top surface")
    heading = env._get_heading_from_quat(poses[:, 3:7])
    heading_from_forward = np.abs(np.rad2deg(heading - np.pi / 2))
    actions = np.zeros((env.num_envs, env.action_space.shape[0]), dtype=np.float32)
    for _ in range(2):
        state = env.step(actions)
        if state.done.any() or not state.obs[:, 67:71].all():
            raise RuntimeError("A START reset did not keep all four feet supported during the first two PD steps")
    return dict(
        num_envs=env.num_envs,
        min_foot_gap_m=float(gaps.min()),
        max_foot_gap_m=float(gaps.max()),
        max_heading_deviation_deg=float(heading_from_forward.max()),
        validated_control_steps=2,
    )
