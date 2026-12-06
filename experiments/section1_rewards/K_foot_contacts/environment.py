"""Append four physical foot-to-course contacts to the existing J observation."""
import gymnasium as gym
import numpy as np

from environment import ExperimentEnv


FOOT_NAMES = ("FR", "FL", "RR", "RL")
SUPPORT_NAMES = ("C_start_floor", "C_rough_underlay", "C_V_Adixing_Plane",
                 "C_ramp_approach", "C_ramp_surface", "C_finish_platform")


class FootContactEnv(ExperimentEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.feet = [self.model.get_geom(name) for name in FOOT_NAMES]
        self.start_floor = self.model.get_geom("C_start_floor")
        surfaces = [self.model.get_geom(name).index for name in SUPPORT_NAMES]
        self.ground_pairs = np.array([(foot.index, surface) for foot in self.feet for surface in surfaces],
                                     dtype=np.uint32)
        original = self.observation_space
        self._observation_space = gym.spaces.Box(np.r_[original.low, np.zeros(4)].astype(np.float32),
                                                 np.r_[original.high, np.ones(4)].astype(np.float32))

    def reset(self, data, done=None):
        obs, info = super().reset(data, done)
        return np.column_stack((obs, self._reset_foot_contacts(data))), info

    def _reset_foot_contacts(self, data):
        # Reset clears the contact cache. START is a horizontal box; use sphere-to-box
        # distance at the new pose without taking a physics step or carrying over a fall.
        center = self.start_floor.get_pose(data)[:, :3]
        contacts = []
        for foot in self.feet:
            offset = np.abs(foot.get_pose(data)[:, :3] - center) - self.start_floor.size
            distance = np.linalg.norm(np.maximum(offset, 0.0), axis=1)
            contacts.append(distance <= foot.size[0] + 1e-6)
        return np.column_stack(contacts)

    def _physics_foot_contacts(self, data):
        pairs = self.model.get_contact_query(data).is_colliding(self.ground_pairs)
        return pairs.reshape(data.shape[0], len(FOOT_NAMES), len(SUPPORT_NAMES)).any(axis=2)

    def update_state(self, state):
        state = super().update_state(state)
        state.obs = np.column_stack((state.obs, self._physics_foot_contacts(state.data)))
        return state
