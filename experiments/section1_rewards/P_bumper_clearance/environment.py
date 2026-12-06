"""Approximate distance from the front bumper to the physical rough surface."""
from itertools import product

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial.transform import Rotation

from K_foot_contacts.environment import SUPPORT_NAMES
from N_observation_history.environment import FootHistoryEnv


GRID_M = 0.01
COST_PER_SECOND = 0.5


class RoughClearance:
    def __init__(self, model):
        terrain = model.get_geom("C_V_Adixing_Plane")
        self.bumper = model.get_geom("collision_front_dangban_box")
        field = terrain.hfield
        self.bounds = field.bound
        self.offset = terrain.local_pose[:3]
        if not np.allclose(terrain.local_pose[3:], [0, 0, 0, 1]):
            raise ValueError("Expected the unrotated Section 1 heightfield")
        self.flat = self.offset[2] + self.bounds[5] < 0
        if self.flat:
            return
        # Motrix world +Y runs towards decreasing native height-matrix rows.
        # Include the slab beside the rough patch so sampling near an edge is continuous.
        self.origin = np.array([self.bounds[0] - .12, self.bounds[1] - .12, -.02])
        x = np.arange(self.origin[0], self.bounds[3] + .125, GRID_M)
        y = np.arange(self.origin[1], self.bounds[4] + .125, GRID_M)
        z = np.arange(self.origin[2], self.bounds[5] + .225, GRID_M)
        rows = (self.bounds[4] - y) / (self.bounds[4] - self.bounds[1]) * (field.nrow - 1)
        cols = (x - self.bounds[0]) / (self.bounds[3] - self.bounds[0]) * (field.ncol - 1)
        grid = np.meshgrid(rows, cols, indexing="ij")
        surface = map_coordinates(field.height_matrix, grid, order=1, mode="constant", cval=0)
        air = z[None, None, :] > surface[:, :, None] + self.offset[2]
        self.distance = distance_transform_edt(air, sampling=GRID_M).astype(np.float32)
        # Sample all box faces with spacing at most one centimetre.
        axes = [np.linspace(-r, r, int(np.ceil(2 * r / GRID_M)) + 1) for r in self.bumper.size]
        self.local = np.array([p for p in product(*axes) if any(
            v == a[0] or v == a[-1] for v, a in zip(p, axes))])

    def measure(self, data):
        pose = self.bumper.get_pose(data)
        center = pose[:, :3]
        relevant = ((np.abs(center[:, 0] - self.offset[0]) <= self.bounds[3]) &
                    (np.abs(center[:, 1] - self.offset[1]) <= self.bounds[4]))
        gap = np.full(len(pose), 0.20, dtype=np.float32)
        if not self.flat and relevant.any():
            selected = pose[relevant]
            rotation = Rotation.from_quat(selected[:, 3:]).as_matrix()
            points = selected[:, None, :3] + self.local @ rotation.transpose(0, 2, 1)
            ijk = (points - self.origin - [self.offset[0], self.offset[1], 0]) / GRID_M
            values = map_coordinates(self.distance, ijk[..., [1, 0, 2]].transpose(2, 0, 1),
                                     order=1, mode="nearest")
            gap[relevant] = values.min(axis=1)
        return gap, relevant & (not self.flat)


def clearance_cost(gap, threshold, dt):
    return dt * COST_PER_SECOND * np.clip(1.0 - gap / threshold, 0, 1)


class BumperEnv(FootHistoryEnv):
    def __init__(self, *args, threshold=None, trace=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.threshold = threshold
        self.trace = [] if trace else None
        self.clearance = RoughClearance(self.model) if trace or threshold is not None else None
        bumper = self.model.get_geom("collision_front_dangban_box")
        self.bumper_pairs = np.array([(bumper.index, self.model.get_geom(n).index)
                                     for n in SUPPORT_NAMES], dtype=np.uint32)

    def _apply_clearance_cost(self, state, cost):
        state.reward -= cost

    def update_state(self, state):
        state = super().update_state(state)
        if self.clearance is not None:
            gap, rough = self.clearance.measure(state.data)
            if self.threshold is not None:
                self._apply_clearance_cost(state, clearance_cost(gap, self.threshold, self.cfg.ctrl_dt) * rough)
        if self.trace is not None or self.record_replays:
            hit = self.model.get_contact_query(state.data).is_colliding(self.bumper_pairs).any(axis=1)
            self.last_step["bumper_contact"] = hit
        if self.trace is not None:
            gravity = state.obs[:, 6:9]
            # Positive pitch here means that the nose points upwards.
            pitch = np.rad2deg(np.arcsin(np.clip(-gravity[:, 0], -1, 1)))
            self.trace.append(np.column_stack((self.last_step["xyz"][:, :2], gap, rough,
                                              pitch, state.obs[:, 67:71], hit)))
        return state
