"""Physically validated reset poses for rough terrain and upper-ramp training."""
import motrixsim as mtx
import numpy as np
from scipy.ndimage import map_coordinates, maximum_filter

from motrix_envs.math.quaternion import Quaternion
from P_bumper_clearance.environment import BumperEnv


ROUGH_Y = (0.0, 0.7)  # The rough patch starts at world Y=-1.5 m.
TOP_OFFSETS = (0.5, 1.0)
YAW_NOISE_DEG = 10
FOOT_CLEARANCE = 0.008
BANK_SIZE = 768
VALIDATION_STEPS = 8
SPAWN_COUNTS = {256: (102, 102, 52), 512: (205, 205, 102)}


class SpawnTerrain:
    """Compute an upper bound on the support height beneath each foot sphere."""

    def __init__(self, env, data):
        geom = env.model.get_geom("C_V_Adixing_Plane")
        field = geom.hfield
        self.origin = geom.get_pose(data)[0, :3]
        self.bounds = field.bound
        self.radii = np.array([foot.size[0] for foot in env.feet])
        height = field.height_matrix
        self.dx = (self.bounds[3] - self.bounds[0]) / (height.shape[1] - 1)
        self.dy = (self.bounds[4] - self.bounds[1]) / (height.shape[0] - 1)
        # One extra cell covers interpolation at the edge of a foot's footprint.
        radius_x = int(np.ceil(self.radii.max() / self.dx)) + 1
        radius_y = int(np.ceil(self.radii.max() / self.dy)) + 1
        self.rough_upper = maximum_filter(height, size=(2 * radius_y + 1, 2 * radius_x + 1))
        self.boxes = []
        for name in ("C_ramp_surface", "C_finish_platform"):
            support = env.model.get_geom(name)
            pose = support.get_pose(data)[0]
            normal = Quaternion.rotate_vector(pose[None, 3:], np.array([0., 0., 1.]))[0]
            self.boxes.append((support.size, pose, normal))

    def foot_heights(self, feet):
        x, y = np.moveaxis(feet[..., :2], -1, 0)
        cols = (x - self.origin[0] - self.bounds[0]) / self.dx
        rows = (self.origin[1] + self.bounds[4] - y) / self.dy
        rough = map_coordinates(self.rough_upper, [rows, cols], order=1, mode="constant", cval=0.0)
        ground = np.maximum(0.0, rough + self.origin[2])
        xy = feet[..., :2]
        for size, pose, normal in self.boxes:
            horizontal = xy - pose[:2]
            z = pose[2] + (size[2] - horizontal @ normal[:2]) / normal[2]
            relative = np.concatenate((horizontal, (z - pose[2])[..., None]), axis=-1).reshape(-1, 3)
            inverse = np.broadcast_to(pose[3:], (len(relative), 4))
            local_xy = Quaternion.rotate_inverse(inverse, relative)[:, :2].reshape(*x.shape, 2)
            within = (np.abs(local_xy) <= size[:2] + self.radii[:, None] / normal[2]).all(axis=-1)
            upper = z + self.radii * np.linalg.norm(normal[:2]) / normal[2]
            ground = np.maximum(ground, np.where(within, upper, 0.0))
        return ground


class SegmentedBumperEnv(BumperEnv):
    """Preserve each training row's reset region across partial episode resets."""

    def __init__(self, *args, bank_seed=421, **kwargs):
        super().__init__(*args, **kwargs)
        self.spawn_counts = SPAWN_COUNTS[self.num_envs]
        self.regions = np.repeat(("start", "rough", "top"), self.spawn_counts)
        self.spawn_poses = {}
        self.spawn_validation = {}
        rng = np.random.default_rng(bank_seed)
        data = mtx.SceneData(self.model, batch=[BANK_SIZE])
        self._place(data, np.tile(self._init_dof_pos, (BANK_SIZE, 1)))
        self.spawn_surface = SpawnTerrain(self, data)
        platform_edge = self.platform.get_pose(data)[0, 1] - self.platform.size[1]
        self.top_y = (platform_edge - TOP_OFFSETS[1], platform_edge - TOP_OFFSETS[0])
        for region, bounds in (("rough", ROUGH_Y), ("top", self.top_y)):
            self.spawn_poses[region] = self._validated_bank(data, rng, region, bounds)

    def _place(self, data, poses):
        data.reset(self.model)
        data.set_dof_pos(poses, self.model)
        self.model.forward_kinematic(data)

    def foot_clearance(self, data):
        feet = np.stack([foot.get_pose(data)[:, :3] for foot in self.feet], axis=1)
        return feet[..., 2] - self.spawn_surface.radii - self.spawn_surface.foot_heights(feet)

    def _validated_bank(self, data, rng, region, bounds, *, min_support=0, validation_steps=VALIDATION_STEPS):
        poses = np.tile(self._init_dof_pos, (BANK_SIZE, 1))
        poses[:, 3] = rng.uniform(-0.5, 0.5, BANK_SIZE)
        poses[:, 4] = rng.uniform(*bounds, BANK_SIZE)
        poses[:, 5] = 0
        delta = self.cfg.finish_xy - poses[:, 3:5]
        yaw = np.arctan2(delta[:, 1], delta[:, 0])
        if region == "rough":
            yaw += np.deg2rad(rng.uniform(-YAW_NOISE_DEG, YAW_NOISE_DEG, BANK_SIZE))
        pitch = -np.deg2rad(15) if region == "top" else 0
        poses[:, 6:10] = Quaternion.from_euler(0, pitch, yaw)
        self._place(data, poses)
        poses[:, 5] = FOOT_CLEARANCE - self.foot_clearance(data).min(axis=1)
        self._place(data, poses)
        gaps = self.foot_clearance(data).min(axis=1)
        valid = gaps >= FOOT_CLEARANCE - 1e-5
        zeros = np.zeros((BANK_SIZE, 12), dtype=np.float32)
        for _ in range(validation_steps):
            data.actuator_ctrls = self._compute_torques(zeros, data)
            for _ in range(self.cfg.sim_substeps):
                self.model.step(data)
            for sensor in ("base_floor_contact", "base_rough_contact", "base_wall_contact"):
                valid &= np.linalg.norm(self.model.get_sensor_value(sensor, data), axis=1) <= 0.01
            gravity = self._compute_projected_gravity(self._body.get_pose(data)[:, 3:7])
            valid &= gravity[:, 2] < -0.5
        if min_support:
            valid &= self._physics_foot_contacts(data).sum(axis=1) >= min_support
        if valid.sum() < BANK_SIZE // 4:
            raise RuntimeError(f"Insufficient safe {region} reset poses: {valid.sum()} of {BANK_SIZE}")
        self.spawn_validation[region] = dict(candidates=BANK_SIZE, accepted=int(valid.sum()),
                                             minimum_clearance_m=float(gaps[valid].min()),
                                             validated_control_steps=validation_steps)
        return poses[valid].copy()

    def _reset_physics(self, data):
        super()._reset_physics(data)
        regions = self.regions if data.shape[0] == self.num_envs else self.regions[self.state.done]
        for region, bank in self.spawn_poses.items():
            selected = regions == region
            if selected.any():
                self._place(data[selected], bank[np.random.randint(len(bank), size=selected.sum())])
