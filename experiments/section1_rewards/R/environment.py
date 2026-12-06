"""Experiment R environment: per-joint action clip (+/-0.25 rad hip, +/-0.50 rad thigh/calf)."""
import gymnasium as gym
import motrixsim as mtx
import numpy as np

from environment import ExperimentEnv
from P_bumper_clearance.original_reward import OriginalCourseRewardEnv, goal_direction, swing_landing_bonus
from R.reward import (
    ADDITIONAL_TERMS,
    R_WEIGHTS,
    STOP_ADDITIONAL_TERMS,
    gait_patterns,
    platform_stop_terms,
    r_reward_components,
    swing_clearance_score,
)
from P_bumper_clearance.reward_audit import TERMS
from P_bumper_clearance.segmented_environment import BANK_SIZE, TOP_OFFSETS, SegmentedBumperEnv, SpawnTerrain


FORWARD_MPS = 0.5
YAW_LIMIT_RAD_S = 0.4
FINISH_OFFSET_M = 0.30
HIP_ACTION_CLIP = 1.0    # +/-0.25 rad with action_scale=0.25
LEG_ACTION_CLIP = 2.0    # +/-0.50 rad with action_scale=0.25
ACTION_FILTER_ALPHA = 0.4
R_REWARD_NAMES = (*TERMS, *ADDITIONAL_TERMS)


class REnv(OriginalCourseRewardEnv):
    """Fresh R environment with per-joint action limits and gait/clearance rewards."""

    def __init__(self, *args, fixed_starts=None, hip_clip=HIP_ACTION_CLIP, leg_clip=LEG_ACTION_CLIP,
                 filter_alpha=ACTION_FILTER_ALPHA, **kwargs):
        kwargs["body_forward_speed"] = FORWARD_MPS
        super().__init__(*args, stop_at_goal=False, max_command_yaw_rate=YAW_LIMIT_RAD_S, **kwargs)
        self.fixed_starts = fixed_starts
        names = list(self.model.actuator_names)
        self.hips = [i for i, name in enumerate(names) if "_hip_joint" in name]
        self.legs = [i for i, name in enumerate(names) if "_hip_joint" not in name]
        clip_vec = np.array(
            [hip_clip if "_hip_joint" in name else leg_clip for name in names],
            dtype=np.float32,
        )
        self.action_clip = clip_vec
        self._action_space = gym.spaces.Box(low=-clip_vec, high=clip_vec, dtype=np.float32)
        self.action_filter_alpha = float(filter_alpha)
        self.foot_radii = np.array([foot.size[0] for foot in self.feet], dtype=np.float32)

    def _reset_physics(self, data):
        super()._reset_physics(data)
        if self.fixed_starts is not None and data.shape[0] == self.num_envs:
            poses = data.dof_pos.copy()
            poses[:, 3:10] = self.fixed_starts
            data.set_dof_pos(poses, self.model)
            self.model.forward_kinematic(data)

    def _platform_result(self, state, pose, center, linear, gyro, gravity, failed):
        relative = pose[:, :3] - center
        finished = (
            (relative[:, 1] >= -FINISH_OFFSET_M)
            & (np.abs(relative[:, :2]) <= self.platform.size[:2]).all(axis=1)
            & (relative[:, 2] > self.platform.size[2] + 0.12)
            & ~failed
        )
        if finished.any():
            contacts = self.model.get_contact_query(state.data[finished]).is_colliding(self.foot_pairs)
            finished[finished] = contacts.any(axis=1)
        return np.zeros_like(finished), finished

    def _foot_bottom_z(self, data):
        feet_z = np.stack([foot.get_pose(data)[:, 2] for foot in self.feet], axis=1)
        return feet_z - self.foot_radii[None, :]

    def _step_reward(self, state, progress, stable, failed, command, velocity, reward_inputs):
        data, info, dt = state.data, state.info, self.cfg.ctrl_dt
        contacts = self._physics_foot_contacts(data)
        self._reward_foot_contacts = contacts
        support = contacts.any(axis=1)
        self._support_count = contacts.sum(axis=1)
        self._tilt_deg = np.rad2deg(reward_inputs["tilt_rad"])

        foot_xy = self._foot_xy(data)
        foot_bottom_z = self._foot_bottom_z(data)
        body_pose = self._body.get_pose(data)
        body_z = body_pose[:, 2]

        goal = reward_inputs["goal_vector_xy"]
        advance = np.einsum("nfc,nc->nf", foot_xy - info["foot_stance_xy"], goal_direction(goal))
        landing = swing_landing_bonus(info["foot_air_s"], advance, contacts, info["foot_air_supported"])
        info["foot_stance_xy"][contacts] = foot_xy[contacts]
        info["foot_air_s"] = np.where(contacts, 0.0, info["foot_air_s"] + dt)
        info["foot_air_supported"] = contacts | (info["foot_air_supported"] & support[:, None])

        joint_pos = self.get_dof_pos(data)
        joint_vel = self.get_dof_vel(data)
        torque = data.actuator_ctrls
        excess = np.maximum(self.soft_low - joint_pos, 0.0) + np.maximum(joint_pos - self.soft_high, 0.0)
        executed = info["current_actions"]
        joint_offset = joint_pos - self.default_angles

        self.reward_terms = self.reward_fn(
            progress,
            stable,
            failed,
            dt,
            command,
            velocity,
            goal_vector_xy=goal,
            tilt_rad=reward_inputs["tilt_rad"],
            heading=self._get_heading_from_quat(body_pose[:, 3:7]),
            body_z_velocity=self.model.get_sensor_value(self.cfg.sensor.base_linvel, data)[:, 2],
            gyro_xy=reward_inputs["gyro_xy"],
            ground_support=support,
            landing_bonus=landing,
            torque=torque,
            joint_velocity=joint_vel,
            joint_acceleration=(joint_vel - info["last_dof_vel"]) / dt,
            action_delta=executed - info["last_actions"],
            soft_limit_excess=excess,
            hip_offset=joint_offset[:, self.hips],
            leg_offset=joint_offset[:, self.legs],
            foot_contacts=contacts,
            foot_bottom_z=foot_bottom_z,
            body_z=body_z,
        )
        if self._bad_state.any():
            for name, values in self.reward_terms.items():
                if name != "termination":
                    values[self._bad_state] = 0.0
        total = np.sum(list(self.reward_terms.values()), axis=0)
        if not np.isfinite(total).all():
            raise FloatingPointError("Non-finite weighted reward in Experiment R")
        if self.reward_audit is not None:
            self.reward_audit.observe_control(
                self.raw_actions,
                executed,
                torque,
                joint_vel,
                self.PD_TORQUE_LIMITS_NM,
                self.cfg.control_config.action_scale,
            )
        return total


class RDiagnosticEnv(REnv):
    """REnv with lightweight per-step gait, clearance, and clip telemetry for deterministic evaluation."""

    reward_names = R_REWARD_NAMES

    def update_state(self, state):
        state = super().update_state(state)
        data = state.data
        pose = self._body.get_pose(data)
        quat = pose[:, 3:7]
        v = self.model.get_sensor_value(self.cfg.sensor.base_linvel, data)
        yaw = self._get_heading_from_quat(quat)
        heading = np.column_stack((np.cos(yaw), np.sin(yaw)))
        feet = np.stack([foot.get_pose(data)[:, :3] for foot in self.feet], axis=1)
        bottom = feet[..., 2] - self.foot_radii[None, :]
        contacts = state.obs[:, 67:71].astype(bool)
        lift_m, _ = swing_clearance_score(bottom, contacts, pose[:, 2])
        patterns = gait_patterns(contacts)
        torque = data.actuator_ctrls
        self.sample = dict(
            xyz=self.last_step["xyz"],
            speed_forward_mps=(v[:, :2] * heading).sum(axis=1),
            actual_foot_contacts=contacts,
            foot_bottom_world_z_m=bottom,
            foot_swing_lift_m=lift_m,
            gait_diag_2=patterns["diag_2"],
            gait_ipsi_pace=patterns["ipsi_pace"],
            gait_pair_bound=patterns["pair_bound"],
            gait_bad_support=patterns["bad_support"],
            torque_saturated=np.abs(torque) >= self.PD_TORQUE_LIMITS_NM - 1e-5,
            action_clipped=np.abs(self.raw_actions) > self.action_clip[None, :],
        )
        return state


STAGE2_Y_BOUNDS = dict(rough_front=(-1.50, -0.52), rough_bottleneck=(0.10, 0.90))
STAGE2_BANK_SEED = 63119


class RRegionalEnv(REnv):
    """REnv with terrain-validated START + rough-front + rough-bottleneck spawns for any batch size."""

    def __init__(self, *args, spawn_counts=None, y_bounds=None, bank_seed=STAGE2_BANK_SEED, **kwargs):
        super().__init__(*args, **kwargs)
        self.y_bounds = dict(STAGE2_Y_BOUNDS if y_bounds is None else y_bounds)
        expected_keys = ("start", *self.y_bounds.keys())
        if spawn_counts is None:
            raise ValueError("RRegionalEnv requires explicit spawn_counts")
        self.spawn_counts = dict(spawn_counts)
        if (tuple(self.spawn_counts.keys()) != expected_keys
                or any(type(v) is not int or v < 0 for v in self.spawn_counts.values())
                or sum(self.spawn_counts.values()) != self.num_envs):
            raise ValueError(f"Expected spawn_counts keys {expected_keys} summing to {self.num_envs}")
        self.regions = np.repeat(tuple(self.spawn_counts), tuple(self.spawn_counts.values()))
        self._reset_regions = None
        self.spawn_validation = {}
        rng = np.random.default_rng(bank_seed)
        data = mtx.SceneData(self.model, batch=[BANK_SIZE])
        self._place(data, np.tile(self._init_dof_pos, (BANK_SIZE, 1)))
        self.spawn_surface = SpawnTerrain(self, data)
        self.spawn_poses = {
            region: self._validated_bank(data, rng, region, limits, min_support=2, validation_steps=22)
            for region, limits in self.y_bounds.items()
            if self.spawn_counts[region] > 0
        }

    _place = SegmentedBumperEnv._place
    _validated_bank = SegmentedBumperEnv._validated_bank
    foot_clearance = SegmentedBumperEnv.foot_clearance

    def reset(self, data, done=None):
        rows = self.regions if data.shape[0] == self.num_envs else self.regions[self.state.done]
        self._reset_regions = rows
        try:
            return super().reset(data, done)
        finally:
            self._reset_regions = None

    def _reset_physics(self, data):
        super()._reset_physics(data)
        if self._reset_regions is None:
            return
        for region, poses in self.spawn_poses.items():
            selected = self._reset_regions == region
            if selected.any():
                sample = np.random.randint(len(poses), size=selected.sum())
                self._place(data[selected], poses[sample])


def validate_regional_batch(env):
    state = env.init_state()
    xyz = env._body.get_pose(state.data)[:, :3].copy()
    rough = env.regions != "start"
    gaps = env.foot_clearance(state.data[rough]).min(axis=1) if rough.any() else np.empty(0)
    if np.any(gaps < 0.008 - 1e-5):
        raise RuntimeError("A Stage 2 rough spawn pose penetrates the collision geometry")
    if (~rough).any() and not state.obs[~rough, 67:71].all():
        raise RuntimeError("A Stage 2 START pose lacks four-foot support at reset")
    for region, limits in env.y_bounds.items():
        mask = env.regions == region
        if mask.any():
            lo, hi = limits
            if not ((xyz[mask, 1] >= lo) & (xyz[mask, 1] <= hi)).all():
                raise RuntimeError(f"A reset pose is outside {region}")
    for _ in range(2):
        state = env.step(np.zeros((env.num_envs, 12), dtype=np.float32))
        if state.done.any():
            raise RuntimeError("A Stage 2 spawn immediately terminated during the first two PD steps")
    observed = {key: int(np.count_nonzero(env.regions == key)) for key in env.spawn_counts}
    if observed != env.spawn_counts:
        raise RuntimeError("Realized Stage 2 spawn allocation differs from configured counts")
    return dict(
        spawn_counts=observed,
        y_ranges_world_m=env.y_bounds,
        banks=env.spawn_validation,
        batch_minimum_rough_clearance_m=float(gaps.min()) if len(gaps) else None,
        validated_batch_steps=2,
    )


R_STOP_REWARD_NAMES = (*TERMS, *STOP_ADDITIONAL_TERMS)
STAGE3_SPAWN_COUNTS = dict(start=384, rough_front=192, rough_bottleneck=192, top=256)


class RStopEnv(REnv):
    """REnv with stop_at_goal=True, official 1.0s continuous platform-stop rule, and dense stillness shaping."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._cfg.stop_at_goal = True

    def _platform_result(self, state, pose, center, linear, gyro, gravity, failed):
        stable, success = ExperimentEnv._platform_result(self, state, pose, center, linear, gyro, gravity, failed)
        xy = pose[:, :2]
        on_platform = (
            np.all(np.abs(xy - center[:, :2]) <= self.platform.size[:2], axis=1)
            & (pose[:, 2] > center[:, 2] + self.platform.size[2] + 0.12)
            & ~failed
        )
        foot_count = np.zeros(pose.shape[0], dtype=np.int32)
        if np.any(on_platform):
            contacts = self.model.get_contact_query(state.data[on_platform]).is_colliding(self.foot_pairs)
            foot_count[on_platform] = contacts.sum(axis=1)
        self._stop_ctx = dict(
            on_platform=on_platform,
            linear_3d=linear,
            gyro_3d=gyro,
            platform_foot_count=foot_count,
            success=success,
        )
        return stable, success

    def _step_reward(self, state, progress, stable, failed, command, velocity, reward_inputs):
        base = super()._step_reward(state, progress, stable, failed, command, velocity, reward_inputs)
        ctx = self._stop_ctx
        stop_terms = platform_stop_terms(
            self.cfg.ctrl_dt,
            command,
            failed,
            ctx["on_platform"],
            ctx["linear_3d"],
            ctx["gyro_3d"],
            self.get_dof_vel(state.data),
            state.info["current_actions"],
            ctx["platform_foot_count"],
            stable,
            ctx["success"],
        )
        if self._bad_state.any():
            for values in stop_terms.values():
                values[self._bad_state] = 0.0
        self.reward_terms.update(stop_terms)
        return base + np.sum(list(stop_terms.values()), axis=0)


class RStopRegionalEnv(RStopEnv):
    """Stage 3 training env: 100% original 1.0x terrain with START + rough_front + rough_bottleneck + top spawns."""

    def __init__(self, *args, spawn_counts=None, bank_seed=STAGE2_BANK_SEED, **kwargs):
        super().__init__(*args, **kwargs)
        counts = dict(STAGE3_SPAWN_COUNTS if spawn_counts is None else spawn_counts)
        expected = ("start", "rough_front", "rough_bottleneck", "top")
        if (tuple(counts.keys()) != expected
                or any(type(v) is not int or v < 0 for v in counts.values())
                or sum(counts.values()) != self.num_envs):
            raise ValueError(f"Expected Stage 3 spawn_counts keys {expected} summing to {self.num_envs}")
        self.spawn_counts = counts
        self.regions = np.repeat(tuple(counts), tuple(counts.values()))
        self._reset_regions = None
        self.spawn_validation = {}
        rng = np.random.default_rng(bank_seed)
        data = mtx.SceneData(self.model, batch=[BANK_SIZE])
        self._place(data, np.tile(self._init_dof_pos, (BANK_SIZE, 1)))
        self.spawn_surface = SpawnTerrain(self, data)
        platform_edge = float(self.platform.get_pose(data)[0, 1] - self.platform.size[1])
        self.y_bounds = {
            **STAGE2_Y_BOUNDS,
            "top": (platform_edge - TOP_OFFSETS[1], platform_edge - TOP_OFFSETS[0]),
        }
        self.spawn_poses = {
            region: self._validated_bank(data, rng, region, limits, min_support=2, validation_steps=22)
            for region, limits in self.y_bounds.items()
            if counts[region] > 0
        }

    _place = SegmentedBumperEnv._place
    _validated_bank = SegmentedBumperEnv._validated_bank
    foot_clearance = SegmentedBumperEnv.foot_clearance

    def reset(self, data, done=None):
        rows = self.regions if data.shape[0] == self.num_envs else self.regions[self.state.done]
        self._reset_regions = rows
        try:
            return super().reset(data, done)
        finally:
            self._reset_regions = None

    def _reset_physics(self, data):
        super()._reset_physics(data)
        if self._reset_regions is None:
            return
        for region, poses in self.spawn_poses.items():
            selected = self._reset_regions == region
            if selected.any():
                sample = np.random.randint(len(poses), size=selected.sum())
                self._place(data[selected], poses[sample])


class RStopDiagnosticEnv(RStopEnv):
    """Lightweight diagnostic telemetry for Stage 3 1-second stable-stop evaluation."""

    reward_names = R_STOP_REWARD_NAMES

    def update_state(self, state):
        state = super().update_state(state)
        data = state.data
        pose = self._body.get_pose(data)
        quat = pose[:, 3:7]
        v = self.model.get_sensor_value(self.cfg.sensor.base_linvel, data)
        gyro = self.model.get_sensor_value(self.cfg.sensor.base_gyro, data)
        yaw = self._get_heading_from_quat(quat)
        heading = np.column_stack((np.cos(yaw), np.sin(yaw)))
        feet = np.stack([foot.get_pose(data)[:, :3] for foot in self.feet], axis=1)
        bottom = feet[..., 2] - self.foot_radii[None, :]
        contacts = state.obs[:, 67:71].astype(bool)
        lift_m, _ = swing_clearance_score(bottom, contacts, pose[:, 2])
        patterns = gait_patterns(contacts)
        torque = data.actuator_ctrls
        self.sample = dict(
            xyz=self.last_step["xyz"],
            speed_forward_mps=(v[:, :2] * heading).sum(axis=1),
            lin_speed_3d_mps=np.linalg.norm(v, axis=1),
            gyro_norm_rad_s=np.linalg.norm(gyro, axis=1),
            goal_dist_m=state.info["previous_distance"].copy(),
            stable_steps=self.last_step["stable_steps"],
            actual_foot_contacts=contacts,
            foot_bottom_world_z_m=bottom,
            foot_swing_lift_m=lift_m,
            gait_diag_2=patterns["diag_2"],
            gait_ipsi_pace=patterns["ipsi_pace"],
            gait_pair_bound=patterns["pair_bound"],
            gait_bad_support=patterns["bad_support"],
            torque_saturated=np.abs(torque) >= self.PD_TORQUE_LIMITS_NM - 1e-5,
            action_clipped=np.abs(self.raw_actions) > self.action_clip[None, :],
        )
        return state
