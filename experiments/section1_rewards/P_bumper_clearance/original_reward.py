"""Reward adaptation for the original START-only course."""
import numpy as np

from F_posture.reward import posture_weight
from P_bumper_clearance.environment import BumperEnv


WEIGHTS = {
    "tracking_goal_vel": 2.0,
    "forward_progress": 1.0,
    "tracking_yaw": 0.5,
    "feet_air_time": 1.0,
    "lin_vel_z": -0.10,
    "ang_vel_xy": -0.05,
    "orientation": -1.0,
    "torques": -1e-5,
    "dof_vel": -1e-4,
    "dof_acc": -5e-8,
    "action_rate": -0.00075,
    "dof_pos_limits": -0.15,
    "hip_pos": -0.05,
    "termination": -10.0,
    "lateral_velocity": -0.5,
    "yaw_rate_error": -0.10,
    "stable_stop": 1.0,
}
SOFT_RANGE_FRACTION = 0.95
AIR_MIN_S, AIR_MAX_S, MIN_FOOT_ADVANCE_M = 0.08, 0.28, 0.035
PROGRESS_MAX_MPS = 1.0
DOF_VEL_DIAGNOSTIC_RAD_S = 30.0
EXTREME_PLANAR_SPEED_MPS = 10_000.0
TERMINATION_DETAILS = ("tilt_exceeded", "base_collision", "extreme_speed", "nonfinite_state",
                       "tilt_only_in_rough", "body_tilt_deg", "supporting_feet", "planar_speed_mps")
NAVIGATION_TERMS = ("forward_progress", "tracking_goal_vel", "tracking_yaw")


def goal_direction(goal_vector_xy):
    distance = np.linalg.norm(goal_vector_xy, axis=1, keepdims=True)
    return goal_vector_xy / np.maximum(distance, 1e-6)


def swing_landing_bonus(air_s, advance_m, touching, had_support):
    """Pay once at touchdown, with zero value for short taps and prolonged flight."""
    duration_score = np.maximum(np.minimum(air_s - AIR_MIN_S, AIR_MAX_S - air_s), 0.)
    return (duration_score * (advance_m >= MIN_FOOT_ADVANCE_M) * touching * had_support).sum(axis=1)


def excess_squared(value, deadband, cap):
    return np.square(np.clip(np.abs(value) - deadband, 0., cap))


def reward_components(progress, stable, failed, dt, command, velocity, *, goal_vector_xy, tilt_rad,
                      heading, body_z_velocity, gyro_xy, ground_support, landing_bonus, torque,
                      joint_velocity, joint_acceleration, action_delta, soft_limit_excess, hip_offset,
                      track_speed_target=False):
    goal = goal_direction(goal_vector_xy)
    forward = np.column_stack((np.cos(heading), np.sin(heading)))
    side = np.column_stack((-forward[:, 1], forward[:, 0]))
    world_v = velocity[:, :2]
    goal_speed = (world_v * goal).sum(axis=1)
    forward_speed = (world_v * forward).sum(axis=1)
    lateral_speed = (world_v * side).sum(axis=1)
    cosine = np.clip((forward * goal).sum(axis=1), -1., 1.)
    moving = (command[:, 0] > 0.1) & ~failed
    support = moving & ground_support
    forward_gate = np.maximum(cosine, 0.) * posture_weight(np.rad2deg(tilt_rad)) * support
    speed_ratio = np.clip(np.minimum(goal_speed, forward_speed) / np.maximum(command[:, 0], 0.1), -1., 1.)
    positive_speed = np.maximum(speed_ratio, 0.)
    progress_cap = PROGRESS_MAX_MPS
    if track_speed_target:
        target_speed = np.maximum(command[:, 0], 0.1)
        speed_error = np.maximum(np.abs(goal_speed - target_speed), np.abs(forward_speed - target_speed))
        positive_speed = np.maximum(1. - speed_error / target_speed, 0.)
        progress_cap = target_speed
    earned_speed = positive_speed * forward_gate
    signed_progress = np.clip(progress, -dt * PROGRESS_MAX_MPS, dt * progress_cap)
    positive_progress = np.maximum(signed_progress, 0.) * forward_gate * (speed_ratio > 0.)
    terms = {
        "tracking_goal_vel": dt * (earned_speed + np.minimum(speed_ratio, 0.) * moving),
        "forward_progress": positive_progress + np.minimum(signed_progress, 0.),
        "tracking_yaw": dt * np.exp(-np.arccos(cosine)) * earned_speed,
        "feet_air_time": landing_bonus * earned_speed,
        "lin_vel_z": dt * excess_squared(body_z_velocity, 0.10, 2.),
        "ang_vel_xy": dt * np.square(np.clip(gyro_xy, -10., 10.)).sum(axis=1),
        "orientation": dt * np.square(np.sin(tilt_rad)),
        "torques": dt * np.square(torque).sum(axis=1),
        "dof_vel": dt * np.square(np.clip(joint_velocity, -50., 50.)).sum(axis=1),
        "dof_acc": dt * np.square(np.clip(joint_acceleration, -2500., 2500.)).sum(axis=1),
        "action_rate": dt * excess_squared(action_delta, 0.10, 2.).sum(axis=1),
        "dof_pos_limits": dt * soft_limit_excess.sum(axis=1),
        "hip_pos": dt * np.square(hip_offset).sum(axis=1) * np.maximum(0.8 - np.abs(command[:, 1]), 0.),
        "termination": failed,
        "lateral_velocity": dt * excess_squared(lateral_speed - command[:, 1], 0.07, 2.),
        "yaw_rate_error": dt * excess_squared(velocity[:, 2] - command[:, 2], 0.15, 4.),
        "stable_stop": dt * stable,
    }
    return {key: np.asarray(WEIGHTS[key] * value, dtype=np.float32) for key, value in terms.items()}


class OriginalCourseRewardEnv(BumperEnv):
    """Use Q's observations and contacts with the START-only reward."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        names = self.model.actuator_names
        limits = self.model.joint_limits[:, [self.model.get_joint(name).index for name in names]].T
        if limits.shape != (len(names), 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
            raise ValueError("The actuated joints must have valid physical ranges")
        margin = (limits[:, 1] - limits[:, 0]) * ((1. - SOFT_RANGE_FRACTION) / 2.)
        self.soft_low, self.soft_high = limits[:, 0] + margin, limits[:, 1] - margin
        self.hips = [i for i, name in enumerate(names) if "_hip_joint" in name]
        rough = self.model.get_geom("C_V_Adixing_Plane")
        bounds = rough.hfield.bound.reshape(2, 3)
        self.rough_xy_bounds = bounds[:, :2] + rough.local_pose[:2]
        self.reward_audit = None

    def init_state(self):
        if self.reward_audit is not None:
            self.reward_audit.reset_episodes()
        return super().init_state()

    def _foot_xy(self, data):
        return np.stack([foot.get_pose(data)[:, :2] for foot in self.feet], axis=1)

    def reset(self, data, done=None):
        obs, info = super().reset(data, done)
        info["foot_stance_xy"] = self._foot_xy(data)
        info["foot_air_s"] = np.zeros((data.shape[0], len(self.feet)), dtype=np.float32)
        info["foot_air_supported"] = np.ones_like(info["foot_air_s"], dtype=bool)
        return obs, info

    def apply_action(self, actions, state):
        if not np.isfinite(actions).all():
            raise FloatingPointError("Non-finite policy action on the original course")
        self.raw_actions = actions
        self._before_xyz = self._body.get_pose(state.data)[:, :3].copy()
        if self.record_replays:
            self._before_dof = state.data.dof_pos.copy()
        return super().apply_action(actions, state)

    def update_state(self, state):
        data = state.data
        linear = self.model.get_sensor_value(self.cfg.sensor.base_linvel, data)
        gyro = self.model.get_sensor_value(self.cfg.sensor.base_gyro, data)
        self._planar_speed = np.hypot(linear[:, 0].astype(np.float64), linear[:, 1])
        self._numerical_failure = np.zeros(self.num_envs, dtype=bool)
        for signals in (data.dof_pos, data.dof_vel, linear, gyro, data.actuator_ctrls):
            self._numerical_failure |= ~np.isfinite(signals).all(axis=1)
        self._extreme_speed = (self._planar_speed > EXTREME_PLANAR_SPEED_MPS) & ~self._numerical_failure
        self._bad_state = self._numerical_failure | self._extreme_speed
        if self._numerical_failure.any():
            # Repair the corrupt rows before contact, pose, and reward computations.
            # NpEnv then performs its normal episode reset and history refill.
            self._reset_physics(data[self._numerical_failure])

        state = super().update_state(state)
        last = self.last_step
        if self._bad_state.any():
            last["xyz"][self._bad_state] = self._before_xyz[self._bad_state]
            last["ramp"][self._bad_state] = False  # An invalid transition establishes no new progress.
            if self.record_replays:
                last["dof_pos"][self._bad_state] = self._before_dof[self._bad_state]
        tilt_only = last["tilted"] & ~(last["base_collision"] | last["outside"] | self._bad_state)
        rough_low, rough_high = self.rough_xy_bounds
        on_rough = ((last["xyz"][:, :2] >= rough_low) & (last["xyz"][:, :2] <= rough_high)).all(axis=1)
        last["termination_details"] = dict(tilt_exceeded=last["tilted"] & ~self._numerical_failure,
            base_collision=last["base_collision"] & ~self._numerical_failure, extreme_speed=self._extreme_speed,
            nonfinite_state=self._numerical_failure, tilt_only_in_rough=tilt_only & on_rough,
            body_tilt_deg=np.where(self._numerical_failure, np.nan, self._tilt_deg),
            supporting_feet=np.where(self._numerical_failure, np.nan, self._support_count),
            planar_speed_mps=np.where(self._numerical_failure, np.nan, self._planar_speed))
        return state

    def _additional_failure(self):
        return self._bad_state

    def _step_reward(self, state, progress, stable, failed, command, velocity, reward_inputs):
        data, info, dt = state.data, state.info, self.cfg.ctrl_dt
        contacts = self._physics_foot_contacts(data)
        self._reward_foot_contacts = contacts
        support = contacts.any(axis=1)
        self._support_count = contacts.sum(axis=1)
        self._tilt_deg = np.rad2deg(reward_inputs["tilt_rad"])
        foot_xy = self._foot_xy(data)
        goal = reward_inputs["goal_vector_xy"]
        advance = np.einsum("nfc,nc->nf", foot_xy - info["foot_stance_xy"], goal_direction(goal))
        landing = swing_landing_bonus(info["foot_air_s"], advance, contacts, info["foot_air_supported"])
        info["foot_stance_xy"][contacts] = foot_xy[contacts]
        info["foot_air_s"] = np.where(contacts, 0., info["foot_air_s"] + dt)
        info["foot_air_supported"] = contacts | (info["foot_air_supported"] & support[:, None])

        joint_pos = self.get_dof_pos(data)
        joint_vel = self.get_dof_vel(data)
        torque = data.actuator_ctrls
        excess = np.maximum(self.soft_low - joint_pos, 0.) + np.maximum(joint_pos - self.soft_high, 0.)
        executed = info["current_actions"]
        self.reward_terms = self.reward_fn(progress, stable, failed, dt, command, velocity,
            goal_vector_xy=goal, tilt_rad=reward_inputs["tilt_rad"],
            heading=self._get_heading_from_quat(self._body.get_pose(data)[:, 3:7]),
            body_z_velocity=self.model.get_sensor_value(self.cfg.sensor.base_linvel, data)[:, 2],
            gyro_xy=reward_inputs["gyro_xy"], ground_support=support, landing_bonus=landing, torque=torque,
            joint_velocity=joint_vel, joint_acceleration=(joint_vel - info["last_dof_vel"]) / dt,
            action_delta=executed - info["last_actions"], soft_limit_excess=excess,
            hip_offset=(joint_pos - self.default_angles)[:, self.hips])
        if self._bad_state.any():
            for name, values in self.reward_terms.items():
                if name != "termination":
                    values[self._bad_state] = 0.
        total = np.sum(list(self.reward_terms.values()), axis=0)
        if not np.isfinite(total).all():
            raise FloatingPointError("Non-finite weighted reward on the original course")
        if self.reward_audit is not None:
            self.reward_audit.observe_control(self.raw_actions, executed, torque, joint_vel,
                                              self.PD_TORQUE_LIMITS_NM, self.cfg.control_config.action_scale)
        return total

    def _apply_clearance_cost(self, state, cost):
        if self._bad_state.any():
            cost[self._bad_state] = 0.
        super()._apply_clearance_cost(state, cost)
        self.reward_terms["bumper_clearance"] = -cost

    def _update_truncate(self):
        super()._update_truncate()
        # SKRL bootstraps timeouts. A real terminal event takes precedence.
        self.state.truncated &= ~self.state.terminated

    def step(self, actions):
        state = super().step(actions)
        if self.reward_audit is not None:
            self.reward_audit.record(self.reward_terms, state.reward, state.done, self.last_step)
        return state
