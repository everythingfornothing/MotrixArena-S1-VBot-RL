"""Rebalanced reward with diagonal trot guidance, capped foot clearance, and pose stability."""
import numpy as np

from P_bumper_clearance.original_reward import (
    PROGRESS_MAX_MPS,
    excess_squared,
    goal_direction,
)


R_WEIGHTS = {
    # Navigation & progress
    "tracking_goal_vel": 2.0,
    "forward_progress": 1.0,
    "tracking_yaw": 0.5,
    "feet_air_time": 1.0,
    "alive": 0.25,
    # Gait & clearance shaping
    "diagonal_gait": 0.60,
    "bad_gait_sync": -0.60,
    "foot_clearance": 0.80,
    # Rebalanced stability & smoothness regularization
    "lin_vel_z": -0.10,
    "ang_vel_xy": -0.012,
    "orientation": -0.50,
    "torques": -1e-5,
    "dof_vel": -5e-5,
    "dof_acc": -1e-8,
    "action_rate": -0.001,
    "dof_pos_limits": -0.15,
    "hip_pos": -0.12,
    "default_leg_pose": -0.02,
    "termination": -10.0,
    "lateral_velocity": -0.5,
    "yaw_rate_error": -0.10,
    "stable_stop": 0.0,
}

ADDITIONAL_TERMS = (
    "alive",
    "diagonal_gait",
    "bad_gait_sync",
    "foot_clearance",
    "default_leg_pose",
)

STOP_WEIGHTS = {
    "stop_lin_vel": 2.0,
    "stop_ang_vel": 3.0,
    "stop_still_joints": 2.5,
    "stop_four_feet": 1.5,
    "stable_stop": 5.0,
    "stop_success": 15.0,
}

STOP_ADDITIONAL_TERMS = (
    *ADDITIONAL_TERMS,
    "stop_lin_vel",
    "stop_ang_vel",
    "stop_still_joints",
    "stop_four_feet",
    "stop_success",
)


def platform_stop_terms(
    dt,
    command,
    failed,
    on_platform,
    linear_3d,
    gyro_3d,
    joint_velocity,
    executed_actions,
    platform_foot_count,
    stable,
    success,
):
    """Dense stillness shaping + formal stable-hold reward inside the platform stop zone."""
    stopping = ((command[:, 0] <= 0.05) & on_platform & ~failed).astype(np.float32)
    v3 = np.linalg.norm(linear_3d, axis=1)
    w3 = np.linalg.norm(gyro_3d, axis=1)
    dq_rms = np.sqrt(np.mean(np.square(np.clip(joint_velocity, -50.0, 50.0)), axis=1))
    act_rms = np.sqrt(np.mean(np.square(executed_actions), axis=1))

    lin_score = 0.5 * np.exp(-np.square(v3 / 0.15)) + 0.5 / (1.0 + v3 / 0.20)
    ang_score = 0.5 * np.exp(-np.square(w3 / 0.35)) + 0.5 / (1.0 + w3 / 0.50)
    joint_score = 0.5 * np.exp(-np.square(dq_rms / 1.0)) + 0.5 * np.exp(-np.square(act_rms / 0.25))
    feet_score = np.clip(platform_foot_count.astype(np.float32) / 4.0, 0.0, 1.0)

    raw = {
        "stop_lin_vel": dt * stopping * lin_score,
        "stop_ang_vel": dt * stopping * ang_score,
        "stop_still_joints": dt * stopping * joint_score,
        "stop_four_feet": dt * stopping * feet_score,
        "stable_stop": dt * stable.astype(np.float32),
        "stop_success": success.astype(np.float32),
    }
    return {k: np.asarray(STOP_WEIGHTS[k] * v, dtype=np.float32) for k, v in raw.items()}


WAYPOINT_STOP_WEIGHTS = {
    "waypoint_bonus": 1.5,
    "stop_motion_cost": -1.0,
    "stop_four_feet": 0.5,
    "stable_stop": 3.0,
    "stop_success": 40.0,
}

WAYPOINT_ADDITIONAL_TERMS = (
    *ADDITIONAL_TERMS,
    "waypoint_bonus",
    "stop_motion_cost",
    "stop_four_feet",
    "stop_success",
)


def waypoint_and_clean_stop_terms(
    dt,
    command,
    failed,
    on_platform,
    on_final_leg,
    linear_3d,
    gyro_3d,
    joint_velocity,
    executed_actions,
    platform_foot_count,
    stable,
    success,
    bonus_points_gained,
):
    """Anti-farming platform braking + one-shot waypoint bonus rewards."""
    stopping = ((command[:, 0] <= 0.05) & on_platform & on_final_leg & ~failed).astype(np.float32)
    v3 = np.linalg.norm(linear_3d, axis=1)
    w3 = np.linalg.norm(gyro_3d, axis=1)
    dq_rms = np.sqrt(np.mean(np.square(np.clip(joint_velocity, -50.0, 50.0)), axis=1))
    act_rms = np.sqrt(np.mean(np.square(executed_actions), axis=1))

    # Zero cost when frozen; strictly negative whenever wobbling or moving in the stop zone.
    motion_cost = 2.0 * v3 + 1.5 * np.maximum(w3 - 0.15, 0.0) + 0.4 * dq_rms + 0.8 * act_rms
    feet_score = np.clip(platform_foot_count.astype(np.float32) / 4.0, 0.0, 1.0)
    raw = {
        "waypoint_bonus": bonus_points_gained.astype(np.float32) * (~failed).astype(np.float32),
        "stop_motion_cost": dt * stopping * motion_cost,
        "stop_four_feet": dt * stopping * feet_score,
        "stable_stop": dt * stable.astype(np.float32),
        "stop_success": success.astype(np.float32),
    }
    return {k: np.asarray(WAYPOINT_STOP_WEIGHTS[k] * v, dtype=np.float32) for k, v in raw.items()}

POSTURE_FULL_DEG = 20.0
POSTURE_ZERO_DEG = 45.0
FOOT_CLEARANCE_CAP_M = 0.11


def posture_weight_r(tilt_deg):
    """Keep full navigation reward up to 20 deg tilt, decaying linearly to 0 at 45 deg."""
    return np.clip((POSTURE_ZERO_DEG - tilt_deg) / (POSTURE_ZERO_DEG - POSTURE_FULL_DEG), 0.0, 1.0)


def gait_patterns(contacts):
    """Classify 4-foot contact booleans ordered [FR, FL, RR, RL]."""
    fr, fl, rr, rl = contacts[:, 0], contacts[:, 1], contacts[:, 2], contacts[:, 3]
    diag_2 = (fr & rl & ~fl & ~rr) | (fl & rr & ~fr & ~rl)
    ipsi_pace = (fr & rr & ~fl & ~rl) | (fl & rl & ~fr & ~rr)
    pair_bound = (fr & fl & ~rr & ~rl) | (rr & rl & ~fr & ~fl)
    # True iff pace, bound, 1-foot, or 0-foot flight; strictly False for 4-foot, 3-foot, and diagonal 2-foot trot.
    bad_support = (~fr & ~rr) | (~fl & ~rl) | (~fr & ~fl) | (~rr & ~rl)
    return dict(diag_2=diag_2, ipsi_pace=ipsi_pace, pair_bound=pair_bound, bad_support=bad_support)


def swing_clearance_score(foot_bottom_z, contacts, body_z, default_drop_m=0.27741415):
    """Measure airborne foot lift relative to currently grounded feet, capped at FOOT_CLEARANCE_CAP_M."""
    grounded = contacts.astype(np.float32)
    support_count = grounded.sum(axis=1)
    safe_count = np.maximum(support_count, 1.0)
    stance_z = np.where(
        support_count >= 2.0,
        (foot_bottom_z * grounded).sum(axis=1) / safe_count,
        body_z - default_drop_m,
    )
    lift_m = np.where(~contacts, np.clip(foot_bottom_z - stance_z[:, None], 0.0, FOOT_CLEARANCE_CAP_M), 0.0)
    # Normalize so two airborne diagonal feet lifted to FOOT_CLEARANCE_CAP_M yield 1.0.
    score = (lift_m / FOOT_CLEARANCE_CAP_M).sum(axis=1) / 2.0
    return lift_m, np.clip(score, 0.0, 1.0)


def r_reward_components(
    progress,
    stable,
    failed,
    dt,
    command,
    velocity,
    *,
    goal_vector_xy,
    tilt_rad,
    heading,
    body_z_velocity,
    gyro_xy,
    ground_support,
    landing_bonus,
    torque,
    joint_velocity,
    joint_acceleration,
    action_delta,
    soft_limit_excess,
    hip_offset,
    leg_offset,
    foot_contacts,
    foot_bottom_z,
    body_z,
    track_speed_target=True,
):
    goal = goal_direction(goal_vector_xy)
    forward = np.column_stack((np.cos(heading), np.sin(heading)))
    side = np.column_stack((-forward[:, 1], forward[:, 0]))
    world_v = velocity[:, :2]
    goal_speed = (world_v * goal).sum(axis=1)
    forward_speed = (world_v * forward).sum(axis=1)
    lateral_speed = (world_v * side).sum(axis=1)
    cosine = np.clip((forward * goal).sum(axis=1), -1.0, 1.0)
    tilt_deg = np.rad2deg(tilt_rad)
    posture = posture_weight_r(tilt_deg)

    moving = (command[:, 0] > 0.1) & ~failed
    support = moving & ground_support
    forward_gate = np.maximum(cosine, 0.0) * posture * support

    speed_ratio = np.clip(np.minimum(goal_speed, forward_speed) / np.maximum(command[:, 0], 0.1), -1.0, 1.0)
    positive_speed = np.maximum(speed_ratio, 0.0)
    progress_cap = PROGRESS_MAX_MPS
    if track_speed_target:
        target_speed = np.maximum(command[:, 0], 0.1)
        speed_error = np.maximum(np.abs(goal_speed - target_speed), np.abs(forward_speed - target_speed))
        positive_speed = np.maximum(1.0 - speed_error / target_speed, 0.0)
        progress_cap = target_speed

    earned_speed = positive_speed * forward_gate
    signed_progress = np.clip(progress, -dt * PROGRESS_MAX_MPS, dt * progress_cap)
    positive_progress = np.maximum(signed_progress, 0.0) * forward_gate * (speed_ratio > 0.0)

    patterns = gait_patterns(foot_contacts)
    support_count = foot_contacts.sum(axis=1)
    _, clearance = swing_clearance_score(foot_bottom_z, foot_contacts, body_z)

    # Diagonal trot bonus & clearance reward require clean support and real forward progress.
    clean_support = (support_count >= 2) & ~patterns["bad_support"]
    diag_trot = dt * patterns["diag_2"].astype(np.float32) * earned_speed
    bad_sync = dt * (patterns["bad_support"] & moving).astype(np.float32)
    foot_clear = dt * clearance * earned_speed * clean_support.astype(np.float32)
    alive_bonus = dt * ((~failed) & (tilt_deg <= 30.0) & ground_support).astype(np.float32)

    terms = {
        "tracking_goal_vel": dt * (earned_speed + np.minimum(speed_ratio, 0.0) * moving),
        "forward_progress": positive_progress + np.minimum(signed_progress, 0.0),
        "tracking_yaw": dt * np.exp(-np.arccos(cosine)) * earned_speed,
        "feet_air_time": landing_bonus * earned_speed,
        "alive": alive_bonus,
        "diagonal_gait": diag_trot,
        "bad_gait_sync": bad_sync,
        "foot_clearance": foot_clear,
        "lin_vel_z": dt * excess_squared(body_z_velocity, 0.10, 2.0),
        "ang_vel_xy": dt * np.square(np.clip(gyro_xy, -10.0, 10.0)).sum(axis=1),
        "orientation": dt * np.square(np.sin(tilt_rad)),
        "torques": dt * np.square(torque).sum(axis=1),
        "dof_vel": dt * np.square(np.clip(joint_velocity, -50.0, 50.0)).sum(axis=1),
        "dof_acc": dt * np.square(np.clip(joint_acceleration, -2500.0, 2500.0)).sum(axis=1),
        "action_rate": dt * excess_squared(action_delta, 0.10, 2.0).sum(axis=1),
        "dof_pos_limits": dt * soft_limit_excess.sum(axis=1),
        "hip_pos": dt * np.square(hip_offset).sum(axis=1) * np.maximum(0.8 - np.abs(command[:, 1]), 0.0),
        "default_leg_pose": dt * np.square(leg_offset).sum(axis=1),
        "termination": failed,
        "lateral_velocity": dt * excess_squared(lateral_speed - command[:, 1], 0.07, 2.0),
        "yaw_rate_error": dt * excess_squared(velocity[:, 2] - command[:, 2], 0.15, 4.0),
        "stable_stop": dt * stable,
    }
    return {key: np.asarray(R_WEIGHTS[key] * value, dtype=np.float32) for key, value in terms.items()}
