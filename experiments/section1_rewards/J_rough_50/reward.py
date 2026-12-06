"""J 的两轮对照共用姿态加权的正速度奖励。"""
import numpy as np

from F_posture.reward import posture_weight, reward as posture_reward
from G_goal_velocity.reward import goal_speed_ratio


ANG_VEL_XY_COST = 0.05


def gated_speed(progress, stable, failed, dt, command, velocity, *, tilt_rad, goal_vector_xy,
                heading_improvement=0.0):
    base = posture_reward(progress, stable, failed, dt, command, velocity,
                          tilt_rad=tilt_rad, heading_improvement=heading_improvement)
    ratio = goal_speed_ratio(command, velocity, goal_vector_xy, failed)
    weight = posture_weight(np.rad2deg(tilt_rad))
    return base + 2.0 * dt * np.where(ratio > 0, weight * ratio, ratio)


def gated_speed_gyro(progress, stable, failed, dt, command, velocity, *, tilt_rad, goal_vector_xy,
                     gyro_xy, heading_improvement=0.0):
    base = gated_speed(progress, stable, failed, dt, command, velocity, tilt_rad=tilt_rad,
                       goal_vector_xy=goal_vector_xy, heading_improvement=heading_improvement)
    return base - dt * ANG_VEL_XY_COST * np.sum(np.square(gyro_xy), axis=1)
