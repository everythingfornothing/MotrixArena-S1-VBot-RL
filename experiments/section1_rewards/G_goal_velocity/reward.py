"""方案 G：沿机头下达前进指令，按世界路点方向衡量实际推进。"""
import numpy as np

from F_posture.reward import forward_progress as forward_progress
from F_posture.reward import reward as posture_reward


def goal_speed_ratio(command, velocity, goal_vector_xy, failed, *, world_command=False):
    # Both the measured velocity and waypoint direction are in world XY.
    length = np.linalg.norm(goal_vector_xy, axis=1, keepdims=True)
    direction = np.divide(goal_vector_xy, length, out=np.zeros_like(goal_vector_xy, dtype=length.dtype),
                          where=length > 1e-6)
    # Older G checkpoints received world XY commands in these same channels.
    requested = np.sum(command[:, :2] * direction, axis=1) if world_command else command[:, 0]
    actual = np.sum(velocity[:, :2] * direction, axis=1)
    return np.divide(np.minimum(actual, requested), requested, out=np.zeros_like(requested),
                     where=(requested > 1e-5) & ~failed)


def reward(progress, stable, failed, dt, command, velocity, *, tilt_rad, goal_vector_xy,
           heading_improvement=0.0, world_command=False):
    base = posture_reward(progress, stable, failed, dt, command, velocity,
                          tilt_rad=tilt_rad, heading_improvement=heading_improvement)
    ratio = goal_speed_ratio(command, velocity, goal_vector_xy, failed, world_command=world_command)
    return base + 2.0 * dt * ratio
