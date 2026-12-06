"""方案 F：姿态约束进度 + 连续姿态惩罚。"""
import numpy as np

from D_forward_progress.reward import forward_progress as forward_progress


def posture_weight(tilt_deg):
    return np.clip((35.0 - tilt_deg) / 20.0, 0.0, 1.0)


def reward(progress, stable, failed, dt, command, velocity, *, tilt_rad, heading_improvement=0.0):
    tilt_deg = np.rad2deg(tilt_rad)

    # 15° 以内保留全部正进度，35° 起不计正进度。
    weight = np.where(failed, 0.0, posture_weight(tilt_deg))
    safe_progress = np.where(progress > 0, progress * weight, progress)

    tilt_penalty = np.clip((tilt_deg - 10.0) / 25.0, 0.0, 1.0) ** 2
    return safe_progress - dt * 1.0 * tilt_penalty + dt * stable - failed.astype(progress.dtype)
