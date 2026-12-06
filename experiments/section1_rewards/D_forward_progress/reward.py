"""D 组只调整靠近路点时的进度奖励，稳停和失败项沿用 A 组。"""
import numpy as np

from A_baseline.reward import reward as reward


def forward_progress(start_xy, end_xy, target_xy, start_yaw, end_yaw):
    movement = end_xy - start_xy
    to_target = target_xy - start_xy
    distance = np.linalg.norm(to_target, axis=1)
    progress = distance - np.linalg.norm(target_xy - end_xy, axis=1)

    # Average the headings along the short arc, including crossings of +/- pi.
    turn = end_yaw - start_yaw
    mid_yaw = start_yaw + 0.5 * np.arctan2(np.sin(turn), np.cos(turn))
    forward = np.column_stack((np.cos(mid_yaw), np.sin(mid_yaw)))
    step_length = np.linalg.norm(movement, axis=1)
    forward_fraction = np.sum(movement * forward, axis=1) / np.maximum(step_length, 1e-8)
    target_alignment = np.sum(to_target * forward, axis=1) / np.maximum(distance, 1e-8)
    # Keep a small approach signal from the sideways-facing start.
    weight = 0.2 + 0.8 * np.clip(forward_fraction, 0.0, 1.0) * np.clip(target_alignment, 0.0, 1.0)
    return np.where(progress > 0.0, progress * weight, progress)
