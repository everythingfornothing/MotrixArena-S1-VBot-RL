"""Measure the robot's facing direction and motion on the approach to the rough terrain."""
import csv

import numpy as np


def write_heading_metrics(results, episodes, poses, dt, target_xy):
    """Use the first episode of each start, including its pre-reset terminal pose."""
    rows = []
    start_step = round(0.2 / dt)
    stride = max(1, round(0.1 / dt))
    for episode in episodes:
        start = episode["start"]
        terminal = round(episode["elapsed_s"] / dt)
        pose = poses[:terminal + 1, start]
        xy = pose[:, 3:5]
        np.testing.assert_allclose(xy[[0, -1]], [episode["start_xyz"][:2], episode["final_xyz"][:2]], atol=1e-5)
        qx, qy, qz, qw = pose[:, 6:10].T
        yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))
        delta = np.asarray(target_xy) - xy
        error = np.arctan2(delta[:, 1], delta[:, 0]) - yaw
        error_deg = np.abs(np.rad2deg(np.arctan2(np.sin(error), np.cos(error))))

        entries = np.flatnonzero(xy[:, 1] >= -1.5)
        end = int(entries[0]) if entries.size else terminal
        steps = np.arange(start_step, end - stride + 1, stride)
        movement = xy[steps + stride] - xy[steps]
        moving = np.linalg.norm(movement, axis=1) >= 0.1 * stride * dt
        middle_yaw = yaw[steps + stride // 2][moving]
        dx, dy = movement[moving].T
        forward = dx * np.cos(middle_yaw) + dy * np.sin(middle_yaw)
        lateral = -dx * np.sin(middle_yaw) + dy * np.cos(middle_yaw)
        front = forward > np.abs(lateral)
        side = np.abs(lateral) > np.abs(forward)
        rows.append(dict(start=start, initial_error_deg=float(error_deg[0]),
                         error_at_0p5_s_deg=float(error_deg[round(0.5 / dt)]) if terminal >= round(0.5 / dt) else None,
                         rough_entry_s=end * dt if entries.size else None,
                         rough_entry_error_deg=float(error_deg[end]) if entries.size else None,
                         approach_moving_windows=int(moving.sum()), approach_front_windows=int(front.sum()),
                         approach_side_windows=int(side.sum())))
    with (results / "heading_diagnostics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
