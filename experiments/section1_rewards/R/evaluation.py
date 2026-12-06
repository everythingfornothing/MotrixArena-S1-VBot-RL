"""Deterministic gait, foot-clearance, and course evaluation for Experiment R."""
from functools import partial
import os

import numpy as np
import torch
from skrl.utils import set_seed

from H_terrain_curriculum.curriculum import VARIANT
from R.environment import RDiagnosticEnv, REnv, RStopDiagnosticEnv, R_REWARD_NAMES
from R.observations import FRESH_MODEL, Q_CLEARANCE_THRESHOLD_M, FootForceWrapper
from R.reward import r_reward_components
from R.scenes import stage_scene
from replays import save_replays
from run import build_agent, make_environment, write_json


def _safe_corr(a, b):
    if len(a) < 10 or np.std(a) < 1e-6 or np.std(b) < 1e-6:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def summarize_gait_traces(traces, dt, warmup_s=0.5):
    """Aggregate Trot/Pace/Bound gait metrics, swing lift heights, and control health."""
    warmup = round(warmup_s / dt)
    diag_corrs, ipsi_corrs, lr_corrs = [], [], []
    diag2_list, pace_list, bound_list, bad_list, three_list, four_list = [], [], [], [], [], []
    clip_list, tsat_list, fwd_list = [], [], []
    lift_means = [[] for _ in range(4)]
    lift_p95s = [[] for _ in range(4)]

    for tr in traces:
        n = len(tr["xyz"])
        if n <= warmup + 10:
            continue
        sl = slice(warmup, n)
        c = tr["actual_foot_contacts"][sl]
        fz = tr["foot_bottom_world_z_m"][sl] - tr["xyz"][sl, 2:3]
        lift = tr["foot_swing_lift_m"][sl]
        sc = c.sum(axis=1)

        diag2_list.append(float(tr["gait_diag_2"][sl].mean()))
        pace_list.append(float(tr["gait_ipsi_pace"][sl].mean()))
        bound_list.append(float(tr["gait_pair_bound"][sl].mean()))
        bad_list.append(float(tr["gait_bad_support"][sl].mean()))
        three_list.append(float((sc == 3).mean()))
        four_list.append(float((sc == 4).mean()))
        clip_list.append(float(tr["action_clipped"][sl].mean()))
        tsat_list.append(float(tr["torque_saturated"][sl].mean()))
        fwd_list.append(float(tr["speed_forward_mps"][sl].mean()))

        d_c = [_safe_corr(fz[:, 0], fz[:, 3]), _safe_corr(fz[:, 1], fz[:, 2])]
        i_c = [_safe_corr(fz[:, 0], fz[:, 2]), _safe_corr(fz[:, 1], fz[:, 3])]
        l_c = [_safe_corr(fz[:, 0], fz[:, 1]), _safe_corr(fz[:, 2], fz[:, 3])]
        if np.isfinite(d_c).any():
            diag_corrs.append(float(np.nanmean(d_c)))
        if np.isfinite(i_c).any():
            ipsi_corrs.append(float(np.nanmean(i_c)))
        if np.isfinite(l_c).any():
            lr_corrs.append(float(np.nanmean(l_c)))

        for foot in range(4):
            air = ~c[:, foot]
            if air.sum() >= 5:
                vals = lift[air, foot] * 100.0
                lift_means[foot].append(float(vals.mean()))
                lift_p95s[foot].append(float(np.percentile(vals, 95)))

    def mean_or_none(vals):
        return float(np.mean(vals)) if vals else None

    per_foot_mean = [mean_or_none(v) for v in lift_means]
    per_foot_p95 = [mean_or_none(v) for v in lift_p95s]
    valid_means = [v for v in per_foot_mean if v is not None]
    valid_p95s = [v for v in per_foot_p95 if v is not None]

    return dict(
        evaluated_episodes=len(diag2_list),
        mean_forward_mps=mean_or_none(fwd_list),
        diag_2_fraction=mean_or_none(diag2_list),
        ipsi_pace_fraction=mean_or_none(pace_list),
        pair_bound_fraction=mean_or_none(bound_list),
        three_foot_fraction=mean_or_none(three_list),
        four_foot_fraction=mean_or_none(four_list),
        bad_support_fraction=mean_or_none(bad_list),
        foot_z_diag_corr=mean_or_none(diag_corrs),
        foot_z_ipsi_corr=mean_or_none(ipsi_corrs),
        foot_z_lr_corr=mean_or_none(lr_corrs),
        swing_lift_mean_cm=mean_or_none(valid_means),
        swing_lift_p95_cm=mean_or_none(valid_p95s),
        swing_lift_mean_cm_by_foot=per_foot_mean,
        swing_lift_p95_cm_by_foot=per_foot_p95,
        action_clipped_fraction=mean_or_none(clip_list),
        torque_saturated_fraction=mean_or_none(tsat_list),
    )


def _load_eval_agent(checkpoint, scene, num_envs, *, fixed_starts=None, env_cls=RDiagnosticEnv):
    cls = partial(env_cls, threshold=Q_CLEARANCE_THRESHOLD_M, fixed_starts=fixed_starts)
    env = make_environment(VARIANT, num_envs, model_file=str(scene), reward_fn=r_reward_components, env_cls=cls)
    wrapped = FootForceWrapper(env)
    agent, _ = build_agent(VARIANT, wrapped, model_overrides=FRESH_MODEL)
    agent.checkpoint_modules["scheduler"] = agent.scheduler
    agent.load(str(checkpoint))
    agent.set_running_mode("eval")
    agent.set_mode("eval")
    return env, wrapped, agent


@torch.inference_mode()
def evaluate_gait_stage(checkpoint, *, height_fraction=0.0, seed=2026, num_envs=16, duration_s=8.0,
                        save_video_dir=None, video_label="R Stage1"):
    """Run deterministic 8s walking + quantitative gait & foot-lift check."""
    set_seed(seed)
    with stage_scene(height_fraction) as scene:
        env, wrapped, agent = _load_eval_agent(checkpoint, scene, num_envs)
        env.record_replays = save_video_dir is not None
        obs, _ = wrapped.reset()
        dt = env.cfg.ctrl_dt
        every_s = round(1.0 / dt)
        total_steps = round(duration_s / dt)

        starts = env._body.get_pose(env.state.data)[:, :3].copy()
        poses = [env.state.data.dof_pos.copy()] if env.record_replays else None
        alive = np.ones(num_envs, dtype=bool)
        active_steps = np.zeros(num_envs, dtype=int)
        max_y = starts[:, 1].copy()
        distances = []
        samples = [[] for _ in range(num_envs)]

        for step in range(1, total_steps + 1):
            _, _, outputs = agent.act(obs, timestep=step - 1, timesteps=env.cfg.max_episode_steps)
            obs, _, terminated, truncated, _ = wrapped.step(outputs["mean_actions"])
            done_now = (terminated | truncated).flatten().cpu().numpy()
            if poses is not None:
                poses.append(env.last_step["dof_pos"])
            for i in np.flatnonzero(alive):
                samples[i].append({k: v[i].copy() for k, v in env.sample.items()})
                max_y[i] = max(max_y[i], float(env.last_step["xyz"][i, 1]))
                active_steps[i] = step
            alive &= ~done_now
            if step >= 3 * every_s and step % every_s == 0:
                delta = env.last_step["xyz"][:, :2] - env.cfg.finish_xy
                distances.append(np.where(alive, np.linalg.norm(delta, axis=1), np.nan))
            if not alive.any():
                break

        traces = [{k: np.asarray([frame[k] for frame in ep]) for k in ep[0]} for ep in samples if ep]
        gait = summarize_gait_traces(traces, dt)

        passed_count = 0
        episode_rows = []
        if len(distances) >= 2:
            prog = -np.diff(distances, axis=0).T
            passed = alive & (prog >= 0.10).all(axis=1)
            passed_count = int(passed.sum())
        else:
            prog = np.full((num_envs, 0), np.nan)
            passed = np.zeros(num_envs, dtype=bool)

        for i in range(num_envs):
            episode_rows.append(
                dict(
                    start=i,
                    start_xyz=starts[i].tolist(),
                    survived=bool(alive[i]),
                    elapsed_s=float(active_steps[i] * dt),
                    max_y_m=float(max_y[i]),
                    forward_gain_m=float(max_y[i] - starts[i, 1]),
                    passed_walking=bool(passed[i]),
                    window_progress_m=[float(v) if np.isfinite(v) else None for v in prog[i]],
                )
            )

        result = dict(
            height_fraction=height_fraction,
            seed=seed,
            count=num_envs,
            duration_s=duration_s,
            survived=int(alive.sum()),
            passed_walking=passed_count,
            median_forward_gain_m=float(np.median([r["forward_gain_m"] for r in episode_rows])),
            median_max_y_m=float(np.median([r["max_y_m"] for r in episode_rows])),
            gait=gait,
            episodes=episode_rows,
        )

        if save_video_dir is not None and poses is not None:
            save_video_dir.mkdir(parents=True, exist_ok=True)
            chosen = next((r for r in episode_rows if r["passed_walking"]), None)
            if chosen is None:
                chosen = max(episode_rows, key=lambda r: r["forward_gain_m"])
            pose_arr = np.asarray(poses)
            ep_meta = dict(
                start=chosen["start"],
                start_xyz=chosen["start_xyz"],
                elapsed_s=chosen["elapsed_s"],
                final_xyz=pose_arr[min(active_steps[chosen["start"]], len(pose_arr) - 1), chosen["start"], 3:6].tolist(),
                fell=not chosen["survived"],
                timed_out=chosen["survived"],
                outside=False,
                wall_contact=False,
                success=False,
            )
            save_replays(
                save_video_dir,
                video_label,
                [ep_meta],
                pose_arr,
                dt,
                str(scene),
                flat_surface=(height_fraction == 0.0),
                terrain_height_fraction=1.0 if height_fraction == 0.0 else height_fraction,
            )
    return result


@torch.inference_mode()
def evaluate_full_batch(checkpoint, target, *, height_fraction=1.0, seed=2026, num_envs=16,
                        fixed_starts=None, rayon_threads=None, save_video=False, video_label="R eval"):
    """Run full 40s deterministic course evaluation with gait/clearance/progress stats."""
    if rayon_threads is not None:
        os.environ["RAYON_NUM_THREADS"] = str(rayon_threads)
    target.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    with stage_scene(height_fraction) as scene:
        env, wrapped, agent = _load_eval_agent(checkpoint, scene, num_envs, fixed_starts=fixed_starts)
        env.record_replays = save_video
        obs, _ = wrapped.reset()
        dt = env.cfg.ctrl_dt
        starts = env._body.get_pose(env.state.data)[:, :3].copy()
        poses = [env.state.data.dof_pos.copy()] if save_video else None
        alive = np.ones(num_envs, dtype=bool)
        samples = [[] for _ in range(num_envs)]
        outcomes = [None] * num_envs
        max_y = starts[:, 1].copy()

        for step in range(1, env.cfg.max_episode_steps + 1):
            _, _, outputs = agent.act(obs, timestep=step - 1, timesteps=env.cfg.max_episode_steps)
            obs, _, terminated, truncated, _ = wrapped.step(outputs["mean_actions"])
            term = terminated.flatten().cpu().numpy()
            trunc = truncated.flatten().cpu().numpy()
            if poses is not None:
                poses.append(env.last_step["dof_pos"])
            for i in np.flatnonzero(alive):
                samples[i].append({k: v[i].copy() for k, v in env.sample.items()})
                max_y[i] = max(max_y[i], float(env.last_step["xyz"][i, 1]))
                if term[i] or trunc[i]:
                    outcomes[i] = dict(
                        start=int(i),
                        start_xyz=starts[i].tolist(),
                        final_xyz=env.last_step["xyz"][i].tolist(),
                        max_y_m=float(max_y[i]),
                        forward_gain_m=float(max_y[i] - starts[i, 1]),
                        elapsed_s=float(step * dt),
                        fell=bool(env.last_step["fell"][i]),
                        outside=bool(env.last_step["outside"][i]),
                        wall_contact=bool(env.last_step["wall"][i]),
                        timed_out=bool(trunc[i] and not term[i]),
                        success=bool(env.last_step["success"][i]),
                    )
                    alive[i] = False
            if not alive.any():
                break

        traces = [{k: np.asarray([frame[k] for frame in ep]) for k in ep[0]} for ep in samples if ep]
        gait = summarize_gait_traces(traces, dt)
        rows = [o for o in outcomes if o is not None]
        summary = dict(
            height_fraction=height_fraction,
            seed=seed,
            count=len(rows),
            entered_rough=sum(r["max_y_m"] >= -1.5 for r in rows),
            depth_1m=sum(r["max_y_m"] >= -0.5 for r in rows),
            to_2m=sum(r["max_y_m"] >= 0.5 for r in rows),
            to_3m=sum(r["max_y_m"] >= 1.5 for r in rows),
            reached_ramp=sum(r["max_y_m"] >= 2.0 for r in rows),
            success=sum(r["success"] for r in rows),
            falls=sum(r["fell"] for r in rows),
            timeouts=sum(r["timed_out"] for r in rows),
            median_max_y_m=float(np.median([r["max_y_m"] for r in rows])),
            median_forward_gain_m=float(np.median([r["forward_gain_m"] for r in rows])),
            gait=gait,
            episodes=rows,
        )
        write_json(target / "evaluation.json", summary)

        if save_video and poses is not None and rows:
            pose_arr = np.asarray(poses)
            rep = max(rows, key=lambda r: r["max_y_m"])
            save_replays(
                target,
                video_label,
                [rep],
                pose_arr,
                dt,
                str(scene),
                flat_surface=(height_fraction == 0.0),
                terrain_height_fraction=1.0 if height_fraction == 0.0 else height_fraction,
            )
    return summary


@torch.inference_mode()
def evaluate_stop_batch(checkpoint, target, *, height_fraction=1.0, seed=2026, num_envs=16,
                        fixed_starts=None, rayon_threads=None, save_video=False, video_label="R Stage3"):
    """Evaluate formal 1.0s continuous stable-stop success alongside crossing and gait metrics."""
    if rayon_threads is not None:
        os.environ["RAYON_NUM_THREADS"] = str(rayon_threads)
    target.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    with stage_scene(height_fraction) as scene:
        env, wrapped, agent = _load_eval_agent(
            checkpoint, scene, num_envs, fixed_starts=fixed_starts, env_cls=RStopDiagnosticEnv
        )
        env.record_replays = save_video
        obs, _ = wrapped.reset()
        dt = env.cfg.ctrl_dt
        starts = env._body.get_pose(env.state.data)[:, :3].copy()
        poses = [env.state.data.dof_pos.copy()] if save_video else None
        alive = np.ones(num_envs, dtype=bool)
        samples = [[] for _ in range(num_envs)]
        outcomes = [None] * num_envs
        max_y = starts[:, 1].copy()
        min_goal = np.full(num_envs, np.inf, dtype=np.float64)
        max_stable_steps = np.zeros(num_envs, dtype=int)

        for step in range(1, env.cfg.max_episode_steps + 1):
            _, _, outputs = agent.act(obs, timestep=step - 1, timesteps=env.cfg.max_episode_steps)
            obs, _, terminated, truncated, _ = wrapped.step(outputs["mean_actions"])
            term = terminated.flatten().cpu().numpy()
            trunc = truncated.flatten().cpu().numpy()
            if poses is not None:
                poses.append(env.last_step["dof_pos"])
            for i in np.flatnonzero(alive):
                samples[i].append({k: v[i].copy() for k, v in env.sample.items()})
                max_y[i] = max(max_y[i], float(env.last_step["xyz"][i, 1]))
                min_goal[i] = min(min_goal[i], float(env.sample["goal_dist_m"][i]))
                max_stable_steps[i] = max(max_stable_steps[i], int(env.sample["stable_steps"][i]))
                if term[i] or trunc[i]:
                    ep_tr = samples[i]
                    in_zone = [f for f in ep_tr if float(f["goal_dist_m"]) <= 0.35]
                    zone_gyro_med = (
                        float(np.median([float(f["gyro_norm_rad_s"]) for f in in_zone])) if in_zone else None
                    )
                    zone_lin_med = (
                        float(np.median([float(f["lin_speed_3d_mps"]) for f in in_zone])) if in_zone else None
                    )
                    outcomes[i] = dict(
                        start=int(i),
                        start_xyz=starts[i].tolist(),
                        final_xyz=env.last_step["xyz"][i].tolist(),
                        max_y_m=float(max_y[i]),
                        forward_gain_m=float(max_y[i] - starts[i, 1]),
                        min_goal_m=float(min_goal[i]),
                        entered_stop_zone=bool(min_goal[i] < 0.30),
                        longest_stable_s=float(max_stable_steps[i] * dt),
                        stop_zone_median_gyro_rad_s=zone_gyro_med,
                        stop_zone_median_linvel_mps=zone_lin_med,
                        elapsed_s=float(step * dt),
                        fell=bool(env.last_step["fell"][i]),
                        outside=bool(env.last_step["outside"][i]),
                        wall_contact=bool(env.last_step["wall"][i]),
                        timed_out=bool(trunc[i] and not term[i]),
                        success=bool(env.last_step["success"][i]),
                    )
                    alive[i] = False
            if not alive.any():
                break

        traces = [{k: np.asarray([frame[k] for frame in ep]) for k in ep[0]} for ep in samples if ep]
        gait = summarize_gait_traces(traces, dt)
        rows = [o for o in outcomes if o is not None]
        holds = np.array([r["longest_stable_s"] for r in rows], dtype=float)
        zone_gyros = [r["stop_zone_median_gyro_rad_s"] for r in rows if r["stop_zone_median_gyro_rad_s"] is not None]
        zone_lins = [r["stop_zone_median_linvel_mps"] for r in rows if r["stop_zone_median_linvel_mps"] is not None]
        summary = dict(
            height_fraction=height_fraction,
            seed=seed,
            count=len(rows),
            entered_rough=sum(r["max_y_m"] >= -1.5 for r in rows),
            depth_1m=sum(r["max_y_m"] >= -0.5 for r in rows),
            to_2m=sum(r["max_y_m"] >= 0.5 for r in rows),
            to_3m=sum(r["max_y_m"] >= 1.5 for r in rows),
            reached_ramp=sum(r["max_y_m"] >= 2.0 for r in rows),
            entered_stop_zone=sum(r["entered_stop_zone"] for r in rows),
            hold_01s=int((holds >= 0.1).sum()),
            hold_05s=int((holds >= 0.5).sum()),
            success_stable_1s=sum(r["success"] for r in rows),
            max_hold_s=float(holds.max()) if len(holds) else 0.0,
            median_hold_s=float(np.median(holds)) if len(holds) else 0.0,
            stop_zone_median_gyro_rad_s=float(np.median(zone_gyros)) if zone_gyros else None,
            stop_zone_median_linvel_mps=float(np.median(zone_lins)) if zone_lins else None,
            falls=sum(r["fell"] for r in rows),
            timeouts=sum(r["timed_out"] for r in rows),
            median_max_y_m=float(np.median([r["max_y_m"] for r in rows])),
            median_forward_gain_m=float(np.median([r["forward_gain_m"] for r in rows])),
            gait=gait,
            episodes=rows,
        )
        write_json(target / "evaluation.json", summary)

        if save_video and poses is not None and rows:
            pose_arr = np.asarray(poses)
            rep = next((r for r in rows if r["success"] and r["start"] == 1), None)
            if rep is None:
                rep = next((r for r in rows if r["success"]), max(rows, key=lambda r: (r["longest_stable_s"], r["max_y_m"])))
            save_replays(
                target,
                video_label,
                [rep],
                pose_arr,
                dt,
                str(scene),
                flat_surface=(height_fraction == 0.0),
                terrain_height_fraction=1.0 if height_fraction == 0.0 else height_fraction,
            )
    return summary
