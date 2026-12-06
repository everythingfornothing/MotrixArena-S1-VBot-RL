"""Paired, inference-only probes on the original course using the live P reward and resets."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation
from skrl.utils import set_seed

from F_posture.reward import posture_weight
from G_goal_velocity.reward import goal_speed_ratio
from H_terrain_curriculum.curriculum import VARIANT
from J_rough_50.reward import gated_speed
from K_foot_contacts.curriculum import read
from N_observation_history.experiment import EVAL_SEEDS
from P_bumper_clearance.environment import BumperEnv, clearance_cost
from P_bumper_clearance.segmented_environment import SegmentedBumperEnv
from run import build, make_environment, write_json


TERMS = ("progress", "speed", "tilt", "stable", "failure", "bumper")
BANK_SEED = 63117
DRAW_SEED = 90714


class ProbeEnv(BumperEnv):
    def __init__(self, *args, fixed=None, **kwargs):
        self.fixed = fixed
        super().__init__(*args, **kwargs)
        self.reward_fn = self.split_reward
        measure = self.clearance.measure

        def capture(data):
            self.gap, self.rough = measure(data)
            return self.gap, self.rough

        self.clearance.measure = capture

    def _reset_physics(self, data):
        super()._reset_physics(data)
        if self.fixed is not None:
            poses = self.fixed if data.shape[0] == self.num_envs else self.fixed[self.state.done]
            SegmentedBumperEnv._place(self, data, poses)

    def split_reward(self, progress, stable, failed, dt, command, velocity, *, tilt_rad,
                     goal_vector_xy, heading_improvement):
        deg = np.rad2deg(tilt_rad)
        weight = posture_weight(deg)
        speed = goal_speed_ratio(command, velocity, goal_vector_xy, failed)
        self.parts = np.column_stack((
            np.where(progress > 0, progress * np.where(failed, 0, weight), progress),
            2 * dt * np.where(speed > 0, weight * speed, speed),
            -dt * np.clip((deg - 10) / 25, 0, 1) ** 2,
            dt * stable, -failed.astype(progress.dtype), np.zeros_like(progress)))
        self.cmd = command[:, 0].copy()
        return gated_speed(progress, stable, failed, dt, command, velocity, tilt_rad=tilt_rad,
                           goal_vector_xy=goal_vector_xy, heading_improvement=heading_improvement)

    def _compute_terminated(self, state):
        # Capture exactly what the base termination predicate reads, before marker kinematics.
        data = state.data
        self.hits = np.column_stack([np.linalg.norm(self.model.get_sensor_value(n, data), axis=1) > .01
                                     for n in ("base_rough_contact", "base_floor_contact", "base_wall_contact")])
        result = super()._compute_terminated(state)
        if not np.array_equal(result.terminated, self.hits.any(axis=1)):
            raise ValueError("Contact attribution mismatch")
        return result

    def update_state(self, state):
        _, orientation, velocity = self._extract_root_state(state.data)
        self.quat = orientation.copy()
        self.lin = velocity.copy()
        state = super().update_state(state)
        self.parts[:, -1] = -clearance_cost(self.gap, self.threshold, self.cfg.ctrl_dt) * self.rough
        if not np.allclose(self.parts.sum(axis=1), state.reward, atol=2e-6):
            raise ValueError("Reward components do not reproduce the environment reward")
        self.feet_down = state.obs[:, 67:71].astype(bool)
        self.tilt_trigger = state.obs[:, 8] > -.5
        self.tilt = np.rad2deg(np.arccos(np.clip(-state.obs[:, 8], -1, 1)))
        return state


def terrain(env):
    geom = env.model.get_geom("C_V_Adixing_Plane")
    field = geom.hfield
    x0, y0, z0 = geom.local_pose[:3]
    a, b, _, c, d, _ = field.bound
    result = {}
    for width, xlim in (("full", 4.99), ("spawn_lane", 0.5), ("central", 1.0)):
        x = np.arange(-xlim, xlim + .001, .01)
        for name, ylo, yhi in (("0_2", -1.5, .5), ("2_3", .5, 1.5)):
            y = np.linspace(ylo, yhi, round((yhi - ylo) * 100) + 1)
            xx, yy = np.meshgrid(x, y)
            cols = np.clip((xx - x0 - a) / (c - a) * (field.ncol - 1), 0, field.ncol - 1)
            rows = np.clip((d - yy + y0) / (d - b) * (field.nrow - 1), 0, field.nrow - 1)
            z = np.maximum(0., z0 + map_coordinates(field.height_matrix, [rows, cols], order=1))
            diff = z[15:] - z[:-15]
            result[width + "_" + name] = dict(min_m=float(z.min()), max_m=float(z.max()),
                relief_m=float(np.ptp(z)), height_p05_p95_m=np.percentile(z, [5, 95]).tolist(),
                forward_15cm_drop_max_m=float(-diff.min()), forward_15cm_rise_max_m=float(diff.max()),
                abs_15cm_change_p95_m=float(np.percentile(np.abs(diff), 95)))
    return result


def stall_info(log, dt):
    # A one-second window wholly in the target band, with a moving command and
    # a confined body. Count foot contact toggles within that same window.
    n = round(1 / dt) + 1
    blank = dict(confined_windows=0, stepping_windows=0, stepping_in_last_second=False)
    if len(log) < n:
        return blank
    windows = np.lib.stride_tricks.sliding_window_view(log, n, axis=0)
    inside = (windows[:, 1, :].min(axis=1) >= .5) & (windows[:, 1, :].max(axis=1) < 1.5)
    confined = inside & (np.linalg.norm(np.ptp(windows[:, :2], axis=2), axis=1) <= .10)
    confined &= windows[:, 2, :].min(axis=1) > 0
    toggles = np.abs(np.diff(windows[:, 3:7], axis=2)).sum(axis=2)
    stepping = confined & ((toggles >= 2).sum(axis=1) >= 2)
    return dict(confined_windows=int(confined.sum()), stepping_windows=int(stepping.sum()),
                stepping_in_last_second=bool(stepping[-1]))


def weights(root, name):
    if name == "P240":
        return root.parent / "clearance/final.pt"
    return root / "clearance/training/ppo/checkpoints" / f"agent_{int(name[1:]) * 48}.pt"


def reference(root, name, seed):
    folder = root.parent if name == "P240" else root
    update = 816 if name == "P240" else 816 + int(name[1:])
    return read(folder / f"update_{update}/clearance/evaluation/original/{seed}/episodes.json")["episodes"]


@torch.no_grad()
def probe(root, name, seed, threshold, fixed=None, *, checkpoint=None, top_replay_dir=None):
    start = fixed is None
    n = 16 if start else len(fixed)
    set_seed(seed)
    env, wrapped, agent, _ = build(VARIANT, n, reward_fn=gated_speed,
        env_cls=partial(ProbeEnv, threshold=threshold, fixed=fixed))
    if fixed is not None and fixed.shape == (n, 7):
        poses = np.tile(env._init_dof_pos, (n, 1))
        poses[:, 3:10] = fixed
        env.fixed = fixed = poses
    agent.load(str(checkpoint if checkpoint is not None else weights(root, name)))
    agent.set_running_mode("eval")
    agent.set_mode("eval")
    env.record_replays = top_replay_dir is not None
    obs, _ = wrapped.reset()
    top_poses = [env.state.data.dof_pos[64:].copy()] if top_replay_dir is not None else None
    xyz = env._body.get_pose(env.state.data)[:, :3].copy()
    if not start and not np.allclose(xyz, fixed[:, 3:6], atol=1e-6):
        raise AssertionError("Holdout pose mismatch")
    nmax, dt = env.cfg.max_episode_steps, env.cfg.ctrl_dt
    active = np.ones(n, bool)
    sums = np.zeros((n, len(TERMS)))
    max_y, max_hold = xyz[:, 1].copy(), np.zeros(n)
    mindist = np.linalg.norm(xyz[:, :2] - env.cfg.finish_xy, axis=1)
    history = np.empty((nmax, n, 7), np.float32) if start and name == "Q100" else None
    rows = []
    for step in range(1, nmax + 1):
        _, _, out = agent.act(obs, timestep=step-1, timesteps=nmax)
        obs, _, term, trunc, _ = wrapped.step(out["mean_actions"])
        last = env.last_step
        if top_poses is not None:
            top_poses.append(last["dof_pos"][64:].copy())
        xy = last["xyz"][:, :2]
        sums[active] += env.parts[active]
        max_y[active] = np.maximum(max_y[active], xy[active, 1])
        mindist[active] = np.minimum(mindist[active], np.linalg.norm(xy[active] - env.cfg.finish_xy, axis=1))
        max_hold[active] = np.maximum(max_hold[active], last["stable_steps"][active])
        if history is not None:
            history[step-1] = np.column_stack((xy, env.cmd, env.feet_down))
        terminated = term.flatten().cpu().numpy()
        done = terminated | trunc.flatten().cpu().numpy()
        for i in np.flatnonzero(active & done):
            r, p, _ = Rotation.from_quat(env.quat[i]).as_euler("xyz", degrees=True)
            rough, floor, wall = map(bool, env.hits[i])
            # Use the exact termination predicate (projected gravity), preserving simultaneous events.
            tilted = bool(env.tilt_trigger[i])
            timeout = bool(not terminated[i] and done[i])
            flags = [k for k, v in zip(("body_rough", "body_floor", "wall", "tilt", "outside", "timeout", "success"),
                                       (rough, floor, wall, tilted, last["outside"][i], timeout, last["success"][i])) if v]
            if not flags:
                raise AssertionError(f"Unclassified terminal transition at step {step}, row {i}")
            row = dict(seed=seed, start=int(i if start else i % 64),
                region="start" if start else ("rough" if i < 64 else "top"),
                start_xyz=xyz[i].tolist(), final_xyz=last["xyz"][i].tolist(), max_y_m=float(max_y[i]),
                elapsed_s=step * dt, reason="+".join(flags), roll_deg=float(r), pitch_nose_up_deg=float(-p),
                tilt_deg=float(env.tilt[i]), world_vxyz=env.lin[i].tolist(), longest_stable_s=float(max_hold[i] * dt),
                success=bool(last["success"][i]), min_goal_m=float(mindist[i]),
                reward=dict(zip(TERMS, sums[i].tolist())), steps=step)
            if history is not None and .5 <= max_y[i] < 1.5:
                row.update(stall_info(history[:step, i], dt))
            rows.append(row)
        active &= ~done
        if not active.any():
            break
    if active.any():
        raise RuntimeError("Missing terminal rows")
    rows.sort(key=lambda r: (r["region"], r["start"]))
    if start and checkpoint is None:
        for row, ref in zip(rows, reference(root, name, seed), strict=True):
            for field in ("start", "start_xyz", "elapsed_s", "final_xyz", "max_y_m", "longest_stable_s", "success"):
                if row[field] != ref[field]:
                    raise RuntimeError(f"Mismatch {name}/{seed}/{row['start']} {field}: {row[field]} vs {ref[field]}")
    if top_poses is not None:
        from replays import save_replays

        best = max((row for row in rows if row["region"] == "top"),
                   key=lambda row: (row["longest_stable_s"], -row["min_goal_m"]))
        row = dict(best, fell="tilt" in best["reason"] or "body_" in best["reason"],
                   outside="outside" in best["reason"], wall_contact="wall" in best["reason"],
                   timed_out="timeout" in best["reason"])
        save_replays(top_replay_dir, name + " top", [row], np.asarray(top_poses), dt, env.cfg.model_file)
    return rows


@torch.no_grad()
def sample_coverage(root, dest, name, threshold):
    # One frozen actor, original-terrain training rows and stochastic actions.
    # Let auto-resets and the 40/40/20 assignment operate normally.
    set_seed(18321)
    env, wrapped, agent, _ = build(VARIANT, 512, reward_fn=gated_speed,
        env_cls=partial(SegmentedBumperEnv, threshold=threshold))
    agent.load(str(weights(root, name)))
    agent.set_running_mode("eval")
    agent.set_mode("eval")
    obs, _ = wrapped.reset()
    warmup, measure = 1000, 1600
    masks = {k: env.regions == k for k in ("start", "rough", "top")}
    counts = {k: dict(transitions=0, in_2_3=0, in_2p8_3=0, forward_exit_3=0) for k in masks}
    for step in range(warmup + measure):
        before_y = env._body.get_pose(env.state.data)[:, 1].copy()
        actions, _, _ = agent.act(obs, timestep=step, timesteps=warmup + measure)
        obs, *_ = wrapped.step(actions)
        if step < warmup:
            continue
        after_y = env.last_step["xyz"][:, 1]
        for region, mask in masks.items():
            y = before_y[mask]
            part = counts[region]
            part["transitions"] += int(mask.sum())
            part["in_2_3"] += int(((y >= .5) & (y < 1.5)).sum())
            part["in_2p8_3"] += int(((y >= 1.3) & (y < 1.5)).sum())
            part["forward_exit_3"] += int(((y < 1.5) & (after_y[mask] >= 1.5)).sum())
    write_json(dest / f"{name}_coverage.json", dict(seed=18321, warmup_steps=warmup, measured_steps=measure,
               counts=counts, stochastic=True, trained=False))
    print(f"Finished {name} original-terrain stochastic coverage", flush=True)


class StopAuditEnv(ProbeEnv):
    def update_state(self, state):
        state = super().update_state(state)
        data = state.data
        xyz = self.last_step["xyz"]
        center = self.platform.get_pose(data)[:, :3]
        self.in_zone = (np.linalg.norm(xyz[:, :2] - self.cfg.finish_xy, axis=1) <= .35)
        self.in_zone &= (np.abs(xyz[:, :2] - center[:, :2]) <= self.platform.size[:2]).all(axis=1)
        self.in_zone &= xyz[:, 2] > center[:, 2] + self.platform.size[2] + .12
        self.in_zone &= self.parts[:, 4] == 0
        v = self.model.get_sensor_value(self.cfg.sensor.base_linvel, data)
        w = self.model.get_sensor_value(self.cfg.sensor.base_gyro, data)
        feet = self.model.get_contact_query(data).is_colliding(self.foot_pairs).sum(axis=1)
        self.angular_speed = np.linalg.norm(w, axis=1)
        self.passes = np.column_stack((np.linalg.norm(v, axis=1) <= .15, self.angular_speed <= .35,
                                       state.obs[:, 8] < -.9, feet >= 2))
        if not np.array_equal(self.in_zone & self.passes.all(axis=1), self.last_step["stable_steps"] > 0):
            raise AssertionError("Stop criterion mismatch")
        return state


@torch.no_grad()
def audit_stop(root, dest, name, threshold, *, checkpoint=None, poses_file=None):
    set_seed(DRAW_SEED)
    xyzquat = np.asarray(read(poses_file or dest / "heldout_starts.json")["rough_then_top"])[64:80]
    env, wrapped, agent, _ = build(VARIANT, len(xyzquat), reward_fn=gated_speed,
        env_cls=partial(StopAuditEnv, threshold=threshold))
    env.fixed = np.tile(env._init_dof_pos, (len(xyzquat), 1))
    env.fixed[:, 3:10] = xyzquat
    agent.load(str(checkpoint if checkpoint is not None else weights(root, name)))
    agent.set_running_mode("eval")
    agent.set_mode("eval")
    obs, _ = wrapped.reset()
    live = np.ones(len(xyzquat), bool)
    visits = np.zeros(len(xyzquat), int)
    passed = np.zeros(5, int)
    angular_speeds = []
    for step in range(env.cfg.max_episode_steps):
        _, _, out = agent.act(obs, timestep=step, timesteps=env.cfg.max_episode_steps)
        obs, _, term, trunc, _ = wrapped.step(out["mean_actions"])
        selected = live & env.in_zone
        visits += selected
        angular_speeds.append(env.angular_speed[selected])
        passed[:4] += env.passes[selected].sum(axis=0)
        passed[-1] += (env.passes[selected]).all(axis=1).sum()
        live &= ~(term | trunc).flatten().cpu().numpy()
        if not live.any():
            break
    speeds = np.concatenate(angular_speeds)
    quantiles = np.percentile(speeds, [50, 90]).tolist() if speeds.size else [None, None]
    write_json(dest / f"{name}_stop_gates.json", dict(angular_speed_p50_p90_rad_s=quantiles,
        holdout_top_indices=list(range(len(xyzquat))),
        zone_steps=visits.tolist(), passes=dict(zip(("linear", "angular", "tilt", "two_feet", "all"), passed.tolist()))))
    print(f"Finished {name} stop audit", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("mode", choices=("start", "segmented", "coverage", "stop"))
    ap.add_argument("names", nargs="+", choices=("P240", "Q100", "Q200"))
    args = ap.parse_args()
    root = args.root
    dest = root / "diagnostics"
    dest.mkdir(exist_ok=True)
    limit = read(root / "clearance/training/config.json")["threshold_m"]
    if args.mode == "stop":
        for name in args.names:
            audit_stop(root, dest, name, limit)
        return
    if args.mode == "coverage":
        for name in args.names:
            sample_coverage(root, dest, name, limit)
        return
    if args.mode == "segmented":
        bank = make_environment(VARIANT, 512, reward_fn=gated_speed, env_cls=partial(
            SegmentedBumperEnv, bank_seed=BANK_SEED))
        rng = np.random.default_rng(DRAW_SEED)
        fixed = np.concatenate([poses[rng.choice(len(poses), 64, replace=False)]
                                for poses in (bank.spawn_poses["rough"], bank.spawn_poses["top"])])
        write_json(dest / "terrain.json", terrain(bank))
        write_json(dest / "heldout_starts.json", dict(bank_seed=BANK_SEED, draw_seed=DRAW_SEED,
                   validation=bank.spawn_validation, rough_then_top=fixed[:, 3:10].tolist()))
        del bank
    else:
        fixed = None
    for name in args.names:
        for seed in EVAL_SEEDS if fixed is None else (DRAW_SEED,):
            path = dest / f"{name}_{args.mode}_{seed}.json"
            rows = probe(root, name, seed, limit, fixed)
            write_json(path, rows)
            print(f"Finished {path.name}, {len(rows)} episodes", flush=True)


if __name__ == "__main__":
    main()
