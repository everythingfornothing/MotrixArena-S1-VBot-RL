"""Replay the official VBot checkpoint and verify arrival on the 2026 platform."""
import argparse
import json
import os
import time
from pathlib import Path

# Single-environment inference is small. CPU also makes repeated runs comparable.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
from skrl import config
from skrl.utils import set_seed

from motrix_envs import registry
from motrix_envs.np.renderer import NpRenderer
from motrix_rl.skrl.jax.train.ppo import Trainer, _get_cfg, wrap_env


TASK = "vbot_navigation_section011"
ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "runs/vbot_navigation_section01/26-02-05_13-04-38-452638_PPO/checkpoints/agent_6000.pickle"


def verify(seed, render, waypoints=False):
    config.jax.backend = "jax"
    set_seed(seed)
    task = TASK + "_waypoints" if waypoints else TASK
    env = registry.make(task, num_envs=1)
    wrapped = wrap_env(env, False)
    trainer = Trainer(task)
    cfg = trainer._rlcfg
    models = trainer._make_model(wrapped, cfg)
    agent = trainer._make_agent(models, wrapped, _get_cfg(cfg, wrapped))
    agent.load(str(CHECKPOINT))
    obs, _ = wrapped.reset()
    viewer = NpRenderer(env) if render else None
    base = env.model.get_body("base")
    platform = env.model.get_geom("C_finish_platform")
    pairs = np.array(
        [(env.model.get_geom_index(leg), platform.index) for leg in env.cfg.asset.foot_names],
        dtype=np.uint32,
    )
    center = platform.get_pose(env.state.data)[0, :3]
    top = center[2] + platform.size[2]
    pose = base.get_pose(env.state.data)[0]
    start_xyz = pose[:3].tolist()
    supports = 0
    if not (-3.5 < start_xyz[1] < -1.5):
        raise ValueError(f"VBot did not spawn in the start area: {start_xyz}")
    dt = env.cfg.ctrl_dt
    hold = 0
    milestones = {}
    bonus_entries = []
    bonus_score = 0
    success = False
    reason = "time_limit"
    first_held = None
    for step in range(1, env.cfg.max_episode_steps + 1):
        tick = time.monotonic()
        sampled, _, outputs = agent.act(obs, timestep=0, timesteps=0)
        obs, _, terminated, truncated, _ = wrapped.step(outputs.get("mean_actions", sampled))
        if terminated.item() or truncated.item():
            reason = "terminated" if terminated.item() else "time_limit"
            # MotrixLab has already reset the finished instance.
            hold = 0
            break
        data = env.state.data
        pose = base.get_pose(data)[0]
        _, y, z, qx, qy, _, _ = pose
        active_index = int(env.state.info["waypoint_index"][0])
        bonus_score = int(env.state.info["bonus_score"][0])
        if active_index > len(bonus_entries):
            zone = env.cfg.bonus_zones[active_index - 1]
            bonus_entries.append({
                "zone": zone.name,
                "time_s": round(step * dt, 2),
                "base_xyz_m": pose[:3].tolist(),
                "points": zone.points,
            })
        supports = int(env.model.get_contact_query(data).is_colliding(pairs).sum())
        for name, threshold in (("rough_terrain", -1.5), ("ramp", 2.0)):
            if y >= threshold and name not in milestones:
                milestones[name] = round(step * dt, 2)
                if viewer:
                    print(f"{name}  {step * dt:.2f} s", flush=True)
        inside = np.all(np.abs(pose[:2] - center[:2]) <= platform.size[:2])
        upright = 1 - 2 * (qx * qx + qy * qy) > 0.9
        at_target = np.linalg.norm(pose[:2] - env.state.info["pose_commands"][0, :2]) <= 0.35
        on_final_leg = active_index == len(env.cfg.bonus_zones)
        if on_final_leg and inside and upright and z > top + 0.12 and supports >= 2 and at_target:
            if hold == 0:
                first_held = step
            hold += 1
        else:
            hold = 0
        if viewer and step % 20 == 0:
            # The WSLg software renderer is slower than the 100 Hz physics loop.
            viewer.render()
        if viewer:
            time.sleep(max(0, dt - (time.monotonic() - tick)))
        if hold * dt >= 1.0:
            success = True
            reason = "held_on_2026_platform"
            milestones["platform_hold_start"] = round(first_held * dt, 2)
            break
    return {
        "success": success,
        "reason": reason,
        "env": task,
        "bonus_entries": bonus_entries,
        "bonus_score": bonus_score,
        "seed": seed,
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "start_xyz_m": start_xyz,
        "last_xyz_m": pose[:3].tolist(),
        "platform_top_m": float(top),
        "feet_on_platform": supports,
        "continuous_hold_s": round(hold * dt, 2),
        "elapsed_sim_s": round(step * dt, 2),
        "milestones_sim_s": milestones,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--render", action="store_true", help="show the live simulation")
    parser.add_argument("--waypoints", action="store_true", help="visit Bonus-02 and Bonus-05 before the platform")
    parser.add_argument("--report", type=Path, help="save the measured result as JSON")
    args = parser.parse_args()
    result = verify(args.seed, args.render, args.waypoints)
    report = json.dumps(result, ensure_ascii=False, indent=2)
    print(report, flush=True)
    if args.report:
        args.report.write_text(report + "\n", encoding="utf-8")
    raise SystemExit(0 if result["success"] else 1)
