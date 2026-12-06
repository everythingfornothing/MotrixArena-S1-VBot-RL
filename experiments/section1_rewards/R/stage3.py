"""Experiment R Stage 3: train 1.0s continuous platform stable-stop on 100% original 1.0x course."""
import os
import sys

# Use all 10 physical CPU cores (benchmarked 23% faster than 20 HT threads on i9-10900X).
_LOGICAL_CPUS = os.cpu_count() or 1
_PHYSICAL_CORES = max(1, _LOGICAL_CPUS // 2) if _LOGICAL_CPUS >= 16 else _LOGICAL_CPUS
_CPU_COUNT = str(_PHYSICAL_CORES)
for _var in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, _CPU_COUNT)

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch

_EXP_ROOT = Path(__file__).resolve().parents[1]
if str(_EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXP_ROOT))

torch.set_num_threads(int(_CPU_COUNT))

from H_terrain_curriculum.curriculum import VARIANT, evaluation_rng, train_checkpoints
from K_foot_contacts.curriculum import read
from P_bumper_clearance.reward_audit import RewardAudit
from R.environment import (
    ACTION_FILTER_ALPHA,
    HIP_ACTION_CLIP,
    LEG_ACTION_CLIP,
    RStopRegionalEnv,
    STAGE3_SPAWN_COUNTS,
    validate_regional_batch,
)
from R.evaluation import evaluate_stop_batch
from R.observations import (
    EVAL_SEEDS,
    FORCE_DIM,
    FRESH_MODEL,
    FRESH_START_X_OFFSETS_M,
    FRESH_START_Y_OFFSETS_M,
    OLD_DIM,
    Q_CLEARANCE_THRESHOLD_M,
    ROUGH_SEED,
    FootForceWrapper,
    load_eval_banks,
    state_matches,
)
from R.reward import (
    FOOT_CLEARANCE_CAP_M,
    POSTURE_FULL_DEG,
    POSTURE_ZERO_DEG,
    R_WEIGHTS,
    STOP_ADDITIONAL_TERMS,
    STOP_WEIGHTS,
    r_reward_components,
)
from R.scenes import stage_scene
from run import HERE, ROLLOUT, build_agent, make_environment, write_json


DEFAULT_PARENT = HERE / "R/results/stage2_20261205-092627"
STAGE3_NUM_ENVS = 1024
STAGE3_UPDATES = 150
CHECK_INTERVAL = 50
TOP_SEED = 90715


def heldout_banks():
    return load_eval_banks()


def build_stage3_training(variant, num_envs, results, *, model_file, parent_run, updates, spawn_counts):
    if sum(spawn_counts.values()) != num_envs:
        raise ValueError(f"Spawn counts sum to {sum(spawn_counts.values())}, expected {num_envs}")
    env_cls = partial(
        RStopRegionalEnv,
        threshold=Q_CLEARANCE_THRESHOLD_M,
        spawn_counts=spawn_counts,
        spawn_x_offsets_m=FRESH_START_X_OFFSETS_M,
        spawn_y_offsets_m=FRESH_START_Y_OFFSETS_M,
    )
    env = make_environment(
        variant, num_envs, model_file=str(model_file), reward_fn=r_reward_components, env_cls=env_cls
    )
    wrapped = FootForceWrapper(env)

    settings = read(parent_run / "training/config.json")["training"]
    settings["max_env_steps"] = num_envs * ROLLOUT * updates
    settings["check_point_interval"] = 0
    with evaluation_rng():
        validation = validate_regional_batch(env)
        agent, cfg = build_agent(variant, wrapped, results, model_overrides=settings)

    if wrapped.device.type != "cuda":
        raise RuntimeError(f"Expected CUDA training, found {wrapped.device}")
    if wrapped.observation_space.shape != (OLD_DIM + FORCE_DIM,):
        raise RuntimeError(f"Expected 332-dim observations, got {wrapped.observation_space.shape}")
    agent.checkpoint_modules["scheduler"] = agent.scheduler

    env.reward_audit = RewardAudit(
        results, num_envs, cfg.rollouts, cfg.discount_factor, env.cfg.ctrl_dt,
        additional_terms=STOP_ADDITIONAL_TERMS,
    )
    write_json(results / "spawn_validation.json", validation)
    print(
        f"[R Stage3] CPU threads={_CPU_COUNT}, device={wrapped.device}, obs={wrapped.observation_space.shape}, "
        f"stop_at_goal={env.cfg.stop_at_goal}, spawns={spawn_counts}",
        flush=True,
    )
    return (env,), wrapped, agent, cfg


def verify_stage3_restore(agent, root, checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.keys() != agent.checkpoint_modules.keys() or saved["state_preprocessor"]["running_mean"].shape != (332,):
        raise RuntimeError("Expected a complete 332-dim Stage 2 checkpoint with scheduler")
    for name, module in agent.checkpoint_modules.items():
        if not state_matches(module.state_dict(), saved[name]):
            raise RuntimeError(f"Failed to restore {name} exactly from Stage 2")
    info = dict(
        modules=sorted(saved),
        observation_dim=OLD_DIM + FORCE_DIM,
        initial_learning_rate=agent.optimizer.param_groups[0]["lr"],
        action_std=agent.models["policy"].log_std_parameter.detach().exp().cpu().tolist(),
    )
    write_json(root / "continuation_validation.json", info)
    print(
        f"[R Stage3] Restored exact Stage 2 checkpoint: lr={info['initial_learning_rate']:.6f}, "
        f"mean_std={float(np.mean(info['action_std'])):.3f}",
        flush=True,
    )


def _stop_worker(checkpoint, target, seed, num_envs, fixed_starts, rayon_threads, save_video, label):
    return evaluate_stop_batch(
        checkpoint,
        target,
        height_fraction=1.0,
        seed=seed,
        num_envs=num_envs,
        fixed_starts=fixed_starts,
        rayon_threads=rayon_threads,
        save_video=save_video,
        video_label=label,
    )


def assess_milestone(checkpoint, update, root):
    """Track 1.0s stable-stop progress on 16 top starts and 16 full START starts."""
    target = root / f"milestone_{update:03d}"
    target.mkdir(parents=True, exist_ok=True)
    _, _, fixed_top = heldout_banks()
    top16 = evaluate_stop_batch(
        checkpoint, target / "top_16", height_fraction=1.0, seed=TOP_SEED, num_envs=16, fixed_starts=fixed_top[:16]
    )
    start16 = evaluate_stop_batch(
        checkpoint, target / "start_2026", height_fraction=1.0, seed=2026, num_envs=16
    )
    return dict(
        top16_entered_zone=top16["entered_stop_zone"],
        top16_hold_01s=top16["hold_01s"],
        top16_hold_05s=top16["hold_05s"],
        top16_stable_1s=top16["success_stable_1s"],
        top16_max_hold_s=top16["max_hold_s"],
        top16_zone_gyro=top16["stop_zone_median_gyro_rad_s"],
        top16_zone_linvel=top16["stop_zone_median_linvel_mps"],
        start16_to_3m=start16["to_3m"],
        start16_ramp=start16["reached_ramp"],
        start16_entered_zone=start16["entered_stop_zone"],
        start16_hold_01s=start16["hold_01s"],
        start16_stable_1s=start16["success_stable_1s"],
        start16_max_hold_s=start16["max_hold_s"],
        start16_zone_gyro=start16["stop_zone_median_gyro_rad_s"],
    ), False


def _aggregate_start_64(results_map):
    eps = [ep for seed in EVAL_SEEDS for ep in results_map[f"orig_start_{seed}"]["episodes"]]
    holds = np.array([r["longest_stable_s"] for r in eps], dtype=float)
    gyros = [r["stop_zone_median_gyro_rad_s"] for r in eps if r["stop_zone_median_gyro_rad_s"] is not None]
    lins = [r["stop_zone_median_linvel_mps"] for r in eps if r["stop_zone_median_linvel_mps"] is not None]
    return dict(
        count=len(eps),
        entered_rough=sum(r["max_y_m"] >= -1.5 for r in eps),
        depth_1m=sum(r["max_y_m"] >= -0.5 for r in eps),
        to_2m=sum(r["max_y_m"] >= 0.5 for r in eps),
        to_3m=sum(r["max_y_m"] >= 1.5 for r in eps),
        reached_ramp=sum(r["max_y_m"] >= 2.0 for r in eps),
        entered_stop_zone=sum(r["entered_stop_zone"] for r in eps),
        hold_01s=int((holds >= 0.1).sum()),
        hold_05s=int((holds >= 0.5).sum()),
        success_stable_1s=sum(r["success"] for r in eps),
        max_hold_s=float(holds.max()) if len(holds) else 0.0,
        median_hold_s=float(np.median(holds)) if len(holds) else 0.0,
        stop_zone_median_gyro_rad_s=float(np.median(gyros)) if gyros else None,
        stop_zone_median_linvel_mps=float(np.median(lins)) if lins else None,
        falls=sum(r["fell"] for r in eps),
        timeouts=sum(r["timed_out"] for r in eps),
        median_max_y_m=float(np.median([r["max_y_m"] for r in eps])),
        median_forward_gain_m=float(np.median([r["forward_gain_m"] for r in eps])),
        gait_seed2026=results_map["orig_start_2026"]["gait"],
    )


def final_evaluation(root):
    """Parallel full evaluation on 64 START + 64 top + 64 rough under formal 1.0s stable-stop rule."""
    checks = read(root / "training/checks.json")
    checkpoint = root / "training" / checks[-1]["checkpoint"]
    eval_dir = root / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    start_ref, fixed_rough, fixed_top = heldout_banks()
    cpu_total = int(_CPU_COUNT)
    jobs = [
        ("orig_top_64", TOP_SEED, len(fixed_top), fixed_top, True, "R Stage3 top 1s stop"),
        ("orig_rough_64", ROUGH_SEED, len(fixed_rough), fixed_rough, True, "R Stage3 rough 1s stop"),
        *[
            (f"orig_start_{seed}", seed, len(start_ref[seed]), None, seed == 2026, f"R Stage3 START {seed} 1s stop")
            for seed in EVAL_SEEDS
        ],
    ]
    workers = min(len(jobs), max(1, cpu_total // 2))
    threads_per_worker = max(1, cpu_total // workers)
    results_map = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        futures = {
            name: pool.submit(
                _stop_worker,
                checkpoint,
                eval_dir / name,
                seed,
                n_envs,
                fixed,
                threads_per_worker,
                save_vid,
                label,
            )
            for name, seed, n_envs, fixed, save_vid, label in jobs
        }
        for name, fut in futures.items():
            results_map[name] = fut.result()

    summary = dict(
        checkpoint=str(checkpoint.relative_to(root)),
        updates=checks[-1]["update"],
        success_rule="official_platform_stable_1.0s",
        original_1x=dict(
            start_64=_aggregate_start_64(results_map),
            top_64={k: v for k, v in results_map["orig_top_64"].items() if k != "episodes"},
            rough_64={k: v for k, v in results_map["orig_rough_64"].items() if k != "episodes"},
        ),
    )
    write_json(root / "summary.json", summary)
    print(f"[R Stage3] Final 1.0s stable-stop evaluation complete: {root / 'summary.json'}", flush=True)
    return summary


def train(root, *, parent=DEFAULT_PARENT, updates=STAGE3_UPDATES, interval=CHECK_INTERVAL, skip_final_eval=False):
    parent = parent.resolve()
    parent_checks = read(parent / "training/checks.json")
    checkpoint = parent / "training" / parent_checks[-1]["checkpoint"]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Stage 2 checkpoint not found: {checkpoint}")

    root.mkdir(parents=True)
    cfg = dict(
        experiment="R_stage3_stable_stop",
        parent_run=str(parent.relative_to(HERE)),
        parent_checkpoint=str(checkpoint.relative_to(HERE)),
        parent_checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        updates=updates,
        check_interval=interval,
        cpu_threads=int(_CPU_COUNT),
        num_envs=STAGE3_NUM_ENVS,
        terrain_height_fraction=1.0,
        spawn_counts=STAGE3_SPAWN_COUNTS,
        stop_at_goal=True,
        success_rule="official_platform_stable_1.0s",
        observation_dim=OLD_DIM + FORCE_DIM,
        action_scale=0.25,
        hip_action_clip=HIP_ACTION_CLIP,
        leg_action_clip=LEG_ACTION_CLIP,
        action_filter_alpha=ACTION_FILTER_ALPHA,
        posture_gate_deg=[POSTURE_FULL_DEG, POSTURE_ZERO_DEG],
        foot_clearance_cap_m=FOOT_CLEARANCE_CAP_M,
        reward_weights={**R_WEIGHTS, **STOP_WEIGHTS},
        model=FRESH_MODEL,
    )
    write_json(root / "config.json", cfg)
    with stage_scene(1.0) as full_scene:
        train_checkpoints(
            root / "training",
            checkpoint,
            full_scene,
            cfg,
            partial(assess_milestone, root=root),
            build_training=partial(
                build_stage3_training,
                parent_run=parent,
                updates=updates,
                spawn_counts=STAGE3_SPAWN_COUNTS,
            ),
            num_envs=STAGE3_NUM_ENVS,
            stop_after_updates=updates,
            assessment_interval=interval,
            on_resume=partial(verify_stage3_restore, root=root, checkpoint=checkpoint),
        )
    if not skip_final_eval:
        final_evaluation(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--parent", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--updates", type=int, default=STAGE3_UPDATES)
    parser.add_argument("--interval", type=int, default=CHECK_INTERVAL)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--skip-final-eval", action="store_true")
    args = parser.parse_args()
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    root = (args.results or HERE / "R/results" / f"stage3_{stamp}").resolve()
    if args.evaluate_only:
        final_evaluation(root)
    else:
        train(root, parent=args.parent, updates=args.updates, interval=args.interval,
              skip_final_eval=args.skip_final_eval)


if __name__ == "__main__":
    main()
