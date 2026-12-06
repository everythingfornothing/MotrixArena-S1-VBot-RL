"""Experiment R Stage 2: continue Stage 1 checkpoint on 0.5x medium + 1.0x full rough with regional spawns."""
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
from I_rough_375.curriculum import MixedTerrainBatch
from K_foot_contacts.curriculum import read
from P_bumper_clearance.reward_audit import RewardAudit
from R.environment import (
    ACTION_FILTER_ALPHA,
    HIP_ACTION_CLIP,
    LEG_ACTION_CLIP,
    REnv,
    RRegionalEnv,
    STAGE2_Y_BOUNDS,
    validate_regional_batch,
)
from R.evaluation import evaluate_full_batch, evaluate_gait_stage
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
    validate_start_spawns,
)
from R.reward import (
    ADDITIONAL_TERMS,
    FOOT_CLEARANCE_CAP_M,
    POSTURE_FULL_DEG,
    POSTURE_ZERO_DEG,
    R_WEIGHTS,
    r_reward_components,
)
from R.scenes import stage_scene
from run import HERE, ROLLOUT, build_agent, make_environment, write_json


DEFAULT_PARENT = HERE / "R/results/stage1_20261204-222114"
STAGE2_NUM_ENVS = 1024
MEDIUM_ENVS = 256
MEDIUM_HEIGHT = 0.50
FULL_SPAWN_COUNTS = dict(start=320, rough_front=256, rough_bottleneck=192)
STAGE2_UPDATES = 150
CHECK_INTERVAL = 50


def build_stage2_training(variant, num_envs, results, *, model_file, parent_run, updates, full_spawn_counts):
    medium_scene, full_scene = model_file
    full_envs_count = sum(full_spawn_counts.values())
    if num_envs != MEDIUM_ENVS + full_envs_count:
        raise ValueError(f"Expected {MEDIUM_ENVS + full_envs_count} total envs, got {num_envs}")

    medium_cls = partial(
        REnv,
        threshold=Q_CLEARANCE_THRESHOLD_M,
        spawn_x_offsets_m=FRESH_START_X_OFFSETS_M,
        spawn_y_offsets_m=FRESH_START_Y_OFFSETS_M,
    )
    full_cls = partial(
        RRegionalEnv,
        threshold=Q_CLEARANCE_THRESHOLD_M,
        spawn_counts=full_spawn_counts,
        spawn_x_offsets_m=FRESH_START_X_OFFSETS_M,
        spawn_y_offsets_m=FRESH_START_Y_OFFSETS_M,
    )
    medium_env = make_environment(
        variant, MEDIUM_ENVS, model_file=str(medium_scene), reward_fn=r_reward_components, env_cls=medium_cls
    )
    full_env = make_environment(
        variant, full_envs_count, model_file=str(full_scene), reward_fn=r_reward_components, env_cls=full_cls
    )
    batch = MixedTerrainBatch(FootForceWrapper(medium_env), FootForceWrapper(full_env))

    settings = read(parent_run / "training/config.json")["training"]
    settings["max_env_steps"] = num_envs * ROLLOUT * updates
    settings["check_point_interval"] = 0
    with evaluation_rng():
        med_val = validate_start_spawns(medium_env)
        full_val = validate_regional_batch(full_env)
        agent, cfg = build_agent(variant, batch, results, model_overrides=settings)

    if batch.device.type != "cuda":
        raise RuntimeError(f"Expected CUDA training, found {batch.device}")
    if batch.observation_space.shape != (OLD_DIM + FORCE_DIM,):
        raise RuntimeError(f"Expected 332-dim observations, got {batch.observation_space.shape}")
    agent.checkpoint_modules["scheduler"] = agent.scheduler

    med_audit = results / "audit_medium_050"
    full_audit = results / "audit_full_100"
    med_audit.mkdir(parents=True, exist_ok=True)
    full_audit.mkdir(parents=True, exist_ok=True)
    medium_env.reward_audit = RewardAudit(
        med_audit, MEDIUM_ENVS, cfg.rollouts, cfg.discount_factor, medium_env.cfg.ctrl_dt,
        additional_terms=ADDITIONAL_TERMS,
    )
    full_env.reward_audit = RewardAudit(
        full_audit, full_envs_count, cfg.rollouts, cfg.discount_factor, full_env.cfg.ctrl_dt,
        additional_terms=ADDITIONAL_TERMS,
    )
    write_json(results / "spawn_validation.json", dict(medium_050=med_val, full_100=full_val))
    print(
        f"[R Stage2] CPU threads={_CPU_COUNT}, device={batch.device}, obs={batch.observation_space.shape}, "
        f"medium_050={MEDIUM_ENVS}, full_100={full_spawn_counts}",
        flush=True,
    )
    return (medium_env, full_env), batch, agent, cfg


def verify_stage2_restore(agent, root, checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.keys() != agent.checkpoint_modules.keys() or saved["state_preprocessor"]["running_mean"].shape != (332,):
        raise RuntimeError("Expected a complete 332-dim Stage 1 checkpoint with scheduler")
    for name, module in agent.checkpoint_modules.items():
        if not state_matches(module.state_dict(), saved[name]):
            raise RuntimeError(f"Failed to restore {name} exactly from Stage 1")
    info = dict(
        modules=sorted(saved),
        observation_dim=OLD_DIM + FORCE_DIM,
        initial_learning_rate=agent.optimizer.param_groups[0]["lr"],
        action_std=agent.models["policy"].log_std_parameter.detach().exp().cpu().tolist(),
    )
    write_json(root / "continuation_validation.json", info)
    print(
        f"[R Stage2] Restored exact Stage 1 checkpoint: lr={info['initial_learning_rate']:.6f}, "
        f"mean_std={float(np.mean(info['action_std'])):.3f}",
        flush=True,
    )


def _eval_worker(checkpoint, target, height_fraction, seed, num_envs, fixed_starts, rayon_threads, save_video, label):
    return evaluate_full_batch(
        checkpoint,
        target,
        height_fraction=height_fraction,
        seed=seed,
        num_envs=num_envs,
        fixed_starts=fixed_starts,
        rayon_threads=rayon_threads,
        save_video=save_video,
        video_label=label,
    )


def assess_milestone(checkpoint, update, root):
    """Fast milestone check on original 1.0x START (16), original 1.0x rough (16), and flat 8s (16)."""
    target = root / f"milestone_{update:03d}"
    target.mkdir(parents=True, exist_ok=True)
    _, fixed_rough, _ = load_eval_banks()
    orig_start = evaluate_full_batch(
        checkpoint, target / "orig_start_2026", height_fraction=1.0, seed=2026, num_envs=16
    )
    orig_rough16 = evaluate_full_batch(
        checkpoint, target / "orig_rough_16", height_fraction=1.0, seed=ROUGH_SEED, num_envs=16,
        fixed_starts=fixed_rough[:16],
    )
    flat_8s = evaluate_gait_stage(checkpoint, height_fraction=0.0, seed=2026, num_envs=16, duration_s=8.0)
    write_json(target / "flat_8s.json", flat_8s)

    scores = dict(
        orig_start_entered=orig_start["entered_rough"],
        orig_start_1m=orig_start["depth_1m"],
        orig_start_2m=orig_start["to_2m"],
        orig_start_3m=orig_start["to_3m"],
        orig_start_ramp=orig_start["reached_ramp"],
        orig_start_success=orig_start["success"],
        orig_start_med_y=orig_start["median_max_y_m"],
        orig_rough16_2m=orig_rough16["to_2m"],
        orig_rough16_3m=orig_rough16["to_3m"],
        orig_rough16_ramp=orig_rough16["reached_ramp"],
        orig_rough16_success=orig_rough16["success"],
        orig_rough16_med_gain=orig_rough16["median_forward_gain_m"],
        flat_passed=flat_8s["passed_walking"],
        flat_diag2=flat_8s["gait"]["diag_2_fraction"],
        flat_pace=flat_8s["gait"]["ipsi_pace_fraction"],
        flat_lift_p95_cm=flat_8s["gait"]["swing_lift_p95_cm"],
        flat_clip=flat_8s["gait"]["action_clipped_fraction"],
    )
    return scores, False


def final_evaluation(root):
    """Parallel full evaluation across 64 START (1.0x), 64 rough (1.0x), 16 medium (0.5x), and 16 flat 8s."""
    checks = read(root / "training/checks.json")
    checkpoint = root / "training" / checks[-1]["checkpoint"]
    eval_dir = root / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    # 1. Flat 8s sanity check
    flat_8s = evaluate_gait_stage(
        checkpoint, height_fraction=0.0, seed=2026, num_envs=16, duration_s=8.0,
        save_video_dir=eval_dir / "flat_8s", video_label="R Stage2 flat 8s",
    )
    write_json(eval_dir / "flat_8s.json", flat_8s)

    # 2. Full 40s parallel evaluation across 10 physical CPU cores
    start_ref, fixed_rough, _ = load_eval_banks()
    cpu_total = int(_CPU_COUNT)
    jobs = [
        ("medium_050_2026", MEDIUM_HEIGHT, 2026, 16, None, True, "R Stage2 medium 0.5x"),
        ("orig_rough", 1.0, ROUGH_SEED, len(fixed_rough), fixed_rough, True, "R Stage2 orig rough"),
        *[
            (f"orig_start_{seed}", 1.0, seed, len(start_ref[seed]), None, seed == 2026, f"R Stage2 orig START {seed}")
            for seed in EVAL_SEEDS
        ],
    ]
    workers = min(len(jobs), max(1, cpu_total // 2))
    threads_per_worker = max(1, cpu_total // workers)
    results_map = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        futures = {
            name: pool.submit(
                _eval_worker,
                checkpoint,
                eval_dir / name,
                hf,
                seed,
                n_envs,
                fixed,
                threads_per_worker,
                save_vid,
                label,
            )
            for name, hf, seed, n_envs, fixed, save_vid, label in jobs
        }
        for name, fut in futures.items():
            results_map[name] = fut.result()

    orig_start_eps = [ep for seed in EVAL_SEEDS for ep in results_map[f"orig_start_{seed}"]["episodes"]]
    orig_start_64 = dict(
        count=len(orig_start_eps),
        entered_rough=sum(r["max_y_m"] >= -1.5 for r in orig_start_eps),
        depth_1m=sum(r["max_y_m"] >= -0.5 for r in orig_start_eps),
        to_2m=sum(r["max_y_m"] >= 0.5 for r in orig_start_eps),
        to_3m=sum(r["max_y_m"] >= 1.5 for r in orig_start_eps),
        reached_ramp=sum(r["max_y_m"] >= 2.0 for r in orig_start_eps),
        success=sum(r["success"] for r in orig_start_eps),
        falls=sum(r["fell"] for r in orig_start_eps),
        timeouts=sum(r["timed_out"] for r in orig_start_eps),
        median_max_y_m=float(np.median([r["max_y_m"] for r in orig_start_eps])),
        median_forward_gain_m=float(np.median([r["forward_gain_m"] for r in orig_start_eps])),
        gait_seed2026=results_map["orig_start_2026"]["gait"],
    )
    orig_rough_64 = {k: v for k, v in results_map["orig_rough"].items() if k != "episodes"}
    # Also compute crossed-from-before 2m line on the 49 starts that begin before y=0.5m
    rough_eps = results_map["orig_rough"]["episodes"]
    eligible_2m = [r for r in rough_eps if r["start_xyz"][1] < 0.5]
    orig_rough_64["crossed_2m_from_before"] = dict(
        eligible=len(eligible_2m),
        crossed=sum(r["max_y_m"] >= 0.5 for r in eligible_2m),
    )

    medium_summary = {k: v for k, v in results_map["medium_050_2026"].items() if k != "episodes"}
    cfg = read(root / "config.json")
    parent_path = HERE / cfg["parent_run"] / "summary.json"
    parent_summary = read(parent_path).get("original_1x_zero_shot") if parent_path.is_file() else None

    summary = dict(
        checkpoint=str(checkpoint.relative_to(root)),
        updates=checks[-1]["update"],
        flat_8s={k: v for k, v in flat_8s.items() if k != "episodes"},
        medium_050_40s=medium_summary,
        original_1x=dict(start_64=orig_start_64, rough_64=orig_rough_64),
        stage1_zero_shot_reference=parent_summary,
    )
    write_json(root / "summary.json", summary)
    print(f"[R Stage2] Final evaluation complete: {root / 'summary.json'}", flush=True)
    return summary


def train(root, *, parent=DEFAULT_PARENT, updates=STAGE2_UPDATES, interval=CHECK_INTERVAL, skip_final_eval=False):
    parent = parent.resolve()
    parent_checks = read(parent / "training/checks.json")
    checkpoint = parent / "training" / parent_checks[-1]["checkpoint"]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Stage 1 checkpoint not found: {checkpoint}")

    root.mkdir(parents=True)
    cfg = dict(
        experiment="R_stage2",
        parent_run=str(parent.relative_to(HERE)),
        parent_checkpoint=str(checkpoint.relative_to(HERE)),
        parent_checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        updates=updates,
        check_interval=interval,
        cpu_threads=int(_CPU_COUNT),
        num_envs=STAGE2_NUM_ENVS,
        medium_envs=MEDIUM_ENVS,
        medium_height_fraction=MEDIUM_HEIGHT,
        full_spawn_counts=FULL_SPAWN_COUNTS,
        full_y_bounds=STAGE2_Y_BOUNDS,
        observation_dim=OLD_DIM + FORCE_DIM,
        action_scale=0.25,
        hip_action_clip=HIP_ACTION_CLIP,
        leg_action_clip=LEG_ACTION_CLIP,
        action_filter_alpha=ACTION_FILTER_ALPHA,
        posture_gate_deg=[POSTURE_FULL_DEG, POSTURE_ZERO_DEG],
        foot_clearance_cap_m=FOOT_CLEARANCE_CAP_M,
        reward_weights=R_WEIGHTS,
        model=FRESH_MODEL,
    )
    write_json(root / "config.json", cfg)
    with stage_scene(MEDIUM_HEIGHT) as medium_scene, stage_scene(1.0) as full_scene:
        train_checkpoints(
            root / "training",
            checkpoint,
            (medium_scene, full_scene),
            cfg,
            partial(assess_milestone, root=root),
            build_training=partial(
                build_stage2_training,
                parent_run=parent,
                updates=updates,
                full_spawn_counts=FULL_SPAWN_COUNTS,
            ),
            num_envs=STAGE2_NUM_ENVS,
            stop_after_updates=updates,
            assessment_interval=interval,
            on_resume=partial(verify_stage2_restore, root=root, checkpoint=checkpoint),
        )
    if not skip_final_eval:
        final_evaluation(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--parent", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--updates", type=int, default=STAGE2_UPDATES)
    parser.add_argument("--interval", type=int, default=CHECK_INTERVAL)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--skip-final-eval", action="store_true")
    args = parser.parse_args()
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    root = (args.results or HERE / "R/results" / f"stage2_{stamp}").resolve()
    if args.evaluate_only:
        final_evaluation(root)
    else:
        train(root, parent=args.parent, updates=args.updates, interval=args.interval,
              skip_final_eval=args.skip_final_eval)


if __name__ == "__main__":
    main()
