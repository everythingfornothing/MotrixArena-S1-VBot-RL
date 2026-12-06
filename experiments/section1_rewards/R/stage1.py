"""Experiment R Stage 1: train clean diagonal trot + high clearance from scratch on flat + 0.25x rough."""
import os
import sys

# Use all physical CPU cores (10C/20T i9-10900X benchmarks 23% faster at 10 than 20 due to HT contention).
_LOGICAL_CPUS = os.cpu_count() or 1
_PHYSICAL_CORES = max(1, _LOGICAL_CPUS // 2) if _LOGICAL_CPUS >= 16 else _LOGICAL_CPUS
_CPU_COUNT = str(_PHYSICAL_CORES)
for _var in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, _CPU_COUNT)

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch

# Allow running directly as `python R/stage1.py` from experiments/section1_rewards or repo root.
_EXP_ROOT = Path(__file__).resolve().parents[1]
if str(_EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXP_ROOT))

torch.set_num_threads(int(_CPU_COUNT))

from H_terrain_curriculum.curriculum import VARIANT, evaluation_rng, train_checkpoints
from I_rough_375.curriculum import MixedTerrainBatch
from K_foot_contacts.curriculum import read
from P_bumper_clearance.reward_audit import RewardAudit
from R.environment import ACTION_FILTER_ALPHA, HIP_ACTION_CLIP, LEG_ACTION_CLIP, REnv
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


STAGE1_NUM_ENVS = 1024
STAGE1_FLAT_ENVS = 512
STAGE1_SHALLOW_ENVS = 512
SHALLOW_HEIGHT = 0.25
STAGE1_UPDATES = 100
CHECK_INTERVAL = 25


def build_stage1_training(variant, num_envs, results, *, model_file, updates):
    flat_scene, shallow_scene = model_file
    if num_envs != STAGE1_NUM_ENVS:
        raise ValueError(f"Expected {STAGE1_NUM_ENVS} total environments, got {num_envs}")
    env_cls = partial(
        REnv,
        threshold=Q_CLEARANCE_THRESHOLD_M,
        spawn_x_offsets_m=FRESH_START_X_OFFSETS_M,
        spawn_y_offsets_m=FRESH_START_Y_OFFSETS_M,
    )
    flat_env = make_environment(
        variant, STAGE1_FLAT_ENVS, model_file=str(flat_scene), reward_fn=r_reward_components, env_cls=env_cls
    )
    shallow_env = make_environment(
        variant, STAGE1_SHALLOW_ENVS, model_file=str(shallow_scene), reward_fn=r_reward_components, env_cls=env_cls
    )
    batch = MixedTerrainBatch(FootForceWrapper(flat_env), FootForceWrapper(shallow_env))
    overrides = {
        **FRESH_MODEL,
        "check_point_interval": 0,
        "max_env_steps": num_envs * ROLLOUT * updates,
    }
    with evaluation_rng():
        flat_checks = validate_start_spawns(flat_env)
        shallow_checks = validate_start_spawns(shallow_env)
        agent, cfg = build_agent(variant, batch, results, model_overrides=overrides)

    if batch.device.type != "cuda":
        raise RuntimeError(f"Expected CUDA training, found {batch.device}")
    if batch.observation_space.shape != (OLD_DIM + FORCE_DIM,):
        raise RuntimeError(f"Expected 332-dim observations, got {batch.observation_space.shape}")
    agent.checkpoint_modules["scheduler"] = agent.scheduler

    flat_audit_dir = results / "audit_flat"
    shallow_audit_dir = results / "audit_shallow"
    flat_audit_dir.mkdir(parents=True, exist_ok=True)
    shallow_audit_dir.mkdir(parents=True, exist_ok=True)
    flat_env.reward_audit = RewardAudit(
        flat_audit_dir, STAGE1_FLAT_ENVS, cfg.rollouts, cfg.discount_factor, flat_env.cfg.ctrl_dt,
        additional_terms=ADDITIONAL_TERMS,
    )
    shallow_env.reward_audit = RewardAudit(
        shallow_audit_dir, STAGE1_SHALLOW_ENVS, cfg.rollouts, cfg.discount_factor, shallow_env.cfg.ctrl_dt,
        additional_terms=ADDITIONAL_TERMS,
    )
    write_json(results / "spawn_validation.json", dict(flat=flat_checks, shallow=shallow_checks))
    print(
        f"[R Stage1] CPU threads={_CPU_COUNT}, device={batch.device}, obs={batch.observation_space.shape}, "
        f"action_low={batch.action_space.low.tolist()[:3]}, action_high={batch.action_space.high.tolist()[:3]}, "
        f"init_std={agent.models['policy'].log_std_parameter.exp().mean().item():.3f}",
        flush=True,
    )
    return (flat_env, shallow_env), batch, agent, cfg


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


def assess_checkpoint(checkpoint, update, root):
    """Run deterministic flat & shallow 8s gait checks at each milestone."""
    target = root / f"milestone_{update:03d}"
    target.mkdir(parents=True, exist_ok=True)
    flat = evaluate_gait_stage(checkpoint, height_fraction=0.0, seed=2026, num_envs=16, duration_s=8.0)
    shallow = evaluate_gait_stage(checkpoint, height_fraction=SHALLOW_HEIGHT, seed=2026, num_envs=16, duration_s=8.0)
    write_json(target / "flat_8s.json", flat)
    write_json(target / "shallow_8s.json", shallow)
    fg, sg = flat["gait"], shallow["gait"]
    scores = dict(
        flat_survived=flat["survived"],
        flat_passed=flat["passed_walking"],
        flat_fwd_mps=fg["mean_forward_mps"],
        flat_diag2=fg["diag_2_fraction"],
        flat_pace=fg["ipsi_pace_fraction"],
        flat_bound=fg["pair_bound_fraction"],
        flat_diag_corr=fg["foot_z_diag_corr"],
        flat_ipsi_corr=fg["foot_z_ipsi_corr"],
        flat_lr_corr=fg["foot_z_lr_corr"],
        flat_lift_cm=fg["swing_lift_mean_cm"],
        flat_lift_p95_cm=fg["swing_lift_p95_cm"],
        flat_clip=fg["action_clipped_fraction"],
        shallow_survived=shallow["survived"],
        shallow_passed=shallow["passed_walking"],
        shallow_lift_cm=sg["swing_lift_mean_cm"],
        shallow_diag_corr=sg["foot_z_diag_corr"],
    )
    return scores, False


def final_evaluation(root):
    """Run final Stage 1 verification across flat, shallow, and zero-shot 1.0x rough in parallel."""
    checks = read(root / "training/checks.json")
    checkpoint = root / "training" / checks[-1]["checkpoint"]
    eval_dir = root / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    # 1. Flat 8s + Shallow 8s with representative replays (reuse if already generated)
    if (eval_dir / "flat_8s.json").is_file() and any((eval_dir / "flat_8s/replays").glob("*.mp4")):
        flat_8s = read(eval_dir / "flat_8s.json")
    else:
        flat_8s = evaluate_gait_stage(
            checkpoint,
            height_fraction=0.0,
            seed=2026,
            num_envs=16,
            duration_s=8.0,
            save_video_dir=eval_dir / "flat_8s",
            video_label="R Stage1 flat 8s",
        )
        write_json(eval_dir / "flat_8s.json", flat_8s)
    if (eval_dir / "shallow_8s.json").is_file() and any((eval_dir / "shallow_8s/replays").glob("*.mp4")):
        shallow_8s = read(eval_dir / "shallow_8s.json")
    else:
        shallow_8s = evaluate_gait_stage(
            checkpoint,
            height_fraction=SHALLOW_HEIGHT,
            seed=2026,
            num_envs=16,
            duration_s=8.0,
            save_video_dir=eval_dir / "shallow_8s",
            video_label="R Stage1 shallow 8s",
        )
        write_json(eval_dir / "shallow_8s.json", shallow_8s)

    # 2. Full 40s shallow + zero-shot original 1.0x (4 START seeds + rough seed) in parallel across all 20 CPU cores.
    start_ref, fixed_rough, _ = load_eval_banks()
    cpu_total = int(_CPU_COUNT)
    jobs = [
        ("shallow_start_2026", SHALLOW_HEIGHT, 2026, 16, None, True, "R Stage1 shallow 40s"),
        ("orig_rough", 1.0, ROUGH_SEED, len(fixed_rough), fixed_rough, True, "R Stage1 orig rough"),
        *[
            (f"orig_start_{seed}", 1.0, seed, len(start_ref[seed]), None, seed == 2026, f"R Stage1 orig START {seed}")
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
    orig_start_summary = dict(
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
    )
    orig_rough_summary = {k: v for k, v in results_map["orig_rough"].items() if k != "episodes"}
    shallow_40s_summary = {k: v for k, v in results_map["shallow_start_2026"].items() if k != "episodes"}

    summary = dict(
        checkpoint=str(checkpoint.relative_to(root)),
        updates=checks[-1]["update"],
        flat_8s={k: v for k, v in flat_8s.items() if k != "episodes"},
        shallow_8s={k: v for k, v in shallow_8s.items() if k != "episodes"},
        shallow_40s=shallow_40s_summary,
        original_1x_zero_shot=dict(start_64=orig_start_summary, rough_64=orig_rough_summary),
    )
    write_json(root / "summary.json", summary)
    print(f"[R Stage1] Final evaluation complete: {root / 'summary.json'}", flush=True)
    return summary


def train(root, *, updates=STAGE1_UPDATES, interval=CHECK_INTERVAL, skip_final_eval=False):
    root.mkdir(parents=True)
    cfg = dict(
        experiment="R_stage1",
        updates=updates,
        check_interval=interval,
        cpu_threads=int(_CPU_COUNT),
        num_envs=STAGE1_NUM_ENVS,
        flat_envs=STAGE1_FLAT_ENVS,
        shallow_envs=STAGE1_SHALLOW_ENVS,
        shallow_height_fraction=SHALLOW_HEIGHT,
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
    with stage_scene(0.0) as flat_scene, stage_scene(SHALLOW_HEIGHT) as shallow_scene:
        train_checkpoints(
            root / "training",
            None,
            (flat_scene, shallow_scene),
            cfg,
            partial(assess_checkpoint, root=root),
            build_training=partial(build_stage1_training, updates=updates),
            num_envs=STAGE1_NUM_ENVS,
            stop_after_updates=updates,
            assessment_interval=interval,
        )
    if not skip_final_eval:
        final_evaluation(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--updates", type=int, default=STAGE1_UPDATES)
    parser.add_argument("--interval", type=int, default=CHECK_INTERVAL)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--skip-final-eval", action="store_true")
    args = parser.parse_args()
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    root = (args.results or HERE / "R/results" / f"stage1_{stamp}").resolve()
    if args.evaluate_only:
        final_evaluation(root)
    else:
        train(root, updates=args.updates, interval=args.interval, skip_final_eval=args.skip_final_eval)


if __name__ == "__main__":
    main()
