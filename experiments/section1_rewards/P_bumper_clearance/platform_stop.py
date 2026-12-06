"""Test terminal platform angular-speed shaping from Q+100 on matched starts."""
import argparse
import gc
import hashlib
import shutil
from datetime import datetime
from functools import partial
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import binomtest

from H_terrain_curriculum.curriculum import evaluation_rng, train_checkpoints
from K_foot_contacts.curriculum import read
from N_observation_history.experiment import EVAL_SEEDS, evaluate
from P_bumper_clearance.diagnose_segments import DRAW_SEED, probe, weights
from P_bumper_clearance.environment import BumperEnv
from P_bumper_clearance.segmented import COUNTS, HEIGHTS, build_training
from flat_stage import flat_approach_scene
from run import HERE, write_json


def angular_stop_cost(gyro, dt):
    excess = np.maximum(np.linalg.norm(gyro, axis=1) - 0.35, 0.0)
    return dt * excess / (1.0 + excess)


def metrics(rows):
    holds = np.array([r["longest_stable_s"] for r in rows])
    return dict(n=len(rows), stop_zone=sum(r["min_goal_m"] < .30 for r in rows),
                hold_01=int((holds >= .1).sum()), hold_05=int((holds >= .5).sum()),
                success=sum(r["success"] for r in rows), max_hold_s=float(holds.max()),
                rough_two=sum(r["max_y_m"] >= .5 for r in rows),
                rough_three=sum(r["max_y_m"] >= 1.5 for r in rows),
                ramp=sum(r["max_y_m"] >= 2.0 for r in rows))


def summarize(groups):
    return {key: metrics(rows) for key, rows in groups.items()}


def matched_groups(segmented, starts):
    return dict(top=[r for r in segmented if r["region"] == "top"],
                rough=[r for r in segmented if r["region"] == "rough"], start=starts)


def preserved_starts(new, old):
    if [(r["seed"], r["start"], r["start_xyz"]) for r in new] != [
            (r["seed"], r["start"], r["start_xyz"]) for r in old]:
        raise ValueError("Unpaired evaluation starts")


def decline(new, old, metric, threshold, *, below=False):
    comp = np.less if below else np.greater_equal
    a = comp([r[metric] for r in old], threshold)
    b = comp([r[metric] for r in new], threshold)
    lost, gained = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(lost, lost + gained, .5, alternative="greater").pvalue if lost + gained else 1.
    return dict(lost=lost, gained=gained, paired_p=p, clear_decline=bool(p < .05))


def run(source):
    diag = source / "diagnostics"
    checkpoint = weights(source, "Q100")
    if read(source / "config.json")["initial_p_update"] != 816 or checkpoint.stat().st_size == 0:
        raise ValueError("Expected Q+100 in the segmented Q series")
    threshold = read(source / "clearance/training/config.json")["threshold_m"]
    fixed = np.asarray(read(diag / "heldout_starts.json")["rough_then_top"])
    if fixed.shape != (128, 7):
        raise ValueError("Expected 64 rough and 64 top poses")
    reference = {}
    for name in ("Q100", "Q200"):
        if name == "Q200" and not weights(source, name).is_file():
            continue
        seg = read(diag / f"{name}_segmented_{DRAW_SEED}.json")
        starts = [r for seed in EVAL_SEEDS for r in read(diag / f"{name}_start_{seed}.json")]
        reference[name] = matched_groups(seg, starts)
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    folder = source / f"platform_stop_{stamp}"
    folder.mkdir()
    print(f"Platform stop branch: {folder}", flush=True)
    config = dict(reward_function="Q + platform-only negative dt * max(|gyro|-0.35,0)/(1+max(|gyro|-0.35,0))",
                  source=str(checkpoint.relative_to(HERE)), source_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  threshold_m=threshold, terrain_counts=COUNTS, terrain_height_fractions=HEIGHTS,
                  checkpoint_updates=[25,50,75,100], stop_decision_at=50,
                  continuation_rule="At 50, multiple top starts hold >=0.1s and sustained growth vs 25, or multiple successes. No clear paired decline in entry/rough progression (one-sided exact p<0.05).")
    write_json(folder / "config.json", config)
    history = {name: summarize(groups) for name, groups in reference.items()}
    envs = []

    def build_branch(*args, **kwargs):
        training = build_training(*args, **kwargs, threshold=threshold, platform_stop_cost=angular_stop_cost)
        envs.extend(training[0])
        return training

    def assess(weight, update):
        if update == 75:
            return dict(saved_only=True), False
        target = folder / f"added_{update:03d}"
        target.mkdir()
        with evaluation_rng():
            seg = probe(source, "platform stop +" + str(update), DRAW_SEED, threshold, fixed,
                        checkpoint=weight, top_replay_dir=target if update >= 50 else None)
            write_json(target / "segmented.json", seg)
            groups = matched_groups(seg, [])
            if update >= 50:
                for seed in EVAL_SEEDS:
                    evaluate(weight, "clearance", "original", None, seed, target, env_cls=partial(BumperEnv, threshold=threshold),
                             save_video=False)
                    rows = read(target / f"clearance/evaluation/original/{seed}/episodes.json")["episodes"]
                    groups["start"].extend(dict(r, seed=seed, min_goal_m=r["min_goal_xy_m"]) for r in rows)
            else:
                del groups["start"]
        for region, rows in groups.items():
            preserved_starts(rows, reference["Q100"][region])
        result = summarize(groups)
        result["shaping_samples"] = sum(env.platform_stop_samples for env in envs)
        result["shaping_cost_sum"] = sum(env.platform_stop_cost_sum for env in envs)
        if result["shaping_cost_sum"] <= 0:
            raise RuntimeError("Platform shaping did not activate during training")
        if update == 50:
            former = history[25]["top"]
            top = result["top"]
            growth = any(top[k] > former[k] for k in ("hold_01", "hold_05", "success"))
            growing = top["hold_01"] >= 2 and (growth or top["success"] >= 2)
            checks = {}
            for region, label, metric, bound in (
                ("top", "entry", "min_goal_m", .30), ("rough", "three", "max_y_m", 1.5),
                ("rough", "ramp", "max_y_m", 2.), ("start", "three", "max_y_m", 1.5),
                ("start", "ramp", "max_y_m", 2.)):
                checks[region + "_" + label] = decline(groups[region], reference["Q100"][region], metric, bound,
                                                       below=label == "entry")
            result["guard_checks"] = checks
            result["continue_to_100"] = growing and not any(v["clear_decline"] for v in checks.values())
        history[update] = result
        write_json(folder / "comparison.json", history)
        gc.collect()
        print(f"Paired evaluation +{update}: {result}", flush=True)
        return result, False

    with flat_approach_scene() as flat, flat_approach_scene(HEIGHTS[1]) as half, flat_approach_scene(HEIGHTS[2]) as rough:
        train_checkpoints(folder / "training", checkpoint, (flat, half, rough, None), config, assess,
                          build_training=build_branch, num_envs=sum(COUNTS), stop_after_updates=100,
                          assessment_interval=25, stop_if=lambda row: row.get("continue_to_100") is False)
    final = read(folder / "training/checks.json")[-1]
    shutil.copyfile(folder / "training" / final["checkpoint"], folder / "final.pt")
    print(f"Finished at +{final['update']}: {folder}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    run(parser.parse_args().source.resolve())
