"""Matched continuations from K with single or four-frame observations."""
import fcntl
import hashlib
import shutil
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import partial
from multiprocessing import get_context
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch.nn.functional import pad

from H_terrain_curriculum.curriculum import CONFIG, VARIANT, evaluation_rng, train_checkpoints
from J_rough_50.curriculum import COUNTS, HALF_HEIGHT, HEIGHT, build_training, start_positions
from J_rough_50.reward import gated_speed
from K_foot_contacts.curriculum import read
from K_foot_contacts.environment import FootContactEnv
from M_ramp_curriculum.curriculum import CONTROL, PARENT, scores
from N_observation_history.environment import FootHistoryEnv, LAGS
from flat_stage import flat_approach_scene
from replays import save_replays
from run import HERE, NUM_ENVS, ROLLOUT, SEED, course_check, load_for_evaluation, write_json


UPDATES = 48
EVAL_SEEDS = (2026, 2027, 2028, 2029)
ARMS = {"single": FootContactEnv, "four": FootHistoryEnv}


def expand_checkpoint(source, target):
    state = torch.load(source, weights_only=True, map_location="cpu")
    layer = "net.0.weight"
    shape = state["policy"][layer].shape
    if shape != (128, 71) or not torch.equal(state["value"][layer], state["policy"][layer]):
        raise ValueError("Expected K's 71-input shared actor and critic")
    extra = (len(LAGS) - 1) * shape[1]
    for role in ("policy", "value"):
        state[role][layer] = pad(state[role][layer], (0, extra))
    moments, = [p for p in state["optimizer"]["state"].values() if p["exp_avg"].shape == shape]
    for key in ("exp_avg", "exp_avg_sq"):
        moments[key] = pad(moments[key], (0, extra))
    scaler = state["state_preprocessor"]
    for key in ("running_mean", "running_variance"):
        scaler[key] = scaler[key].repeat(len(LAGS))
    torch.save(state, target)


def build_batch(variant, num_envs, results, *, model_file, env_cls):
    # Model allocation consumes different RNG draws at 71 and 284 inputs.
    # All weights are loaded afterwards; start both rollouts with the same RNG.
    with evaluation_rng():
        return build_training(variant, num_envs, results, model_file=model_file, reward_fn=gated_speed, env_cls=env_cls)


def course_scores(record):
    result = scores(record)
    # Rough section starts at world Y = -1.5 m.
    result["rough_two_m"] = sum(r["max_y_m"] >= 0.5 for r in record["episodes"])
    result["entered_stop_zone"] = sum(r["entered_stop_zone"] for r in record["episodes"])
    if "bumper_contact" in record["episodes"][0]:
        result["bumper_contact"] = sum(r["bumper_contact"] for r in record["episodes"])
    return result


def evaluate(checkpoint, arm, terrain, scene, seed, root, *, env_cls=None, experiment="N", save_video=True,
             model_overrides=None, compare_control=True, reward_fn=gated_speed):
    folder = root / arm / "evaluation" / terrain / str(seed)
    folder.mkdir(parents=True)
    env, wrapped, agent = load_for_evaluation(VARIANT, checkpoint.parent, CONFIG, scene, checkpoint=checkpoint,
                                              seed=seed, reward_fn=reward_fn, env_cls=env_cls or ARMS[arm],
                                              model_overrides=model_overrides)
    record, poses = course_check(env, wrapped, agent, record_replays=True, seed=seed)
    if compare_control:
        reference = read(CONTROL / "evaluation" / str(seed) / "original.json")
        if start_positions(record) != start_positions(reference):
            raise RuntimeError(f"Unpaired {arm}/{terrain}/{seed} starts")
    for row in record["episodes"]:
        end = round(row["elapsed_s"] / env.cfg.ctrl_dt)
        xy = poses[:end + 1, row["start"], 3:5]
        distance = np.linalg.norm(xy - env.cfg.finish_xy, axis=1)
        row["min_goal_xy_m"] = float(distance.min())
        row["entered_stop_zone"] = bool(distance.min() < 0.30)
    write_json(folder / "episodes.json", record)
    if save_video and terrain == "original" and seed == EVAL_SEEDS[0]:
        with (root / ".replay.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            save_replays(folder, f"{experiment} {arm}", [record["episodes"][1]], poses, env.cfg.ctrl_dt, env.cfg.model_file)
    return course_scores(record)


def run_arm(root, arm):
    folder = root / arm
    folder.mkdir()
    initial = PARENT
    if arm == "four":
        initial = folder / "initial.pt"
        expand_checkpoint(PARENT, initial)
    return continue_and_evaluate(root, arm, initial, ARMS[arm], LAGS if arm == "four" else (0,), HALF_HEIGHT, "N")


def continue_and_evaluate(root, arm, initial, env_cls, lags, hard_height, experiment, *, reward_settings=None):
    folder = root / arm
    stage = folder / "training"
    settings = dict(reward_function="J_rough_50.reward.gated_speed", matched_updates=UPDATES,
                    lags=lags, terrain_height_fractions=[0, HEIGHT, hard_height])
    if reward_settings:
        settings.update(reward_settings)
    with flat_approach_scene() as flat, flat_approach_scene(HEIGHT) as medium, flat_approach_scene(hard_height) as hard:
        train_checkpoints(stage, initial, (flat, medium, hard), settings, lambda ckpt, step: ({}, False),
                          build_training=partial(build_batch, env_cls=env_cls), stop_after_updates=UPDATES)
        last = read(stage / "checks.json")[-1]
        if last["update"] != UPDATES:
            raise RuntimeError("Unequal training budget")
        final = folder / "final.pt"
        shutil.copyfile(stage / last["checkpoint"], final)
        batches = {}
        for name, scene in (("original", None), ("flat15", flat)):
            batches[name] = {}
            for seed in EVAL_SEEDS:
                batches[name][seed] = evaluate(final, arm, name, scene, seed, root, env_cls=env_cls, experiment=experiment)
                print(arm, name, seed, batches[name][seed], flush=True)
    totals = {name: {k: sum(b[k] for b in records.values()) for k in next(iter(records.values()))}
              for name, records in batches.items()}
    result = dict(totals=totals, batches=batches)
    write_json(folder / "summary.json", result)
    return result


def main():
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    root = HERE / "N_observation_history/results" / stamp
    root.mkdir(parents=True)
    write_json(root / "config.json", dict(parent=str(PARENT.relative_to(HERE)),
               parent_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(), training_seed=SEED,
               terrain_height_fractions=[0, HEIGHT, HALF_HEIGHT], terrain_counts=COUNTS, rollout=ROLLOUT,
               fixed_updates=UPDATES, steps_per_arm=UPDATES * ROLLOUT * NUM_ENVS, eval_seeds=EVAL_SEEDS,
               ctrl_dt=0.01, frame_lags=dict(single=[0], four=LAGS), eval_terrains=["original", "flat15"],
               paired_video_start=1, paired_video_seed=EVAL_SEEDS[0]))
    print(f"Experiment N: {root}", flush=True)
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        jobs = {arm: pool.submit(run_arm, root, arm) for arm in ARMS}
        result = {arm: job.result() for arm, job in jobs.items()}
    write_json(root / "summary.json", result)
    print(f"Finished N: {root}", flush=True)
