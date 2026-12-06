"""Compare four foot contact bits with the recorded J run at identical training budget."""
import hashlib
import json
import shutil
from copy import copy
from datetime import datetime
from zoneinfo import ZoneInfo

import gymnasium as gym
import numpy as np
import torch
from torch.nn.functional import pad

from H_terrain_curriculum.curriculum import INTERVAL, evaluation_rng, train_checkpoints
from J_rough_50.curriculum import (COUNTS, FRESH_SEED, HALF_HEIGHT, HEIGHT, PARENT, RESULT as J_RESULT,
                                   SELECTION_SEEDS, build_training, evaluate, start_positions)
from J_rough_50.reward import gated_speed
from K_foot_contacts.environment import FOOT_NAMES, FootContactEnv
from flat_stage import flat_approach_scene
from run import EVAL_SEED, HERE, SEED, build_agent, write_json


CONTROL = J_RESULT / "gated_speed"
EXTRA_SEED = 2029


def read(path):
    return json.loads(path.read_text())


def expand_checkpoint(source, target):
    """Preserve the shared actor/critic, both Adam moments, and running normalization."""
    state = torch.load(source, weights_only=True, map_location="cpu")
    layer = "net.0.weight"
    shape = state["policy"][layer].shape
    if shape != (128, 67) or not torch.equal(state["value"][layer], state["policy"][layer]):
        raise ValueError("Expected the shared J-compatible 67-input first layer")
    for role in ("policy", "value"):
        state[role][layer] = pad(state[role][layer], (0, 4))
    moments, = [p for p in state["optimizer"]["state"].values() if p["exp_avg"].shape == shape]
    for key in ("exp_avg", "exp_avg_sq"):
        moments[key] = pad(moments[key], (0, 4))
    scaler = state["state_preprocessor"]
    # The new binary channels initially use the mean/variance of an even 0/1 mix.
    scaler["running_mean"] = pad(scaler["running_mean"], (0, 4), value=0.5)
    scaler["running_variance"] = pad(scaler["running_variance"], (0, 4), value=0.25)
    torch.save(state, target)


def build_contact_batch(variant, num_envs, results, *, model_file, terrain_builder=build_training):
    # Match the random stream at the start of J's first PPO rollout. Widening
    # torch's randomly constructed input layer consumes a different number of draws.
    with evaluation_rng():
        envs, batch, agent, cfg = terrain_builder(variant, num_envs, results, model_file=model_file,
                                                 reward_fn=gated_speed, env_cls=FootContactEnv)
    reference = copy(batch)
    reference.observation_space = gym.spaces.Box(-np.inf, np.inf, (67,), np.float32)
    build_agent(variant, reference)
    return envs, batch, agent, cfg


def main():
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    root = HERE / "K_foot_contacts/results" / now.strftime("%Y%m%d-%H%M%S-%f")
    root.mkdir(parents=True)
    stage = root / "training"
    baseline = read(CONTROL / "summary.json")
    updates = baseline["update"]
    if hashlib.sha256(PARENT.read_bytes()).hexdigest() != read(CONTROL / "config.json")["parent_sha256"]:
        raise RuntimeError("The parent checkpoint changed since the J control was trained")
    initial = root / "initial_71.pt"
    expand_checkpoint(PARENT, initial)
    settings = dict(reward_function="J_rough_50.reward.gated_speed", appended_contacts=FOOT_NAMES,
                    matched_updates=updates, training_counts=COUNTS, terrain_height_fractions=(0, HEIGHT, HALF_HEIGHT))
    write_json(root / "config.json", dict(started_at=now.isoformat(), parent=str(PARENT.relative_to(HERE)),
               parent_sha256=read(CONTROL / "config.json")["parent_sha256"], control=str(CONTROL.relative_to(HERE)),
               training_seed=SEED, evaluation_seeds=[*SELECTION_SEEDS, FRESH_SEED, EXTRA_SEED],
               endpoint="fixed to J gated_speed update; no checkpoint selection", **settings))
    print(f"Experiment K: {root}", flush=True)
    with flat_approach_scene() as flat, flat_approach_scene(HEIGHT) as medium, flat_approach_scene(HALF_HEIGHT) as half:
        scenes = dict(flat=flat, original=None, medium=medium, half=half)

        def assess(checkpoint, update):
            scores = {}
            for seed in SELECTION_SEEDS:
                path = stage / f"eval_{update:03}" / str(seed)
                scores[seed] = evaluate(checkpoint, path, seed, scenes, reward_fn=gated_speed, env_cls=FootContactEnv)
                ref = CONTROL / "training" / f"eval_{update:03}" / str(seed) / "flat.json"
                if start_positions(read(path / "flat.json")) != start_positions(read(ref)):
                    raise RuntimeError(f"Unpaired training check at update {update}, seed {seed}")
            return dict(seeds=scores), False

        train_checkpoints(stage, initial, (flat, medium, half), settings, assess, build_training=build_contact_batch,
                          stop_after_updates=updates)
        last = read(stage / "checks.json")[-1]
        if last["update"] != updates or updates % INTERVAL:
            raise RuntimeError("Unmatched training budget")
        final = root / "final.pt"
        shutil.copyfile(stage / last["checkpoint"], final)
        compared = {}
        for seed in (*SELECTION_SEEDS, FRESH_SEED, EXTRA_SEED):
            out = root / "evaluation" / str(seed)
            scores = evaluate(final, out, seed, scenes, reward_fn=gated_speed, env_cls=FootContactEnv, full=True,
                              replay_label="K", replay_lock=root / ".replay.lock" if seed == EVAL_SEED else None)
            if seed in SELECTION_SEEDS:
                saved = stage / f"eval_{updates:03}" / str(seed)
                for name in ("flat.json", "original.json"):
                    if (out / name).read_bytes() != (saved / name).read_bytes():
                        raise RuntimeError(f"Reload changed seed {seed} {name}")
            if seed == EXTRA_SEED:
                ref = root / "control_J" / str(seed)
                control = evaluate(CONTROL / "final.pt", ref, seed, scenes, reward_fn=gated_speed, full=True)
            else:
                ref = CONTROL / "evaluation" / str(seed)
                control = baseline["batches"][str(seed)]["J"]
            if start_positions(read(out / "flat.json")) != start_positions(read(ref / "flat.json")):
                raise RuntimeError(f"J/K start mismatch at seed {seed}")
            compared[seed] = dict(J=control, K=scores)
        write_json(root / "summary.json", dict(checkpoint="final.pt", matched_updates=updates,
                   reference_seeds=[*SELECTION_SEEDS, FRESH_SEED], new_seed=EXTRA_SEED, batches=compared))
    print(f"Finished experiment K: {root}", flush=True)
