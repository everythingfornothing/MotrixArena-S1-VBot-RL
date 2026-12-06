"""Continue H on an equal mix of flat and 37.5% terrain, in the existing I result directory."""
import csv
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from zoneinfo import ZoneInfo

import numpy as np
import torch

from H_terrain_curriculum.curriculum import (CONFIG, INTERVAL, PASS_COUNT, VARIANT,
                                            evaluation_rng, train_checkpoints)
from flat_stage import flat_approach_scene, walking_check
from replays import save_replays
from run import (HERE, EVAL_ENVS, EVAL_SEED, NUM_ENVS, SEED, UPDATES, build_agent, course_check,
                 load_for_evaluation, make_environment, wrap_env, write_json)


PARENT = HERE / "H_terrain_curriculum/results/20261130-224120-019759/final.pt"
RESULT = HERE / "I_rough_375/results/20261201-095358-427566"
HEIGHT = 0.375
HOLDOUT_SEED = 2027
ONE_METRE_Y = -0.5  # The front edge of the rough patch is at world Y = -1.5.
TARGETS = dict(flat_passed=PASS_COUNT, medium_one_m=6, original_one_m=1)


class MixedTerrainBatch:
    """One PPO batch with a fixed row-to-terrain assignment through partial resets."""

    def __init__(self, flat, medium):
        self.flat, self.medium = flat, medium
        self.num_envs = flat.num_envs + medium.num_envs
        self.action_space = flat.action_space
        self.observation_space = flat.observation_space
        self.device = flat.device

    @staticmethod
    def merge_info(flat_info, medium_info):
        return {key: np.concatenate((value, medium_info[key])) for key, value in flat_info.items()}

    def reset(self):
        flat_obs, flat_info = self.flat.reset()
        medium_obs, medium_info = self.medium.reset()
        return torch.cat((flat_obs, medium_obs)), self.merge_info(flat_info, medium_info)

    def step(self, actions):
        flat_actions, medium_actions = actions.split((self.flat.num_envs, self.medium.num_envs))
        flat = self.flat.step(flat_actions)
        medium = self.medium.step(medium_actions)
        tensors = [torch.cat((a, b)) for a, b in zip(flat[:4], medium[:4])]
        return (*tensors, self.merge_info(flat[4], medium[4]))


def build_mixed(variant, num_envs, results, *, model_file):
    if num_envs % 2:
        raise ValueError("The two training terrains require equal row counts")
    flat, medium = (make_environment(variant, num_envs // 2, model_file=path) for path in model_file)
    batch = MixedTerrainBatch(wrap_env(flat), wrap_env(medium))
    agent, cfg = build_agent(variant, batch, results)
    return (flat, medium), batch, agent, cfg


def meets_targets(scores):
    return all(scores[name] >= target for name, target in TARGETS.items())


def evaluate_batch(checkpoint, folder, flat_scene, medium_scene, seed, *, replay=False):
    folder.mkdir(parents=True)
    with evaluation_rng():
        def load(scene):
            return load_for_evaluation(VARIANT, checkpoint.parent, CONFIG, scene, checkpoint=checkpoint, seed=seed)

        flat = walking_check(*load(flat_scene))
        flat["seed"] = seed
        write_json(folder / "flat.json", flat)
        starts = [(r["start"], r["start_xyz"]) for r in flat["episodes"]]
        scores = dict(flat_passed=flat["passed"])
        replay_start = 1
        for name, scene, height in (("original", None, 1.0), ("medium", medium_scene, HEIGHT)):
            env, wrapped, agent = load(scene)
            record, poses = course_check(env, wrapped, agent, record_replays=replay, seed=seed)
            episodes = record["episodes"]
            if starts != [(r["start"], r["start_xyz"]) for r in episodes]:
                raise RuntimeError(f"Start mismatch for {name}")
            scores[name + "_one_m"] = sum(r["max_y_m"] >= ONE_METRE_Y for r in episodes)
            scores[name + "_ramp"] = record["totals"]["reached_ramp"]
            scores[name + "_platform"] = record["totals"]["success"]
            scores[name + "_falls"] = record["totals"]["fell"]
            write_json(folder / f"{name}.json", record)
            if replay:
                if name == "original":
                    replay_start = next((r["start"] for r in episodes if r["success"]),
                                        next((r["start"] for r in episodes if r["max_y_m"] >= ONE_METRE_Y), 1))
                out = folder / name
                out.mkdir()
                save_replays(out, f"I {name}", [episodes[replay_start]], poses, env.cfg.ctrl_dt,
                             env.cfg.model_file, terrain_height_fraction=height)
    return scores


def run(root):
    stage = root / "training"
    settings = dict(height_fraction=HEIGHT, flat_envs=NUM_ENVS // 2, medium_envs=NUM_ENVS // 2,
                    one_metre_y=ONE_METRE_Y, targets=TARGETS, holdout_seed=HOLDOUT_SEED)
    write_json(root / "config.json", dict(parent=str(PARENT.relative_to(HERE)),
               started_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
               parent_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(), reward=VARIANT,
               training_seed=SEED, selection_seed=EVAL_SEED, evaluation_count=EVAL_ENVS,
               max_updates=UPDATES, evaluation_interval=INTERVAL, **settings))
    with flat_approach_scene() as flat, flat_approach_scene(HEIGHT) as medium:
        def assess(checkpoint, update):
            scores = evaluate_batch(checkpoint, stage / f"eval_{update:03}", flat, medium, EVAL_SEED)
            return scores, meets_targets(scores)

        candidate = train_checkpoints(stage, PARENT, (flat, medium), settings, assess, build_training=build_mixed)
        checks = json.loads((stage / "checks.json").read_text())
        last = checks[-1]
        chosen = candidate if candidate else stage / last["checkpoint"]
        export = root / ("candidate.pt" if candidate else "last_unqualified.pt")
        shutil.copyfile(chosen, export)
        # Reproduce the terminal selection batch and render a paired start on both terrains.
        selected = evaluate_batch(export, root / "evaluation", flat, medium, EVAL_SEED, replay=True)
        if any(last[key] != value for key, value in selected.items()):
            raise RuntimeError("Reloaded policy disagrees with its training-time evaluation")
        for name in ("flat", "medium", "original"):
            actual = (root / "evaluation" / f"{name}.json").read_bytes()
            if actual != (stage / f"eval_{last['update']:03}" / f"{name}.json").read_bytes():
                raise RuntimeError(f"{name} trajectories changed on reload")

        baseline = evaluate_batch(PARENT, root / "holdout/H", flat, medium, HOLDOUT_SEED)
        held = evaluate_batch(export, root / "holdout/I", flat, medium, HOLDOUT_SEED)
        def starts(folder):
            return [tuple(r["start_xyz"]) for r in json.loads((folder / "flat.json").read_text())["episodes"]]
        if starts(root / "holdout/H") != starts(root / "holdout/I"):
            raise RuntimeError("Holdout H and I are not paired")
        if set(starts(root / "evaluation")).intersection(starts(root / "holdout/I")):
            raise RuntimeError("Holdout overlaps selection")
        base_flat = json.loads((PARENT.parent / "flat_evaluation.json").read_text())
        if starts(root / "evaluation") != [tuple(r["start_xyz"]) for r in base_flat["episodes"]]:
            raise RuntimeError("I and H selection starts differ")
        with (PARENT.parent / "height_sweep.csv").open() as stream:
            sweep = list(csv.DictReader(stream))
        base = dict(flat_passed=base_flat["passed"])
        for name, fraction in (("medium", HEIGHT), ("original", 1.0)):
            rows = [r for r in sweep if float(r["height_fraction"]) == fraction]
            if len(rows) != EVAL_ENVS:
                raise RuntimeError(f"Incomplete H baseline for {name}")
            base[name + "_one_m"] = sum(float(r["max_y_m"]) >= ONE_METRE_Y for r in rows)
        promoted = candidate is not None and meets_targets(held)
        if promoted:
            shutil.copyfile(export, root / "final.pt")
        summary = dict(parent=str(PARENT.relative_to(HERE)), evaluated_weights=export.name,
                       evaluated_update=last["update"], selection_pass=candidate is not None,
                       holdout_pass=meets_targets(held), promoted=promoted,
                       selection=dict(H=base, I=selected), holdout=dict(H=baseline, I=held))
        write_json(root / "summary.json", summary)
        print(summary, flush=True)


def main():
    # Keep the prior result available until the replacement has passed its replay and seed checks.
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(gettempdir())
    if scratch.stat().st_dev != RESULT.parent.stat().st_dev:
        scratch = RESULT.parent
    with TemporaryDirectory(prefix="motrix-mixed-I-", dir=scratch) as tmp:
        staged = Path(tmp) / "result"
        staged.mkdir()
        print(f"Training in {staged}, publishing to {RESULT}", flush=True)
        run(staged)
        previous = Path(tmp) / "previous"
        if RESULT.exists():
            RESULT.rename(previous)
        try:
            staged.rename(RESULT)
        except OSError:
            if previous.exists():
                previous.rename(RESULT)
            raise
