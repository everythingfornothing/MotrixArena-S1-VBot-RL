"""Extend P checkpoints with the original terrain mix."""
import hashlib
import shutil
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from datetime import datetime
from functools import partial
from multiprocessing import get_context
from zoneinfo import ZoneInfo

from H_terrain_curriculum.curriculum import INTERVAL, evaluation_rng, train_checkpoints
from J_rough_50.curriculum import mixed_terrain_counts
from K_foot_contacts.curriculum import read
from N_observation_history.environment import LAGS
from N_observation_history.experiment import EVAL_SEEDS, build_batch, evaluate
from P_bumper_clearance.environment import BumperEnv, COST_PER_SECOND
from flat_stage import flat_approach_scene
from run import HERE, NUM_ENVS, ROLLOUT, SEED, write_json


MILESTONES = (96, 192, 384)
CLEARANCE_MILESTONES = (480, 576)


def continue_arm(root, source, arm, settings):
    folder = root / arm
    folder.mkdir()
    stage = folder / "training"
    offset = settings["initial_update"]
    milestones = tuple(settings["milestone_updates"])
    end = milestones[-1]
    initial = HERE / settings["initial_checkpoints"][arm]
    saved = read(source / arm / "training/config.json")
    threshold = settings["threshold_m"][arm]
    env_cls = partial(BumperEnv, threshold=threshold)
    _, middle_height, hard_height = settings["terrain_height_fractions"]
    evaluations = {}
    hard_scene = nullcontext(None) if hard_height == 1.0 else flat_approach_scene(hard_height)
    with flat_approach_scene() as flat, flat_approach_scene(middle_height) as middle, hard_scene as hard:
        def assess(checkpoint, update):
            total = offset + update
            if total not in milestones:
                return {"cumulative_update": total}, False
            print(f"{arm}: evaluating cumulative update {total}", flush=True)
            target = root / f"update_{total:03d}"
            terrains = {"original": None}
            if total == end and "flat15" in settings["eval_terrains"]:
                terrains["flat15"] = flat
            results = {}
            with evaluation_rng():
                for name, scene in terrains.items():
                    batches = {}
                    for seed in EVAL_SEEDS:
                        batches[seed] = evaluate(checkpoint, arm, name, scene, seed, target, env_cls=env_cls,
                                                  experiment=f"P {total}", save_video=(total == end))
                    totals = {metric: sum(batch[metric] for batch in batches.values())
                              for metric in next(iter(batches.values()))}
                    results[name] = dict(totals=totals, batches=batches)
            evaluations[total] = results
            write_json(folder / "milestones.json", evaluations)
            return {"cumulative_update": total, "totals": {k: v["totals"] for k, v in results.items()}}, False

        training = dict(reward_function=saved["reward_function"], initial_p_update=offset, final_p_update=end,
                        terrain_height_fractions=settings["terrain_height_fractions"], threshold_m=threshold,
                        max_penalty_per_second=COST_PER_SECOND if threshold is not None else 0.0)
        train_checkpoints(stage, initial, (flat, middle, hard), training, assess,
                          build_training=partial(build_batch, env_cls=env_cls), stop_after_updates=end - offset,
                          num_envs=sum(settings["terrain_counts"]))
    rows = read(stage / "checks.json")
    if rows[-1]["cumulative_update"] != end or tuple(evaluations) != milestones:
        raise RuntimeError(f"Incomplete continuation for {arm}")
    shutil.copyfile(stage / rows[-1]["checkpoint"], folder / "final.pt")
    return evaluations


def extend(source, *, clearance_only=False, num_envs=NUM_ENVS, additional_updates=None, hard_height=None,
           evaluate_after=(), checkpoint_after=None):
    settings = read(source / "config.json")
    source_envs = sum(settings["terrain_counts"])
    terrain_counts = mixed_terrain_counts(num_envs)
    if checkpoint_after is not None:
        if not clearance_only or additional_updates is None or not 0 < checkpoint_after <= settings["added_updates"]:
            raise ValueError("A saved clearance checkpoint requires a valid checkpoint and a new update budget")
        arms = ("clearance",)
        offset = settings["initial_update"] + checkpoint_after
        local_steps = checkpoint_after * ROLLOUT
        checkpoint = source / "clearance/training/ppo/checkpoints" / f"agent_{local_steps}.pt"
        checkpoints = {"clearance": checkpoint}
        previous_steps = settings["cumulative_steps_per_arm"] - settings["added_steps_per_arm"] + local_steps * source_envs
        evaluated = source / "clearance/milestones.json"
        fields = read(evaluated).get(str(offset), {}) if evaluated.is_file() else {}
        baseline = {"clearance": {terrain: field["totals"] for terrain, field in fields.items()}} if fields else {}
        settings["eval_terrains"] = ["original"]
    elif clearance_only:
        offset = settings["milestone_updates"][-1]
        updates_in_source = settings["added_updates"]
        baseline = read(source / "summary.json")[str(offset)]
        arms = ("clearance",)
        evaluation_updates = CLEARANCE_MILESTONES
        settings["eval_terrains"] = ["original"]
    else:
        offset = updates_in_source = settings["fixed_updates"]
        arms = tuple(settings["threshold_m"])
        original = read(source / "summary.json")
        baseline = {arm: original[arm]["totals"] for arm in arms}
        evaluation_updates = MILESTONES
    if additional_updates is not None:
        if additional_updates <= 0:
            raise ValueError("Additional updates must be positive")
        if any(update <= 0 or update >= additional_updates or update % INTERVAL for update in evaluate_after):
            raise ValueError("Intermediate evaluations must align with checkpoints and precede the final update")
        evaluation_updates = tuple(offset + update for update in sorted(set(evaluate_after))) + (offset + additional_updates,)
    elif evaluate_after:
        raise ValueError("Intermediate evaluation overrides require an explicit added update budget")
    elif not all(update > offset and (update - offset) % INTERVAL == 0 for update in evaluation_updates):
        raise ValueError("Evaluation updates must follow the initial weights and align with checkpoints")
    if (tuple(settings["terrain_counts"]) != mixed_terrain_counts(source_envs) or tuple(settings["frame_lags"]) != LAGS
            or settings["training_seed"] != SEED or tuple(settings["evaluation_seeds"]) != EVAL_SEEDS
            or settings["max_penalty_per_second"] != COST_PER_SECOND):
        raise ValueError("The source P run must match the training and evaluation configuration")
    if checkpoint_after is None:
        checkpoints = {arm: source / arm / "final.pt" for arm in arms}
        previous_steps = settings.get("cumulative_steps_per_arm", offset * source_envs * ROLLOUT)
        for arm in arms:
            completed = read(source / arm / "training/trained.json")
            if (completed["updates"] != updates_in_source
                    or completed["environment_steps"] != updates_in_source * source_envs * ROLLOUT):
                raise ValueError(f"Unexpected completed budget for {arm}")
    hashes = {arm: hashlib.sha256(path.read_bytes()).hexdigest() for arm, path in checkpoints.items()}
    if hard_height is not None:
        if not settings["terrain_height_fractions"][1] <= hard_height <= 1.0:
            raise ValueError("The hard terrain height fraction must lie between medium and full height")
        settings["terrain_height_fractions"][2] = hard_height
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    root = source / f"continuation_{stamp}"
    root.mkdir()
    added_updates = evaluation_updates[-1] - offset
    added_steps = added_updates * num_envs * ROLLOUT
    settings.update(initial_update=offset, milestone_updates=evaluation_updates, initial_checkpoint_hashes=hashes,
                    initial_checkpoints={arm: str(path.relative_to(HERE)) for arm, path in checkpoints.items()},
                    threshold_m={arm: settings["threshold_m"][arm] for arm in arms},
                    terrain_counts=terrain_counts, source_num_envs=source_envs,
                    added_updates=added_updates, added_steps_per_arm=added_steps,
                    cumulative_steps_per_arm=previous_steps + added_steps,
                    source=str(source.relative_to(HERE)))
    write_json(root / "config.json", settings)
    print(f"Continuing P at {root}", flush=True)
    with ProcessPoolExecutor(len(arms), mp_context=get_context("spawn")) as pool:
        jobs = {arm: pool.submit(continue_arm, root, source, arm, settings) for arm in arms}
        results = {arm: job.result() for arm, job in jobs.items()}
    milestones = {offset: {arm: baseline[arm] for arm in arms}} if baseline else {}
    for update in evaluation_updates:
        milestones[update] = {arm: {terrain: record["totals"] for terrain, record in results[arm][update].items()}
                              for arm in arms}
    write_json(root / "summary.json", milestones)
    print(f"Finished P continuation at {root}", flush=True)
