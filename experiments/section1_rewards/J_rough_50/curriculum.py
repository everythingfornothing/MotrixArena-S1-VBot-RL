"""Train one shared policy on three heights and test transfer to the original course."""
import csv
import fcntl
import hashlib
import json
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import mkdtemp
from zoneinfo import ZoneInfo

import imageio_ffmpeg

from H_terrain_curriculum.curriculum import (
    CONFIG, INTERVAL, PASS_COUNT, VARIANT, evaluation_rng, train_checkpoints,
)
from I_rough_375.curriculum import HEIGHT, ONE_METRE_Y, RESULT as I_RESULT, MixedTerrainBatch
from J_rough_50.reward import ANG_VEL_XY_COST, gated_speed, gated_speed_gyro
from environment import ExperimentEnv
from flat_stage import flat_approach_scene, walking_check
from replays import save_replays
from run import (HERE, EVAL_ENVS, EVAL_SEED, NUM_ENVS, SEED, UPDATES, build_agent,
                 course_check, load_for_evaluation, make_environment, wrap_env, write_json)


PARENT = I_RESULT / "candidate.pt"
SELECTION_SEEDS = (EVAL_SEED, 2027)
FRESH_SEED = 2028
HALF_HEIGHT = 0.5
COUNTS = (32, 16, 16)
RESULT = HERE / "J_rough_50/results/20261201-111200-647435"
ROUNDS = {"gated_speed": gated_speed, "gated_speed_gyro": gated_speed_gyro}


def mixed_terrain_counts(num_envs):
    if num_envs < 4 or num_envs % 4:
        raise ValueError("The terrain mix requires a positive multiple of four environments")
    return num_envs // 2, num_envs // 4, num_envs // 4


def build_training(variant, num_envs, results, *, model_file, reward_fn, env_cls=ExperimentEnv):
    counts = mixed_terrain_counts(num_envs)
    envs = [make_environment(variant, count, model_file=scene, reward_fn=reward_fn, env_cls=env_cls)
            for count, scene in zip(counts, model_file, strict=True)]
    flat, medium, half = map(wrap_env, envs)
    batch = MixedTerrainBatch(flat, MixedTerrainBatch(medium, half))
    agent, cfg = build_agent(variant, batch, results)
    return envs, batch, agent, cfg


def start_positions(record):
    return [(row["start"], tuple(row["start_xyz"])) for row in record["episodes"]]


def course_scores(record):
    return dict(one_m=sum(row["max_y_m"] >= ONE_METRE_Y for row in record["episodes"]),
                ramp=record["totals"]["reached_ramp"], platform=record["totals"]["success"],
                falls=record["totals"]["fell"],
                body_ground=sum(row["body_ground"] for row in record["episodes"]),
                lateral_tilt_fall=sum(row["lateral_tilt_fall"] for row in record["episodes"]))


def evaluate(checkpoint, folder, seed, scenes, *, reward_fn=None, full=False, replay_lock=None,
             env_cls=ExperimentEnv, replay_label="J", replay_terrains=("original", "half")):
    folder.mkdir(parents=True)
    scores = {}
    with evaluation_rng():
        def load(scene):
            return load_for_evaluation(VARIANT, checkpoint.parent, CONFIG, scene,
                                       checkpoint=checkpoint, seed=seed, reward_fn=reward_fn, env_cls=env_cls)

        flat = walking_check(*load(scenes["flat"]))
        flat["seed"] = seed
        write_json(folder / "flat.json", flat)
        scores["flat_passed"] = flat["passed"]
        for terrain in (("original", "half", "medium") if full else ("original",)):
            env, wrapped, agent = load(scenes[terrain])
            render = replay_lock is not None and terrain in replay_terrains
            record, poses = course_check(env, wrapped, agent, record_replays=render, seed=seed, fall_details=True)
            if start_positions(record) != start_positions(flat):
                raise RuntimeError(f"Unpaired starts at seed {seed} on {terrain}")
            write_json(folder / f"{terrain}.json", record)
            scores[terrain] = course_scores(record)
            if render:
                out = folder / terrain
                out.mkdir()
                # Each visual course model uses several GB on this workstation.
                with replay_lock.open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    save_replays(out, f"{replay_label} {terrain}", [record["episodes"][1]], poses, env.cfg.ctrl_dt,
                                 env.cfg.model_file, terrain_height_fraction=1.0 if terrain == "original" else HALF_HEIGHT)
    return scores


def prior_scores(seed):
    folder = I_RESULT / ("evaluation" if seed == EVAL_SEED else "holdout/I")
    flat = json.loads((folder / "flat.json").read_text())
    with (I_RESULT / "height_sweep.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if int(r["seed"]) == seed]
    scores = dict(flat_passed=flat["passed"])
    for name, fraction in (("medium", HEIGHT), ("half", HALF_HEIGHT), ("original", 1.0)):
        terrain = [r for r in rows if float(r["height_fraction"]) == fraction]
        starts = [(int(r["start"]), tuple(float(r[k]) for k in ("start_x", "start_y", "start_z")))
                  for r in terrain]
        if len(starts) != EVAL_ENVS or starts != start_positions(flat):
            raise RuntimeError(f"Incomplete I baseline at seed {seed} on {name}")
        scores[name] = dict(one_m=sum(float(r["max_y_m"]) >= ONE_METRE_Y for r in terrain),
                            ramp=sum(r["reached_ramp"] == "True" for r in terrain),
                            platform=sum(r["platform_success"] == "True" for r in terrain),
                            falls=sum(r["fell"] == "True" for r in terrain))
    return scores, start_positions(flat)


def improved(scores, baseline):
    return scores["flat_passed"] >= PASS_COUNT and scores["original"]["one_m"] > baseline["original"]["one_m"]


def run_round(root, arm):
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    root.mkdir(parents=True)
    reward_fn = ROUNDS[arm]
    print(f"Experiment J {arm}: {root}", flush=True)
    stage = root / "training"
    baseline, starts = {}, {}
    for seed in SELECTION_SEEDS:
        baseline[seed], starts[seed] = prior_scores(seed)
    settings = dict(terrain_envs=dict(flat=COUNTS[0], medium=COUNTS[1], half=COUNTS[2]),
                    terrain_heights=dict(flat=0.0, medium=HEIGHT, half=HALF_HEIGHT),
                    flat_min=PASS_COUNT, original_one_m_min={s: baseline[s]["original"]["one_m"] + 1
                                                            for s in SELECTION_SEEDS},
                    one_metre_y=ONE_METRE_Y, fresh_seed=FRESH_SEED, reward_function=f"J_rough_50.reward.{arm}",
                    ang_vel_xy_cost_per_second=ANG_VEL_XY_COST if arm == "gated_speed_gyro" else 0.0)
    write_json(root / "config.json", dict(experiment="J", started_at=now.isoformat(), base_variant=VARIANT,
               body_forward_speed=CONFIG["body_forward_speed"], parent=str(PARENT.relative_to(HERE)),
               parent_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(), training_seed=SEED,
               selection_seeds=SELECTION_SEEDS, eval_envs=EVAL_ENVS, max_updates=UPDATES,
               interval=INTERVAL, num_envs=NUM_ENVS, selection_rule="first checkpoint passing both seeds; otherwise last",
               fresh_rule="flat >= 12 and original one_m > paired I", **settings))
    with flat_approach_scene() as flat, flat_approach_scene(HEIGHT) as medium, flat_approach_scene(HALF_HEIGHT) as half:
        scenes = dict(flat=flat, original=None, medium=medium, half=half)

        def assess(checkpoint, update):
            scores = {}
            for seed in SELECTION_SEEDS:
                path = stage / f"eval_{update:03}" / str(seed)
                scores[seed] = evaluate(checkpoint, path, seed, scenes, reward_fn=reward_fn)
                if start_positions(json.loads((path / "flat.json").read_text())) != starts[seed]:
                    raise RuntimeError(f"J selection starts differ from I for seed {seed}")
            return dict(arm=arm, seeds=scores), all(improved(scores[s], baseline[s]) for s in SELECTION_SEEDS)

        candidate = train_checkpoints(stage, PARENT, (flat, medium, half), settings, assess,
                                      build_training=partial(build_training, reward_fn=reward_fn))
        last = json.loads((stage / "checks.json").read_text())[-1]
        export = root / ("candidate.pt" if candidate else "last_unqualified.pt")
        shutil.copyfile(candidate or stage / last["checkpoint"], export)
        compared = {}
        for seed in (*SELECTION_SEEDS, FRESH_SEED):
            path = root / "evaluation" / str(seed)
            replay_lock = root.parent.parent / "replay.lock" if seed == EVAL_SEED else None
            scores = evaluate(export, path, seed, scenes, reward_fn=reward_fn, full=True, replay_lock=replay_lock)
            if seed in SELECTION_SEEDS:
                selection_path = stage / f"eval_{last['update']:03}" / str(seed)
                for file in ("flat.json", "original.json"):
                    if (path / file).read_bytes() != (selection_path / file).read_bytes():
                        raise RuntimeError(f"Reload changed {file} on seed {seed}")
            else:
                bp = root / "holdout_parent" / str(seed)
                baseline[seed] = evaluate(PARENT, bp, seed, scenes, full=True)
                held_starts = start_positions(json.loads((path / "flat.json").read_text()))
                if held_starts != start_positions(json.loads((bp / "flat.json").read_text())):
                    raise RuntimeError("Fresh I and J starts differ")
                old_positions = {xyz for rows in starts.values() for _, xyz in rows}
                if any(xyz in old_positions for _, xyz in held_starts):
                    raise RuntimeError("Fresh starts overlap the selection batches")
            compared[seed] = dict(I=baseline[seed], J=scores, passed=improved(scores, baseline[seed]))
        verified = candidate is not None and compared[FRESH_SEED]["passed"]
        if verified:
            shutil.copyfile(export, root / "final.pt")
        write_json(root / "summary.json", dict(arm=arm, evaluated_checkpoint=export.name, update=last["update"],
                   selection_pass=candidate is not None, fresh_pass=compared[FRESH_SEED]["passed"],
                   promoted=verified, batches=compared))
        print(f"Finished experiment J: {root}", flush=True)


def pair_videos(root):
    out = root / "replays"
    out.mkdir()
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    for terrain in ("half", "original"):
        inputs = []
        chains = []
        count = []
        for index, arm in enumerate(ROUNDS):
            folder = root / arm / "evaluation" / str(EVAL_SEED)
            video, = (folder / terrain / "replays").glob("start_01_*.mp4")
            frames, _ = imageio_ffmpeg.count_frames_and_secs(str(video))
            episode = json.loads((folder / f"{terrain}.json").read_text())["episodes"][1]
            if abs(frames / 25 - episode["elapsed_s"]) > 0.041:
                raise RuntimeError(f"Replay duration mismatch: {video}")
            inputs.extend(["-i", str(video)])
            count.append(frames)
            label = ("Speed gate", "Speed gate + gyro")[index]
            chains.append(f"[{index}:v]scale=720:406,drawtext=text='{label}':x=14:y=12:"
                          f"fontsize=22:fontcolor=white:box=1:boxcolor=black@0.65,tpad=stop_mode=clone:stop=-1[v{index}]")
        chains.append("[v0][v1]hstack[v]")
        target = out / f"start_01_{terrain}.mp4"
        subprocess.run([ffmpeg, "-v", "error", *inputs, "-filter_complex_threads", "2", "-filter_complex",
                        ";".join(chains), "-map", "[v]", "-frames:v", str(max(count)), "-c:v", "libx264",
                        "-threads", "3", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)], check=True)
        if imageio_ffmpeg.count_frames_and_secs(str(target))[0] != max(count):
            raise RuntimeError(f"Incomplete paired replay: {target}")
        for arm in ROUNDS:
            shutil.rmtree(root / arm / "evaluation" / str(EVAL_SEED) / terrain / "replays")


def main():
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    with (RESULT.parent / ".run_j.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        scratch = Path(mkdtemp(prefix=".j-training-", dir=RESULT.parent))
        root = scratch / "result"
        root.mkdir()
        print(f"Staging in {root}", flush=True)
        with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
            jobs = [pool.submit(run_round, root / arm, arm) for arm in ROUNDS]
            for job in jobs:
                job.result()
        pair_videos(root)
        summaries = {arm: json.loads((root / arm / "summary.json").read_text()) for arm in ROUNDS}
        write_json(root / "summary.json", dict(rounds=summaries))
        if RESULT.exists():
            # Keep only the original numerical reference cited in the experiment journal.
            for name in ("previous_summary.json", "previous_start_01_fall_trace.csv", "previous_fall_counts.json"):
                source = RESULT / name
                if not source.exists():
                    source = RESULT / name.removeprefix("previous_")
                if source.is_file():
                    shutil.copyfile(source, root / name)
            RESULT.rename(scratch / "previous")
        try:
            root.rename(RESULT)
        except OSError:
            if (scratch / "previous").exists():
                (scratch / "previous").rename(RESULT)
            raise
        shutil.rmtree(scratch)
        print(f"Published both rounds to {RESULT}", flush=True)
