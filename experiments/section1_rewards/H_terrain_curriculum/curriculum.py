"""Experiment H: promote a G checkpoint from level ground to shallow rough terrain."""
import hashlib
import random
import shutil
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import torch
from skrl.utils import set_seed

from flat_stage import flat_approach_scene, walking_check
from heading_metrics import write_heading_metrics
from replays import save_replays
from run import (HERE, EVAL_ENVS, EVAL_SEED, NUM_ENVS, ROLLOUT, SEED, UPDATES, G_FORWARD_SPEED,
                 build, course_check, export_curve, load_for_evaluation, weights_hash, write_json)


PARENT = HERE / "G_goal_velocity/results/20261130-214130-547306/ppo/checkpoints/agent_5760.pt"
VARIANT = "G_goal_velocity"
INTERVAL = 24
PASS_COUNT = 12
SHALLOW_HEIGHT = 0.25
CONFIG = dict(body_forward_speed=G_FORWARD_SPEED)


@contextmanager
def evaluation_rng():
    # All checks see the same sixteen starts, without reseeding the training rollout.
    numpy_state, python_state = np.random.get_state(), random.getstate()
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if torch.cuda.is_available() else []):
            yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


def track_metrics(record):
    rows = record["episodes"]
    return dict(entered_rough=sum(r["max_y_m"] >= -1.5 for r in rows),
                deep_rough=sum(r["max_y_m"] >= -1.0 for r in rows), **record["totals"])


def check(checkpoint, flat_scene, *, original=False):
    with evaluation_rng():
        envs = load_for_evaluation(VARIANT, checkpoint.parent, CONFIG, flat_scene, checkpoint=checkpoint)
        flat = walking_check(*envs)
        course = None
        if original:
            envs = load_for_evaluation(VARIANT, checkpoint.parent, CONFIG, checkpoint=checkpoint)
            course, _ = course_check(*envs)
            if [r["start_xyz"] for r in flat["episodes"]] != [r["start_xyz"] for r in course["episodes"]]:
                raise RuntimeError("Flat and race course starts differ")
    return flat, course


def train_checkpoints(stage, start, scene, stage_config, assess, *, build_training=build, stop_after_updates=None,
                      num_envs=NUM_ENVS, assessment_interval=INTERVAL, stop_if=None, on_resume=None):
    stage.mkdir()
    set_seed(SEED)
    _, wrapped, agent, cfg = build_training(VARIANT, num_envs, stage, model_file=scene)
    if wrapped.num_envs != num_envs:
        raise ValueError("The environment count differs from the requested training batch")
    planned_updates = UPDATES if stop_after_updates is None else stop_after_updates
    timesteps = planned_updates * ROLLOUT
    agent.init(trainer_cfg=dict(timesteps=timesteps))
    if start is not None:
        agent.load(str(start))
        if on_resume is not None:
            on_resume(agent)
    else:
        cfg = cfg.replace(max_env_steps=timesteps * num_envs)
    agent.set_running_mode("train")
    obs, _ = wrapped.reset()
    write_json(stage / "config.json", dict(stage=stage.name, training=asdict(cfg), reward=stage_config.get("reward_function", VARIANT),
               initial_checkpoint=str(start.relative_to(HERE)) if start is not None else None,
               initial_policy_sha256=weights_hash(agent),
               evaluation_seed=EVAL_SEED, flat_pass_target=PASS_COUNT, planned_updates=planned_updates, **stage_config))
    (stage / "ppo/checkpoints").mkdir(parents=True, exist_ok=True)
    rows = []
    promoted = None
    for step in range(timesteps):
        agent.pre_interaction(timestep=step, timesteps=timesteps)
        with torch.no_grad():
            actions, _, _ = agent.act(obs, timestep=step, timesteps=timesteps)
            next_obs, reward, terminated, truncated, info = wrapped.step(actions)
            agent.record_transition(states=obs, actions=actions, rewards=reward, next_states=next_obs,
                                    terminated=terminated, truncated=truncated, infos=info,
                                    timestep=step, timesteps=timesteps)
        agent.post_interaction(timestep=step, timesteps=timesteps)
        obs = next_obs  # The vector environment resets only its completed rows.
        if (step + 1) % (ROLLOUT * assessment_interval) and step + 1 != timesteps:
            continue
        update = (step + 1) // ROLLOUT
        checkpoint = stage / "ppo/checkpoints" / f"agent_{step + 1}.pt"
        if not checkpoint.is_file():
            agent.save(str(checkpoint))
        scores, passed = assess(checkpoint, update)
        row = dict(update=update, checkpoint=str(checkpoint.relative_to(stage)), **scores)
        rows.append(row)
        write_json(stage / "checks.json", rows)
        print(stage.name, row, flush=True)
        if passed:
            promoted = checkpoint
            break
        if update == stop_after_updates or (stop_if is not None and stop_if(row)):
            break
    if agent.tracking_data:
        agent.write_tracking_data(step + 1, timesteps)
    agent.writer.flush()
    agent.writer.close()
    export_curve(stage, num_envs)
    write_json(stage / "trained.json", dict(updates=update, environment_steps=(step + 1) * num_envs,
               promoted=str(promoted.relative_to(stage)) if promoted else None))
    return promoted


def train_stage(stage, start, scene, flat_scene, *, depth_target=None):
    def assess(checkpoint, update):
        flat, course = check(checkpoint, flat_scene, original=depth_target is not None)
        write_json(stage / f"flat_{update:03d}.json", flat)
        scores = dict(flat_passed=flat["passed"], survived_8s=flat["survived_8s"])
        passed = flat["passed"] >= PASS_COUNT
        if course is not None:
            write_json(stage / f"original_{update:03d}.json", course)
            scores.update(track_metrics(course))
            passed = passed and scores["deep_rough"] >= depth_target
        return scores, passed

    stage_config = dict(height_fraction=0.0 if depth_target is None else SHALLOW_HEIGHT,
                        original_deep_target=depth_target)
    return train_checkpoints(stage, start, scene, stage_config, assess)


def save_flat_replay(result, scene):
    env, wrapped, agent = load_for_evaluation(VARIANT, result, CONFIG, scene)
    poses = []
    record = walking_check(env, wrapped, agent, poses=poses)
    passed = [row for row in record["episodes"] if row["passed"]]
    if not passed:
        return
    row = next((r for r in passed if r["start"] == 1), passed[0])
    poses = np.asarray(poses)
    episode = dict(row, elapsed_s=8.0, final_xyz=poses[-1, row["start"], 3:6])
    save_replays(result / "flat", "H flat 8s", [episode], poses, env.cfg.ctrl_dt, scene, flat_surface=True)


def evaluate_shallow(result):
    with flat_approach_scene(SHALLOW_HEIGHT) as scene:
        envs = load_for_evaluation(VARIANT, result, CONFIG, scene)
        course, _ = course_check(*envs)
    write_json(result / "shallow_evaluation.json", course)


def main():
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    result = HERE / "H_terrain_curriculum/results" / stamp
    result.mkdir(parents=True)
    print(result, flush=True)
    write_json(result / "config.json", dict(experiment="H_terrain_curriculum", reward=VARIANT,
               checkpoint=str(PARENT.relative_to(HERE)), checkpoint_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(),
               evaluation_seed=EVAL_SEED, evaluation_count=EVAL_ENVS, training_seed=SEED, interval=INTERVAL,
               max_updates_per_stage=UPDATES, flat_pass_target=PASS_COUNT, shallow_height_fraction=SHALLOW_HEIGHT))
    with flat_approach_scene() as flat_scene:
        flat, course = check(PARENT, flat_scene, original=True)
        write_json(result / "initial_flat.json", flat)
        write_json(result / "initial_original.json", course)
        entry = track_metrics(course)
        print("Initial flat", flat["passed"], "original", entry, flush=True)
        flat_checkpoint = train_stage(result / "flat", PARENT, flat_scene, flat_scene)
        selected = PARENT
        status = "flat_gate_not_reached"
        if flat_checkpoint:
            selected = flat_checkpoint
            _, flat_course = check(flat_checkpoint, flat_scene, original=True)
            write_json(result / "flat/promoted_original.json", flat_course)
            depth_target = min(EVAL_ENVS, max(entry["deep_rough"], track_metrics(flat_course)["deep_rough"]) + 1)
            with flat_approach_scene(SHALLOW_HEIGHT) as shallow_scene:
                shallow_checkpoint = train_stage(result / "shallow", flat_checkpoint, shallow_scene, flat_scene,
                                                 depth_target=depth_target)
            if shallow_checkpoint:
                selected, status = shallow_checkpoint, "shallow_gate_reached"
            else:
                status = "shallow_gate_not_reached"
        shutil.copyfile(selected, result / "final.pt")
        final_flat, _ = check(result / "final.pt", flat_scene)
        write_json(result / "flat_evaluation.json", final_flat)
        save_flat_replay(result, flat_scene)
    if flat_checkpoint:
        evaluate_shallow(result)
    env, wrapped, agent = load_for_evaluation(VARIANT, result, CONFIG)
    record, poses = course_check(env, wrapped, agent, record_replays=True)
    write_json(result / "evaluation.json", record)
    write_heading_metrics(result, record["episodes"], poses, env.cfg.ctrl_dt, env._route_xy[0])
    write_json(result / "summary.json", dict(status=status, selected=str(selected.relative_to(HERE)),
               flat_passed=final_flat["passed"], initial_flat_passed=flat["passed"],
               initial_original=entry, original=track_metrics(record)))
    episodes = record["episodes"]
    representative = next((r for r in episodes if r["success"]), episodes[1])
    save_replays(result, "H_terrain_curriculum", [representative], poses, env.cfg.ctrl_dt, env.cfg.model_file)


if __name__ == "__main__":
    main()
