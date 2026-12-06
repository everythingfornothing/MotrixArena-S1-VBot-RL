"""Train or evaluate the Section 1 reward experiments."""
import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict
from datetime import datetime
from functools import partial
from importlib import import_module
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
from skrl.trainers.torch import SequentialTrainer
from skrl.utils import set_seed

from environment import ExperimentEnv
from flat_stage import flat_approach_scene, walking_check
from heading_metrics import write_heading_metrics
from replays import save_replays
from motrix_rl.skrl.torch.train.ppo import Trainer, _get_cfg, wrap_env


HERE = Path(__file__).resolve().parent
VARIANTS = ("A_baseline", "D_forward_progress", "F_posture", "G_goal_velocity")
NUM_ENVS = 64
ROLLOUT = 48
UPDATES = 192
SEED = 42
EVAL_SEED = 2026
EVAL_ENVS = 16
G_FORWARD_SPEED = 0.5  # m/s along the nose, as in the runner-up's finetune mode


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def make_environment(variant, num_envs, *, g_forward_speed=G_FORWARD_SPEED, model_file=None, reward_fn=None,
                     env_cls=ExperimentEnv):
    variant_module = import_module(variant + ".reward")
    speed = g_forward_speed if variant == "G_goal_velocity" else None
    if reward_fn is None:
        reward_fn = variant_module.reward
        if variant == "G_goal_velocity" and speed is None:
            reward_fn = partial(reward_fn, world_command=True)
    return env_cls(num_envs, reward_fn, getattr(variant_module, "forward_progress", None),
                   body_forward_speed=speed, model_file=model_file)


def build_agent(variant, wrapped, results=None, *, model_overrides=None):
    settings = dict(
        seed=SEED, num_envs=wrapped.num_envs, rollouts=ROLLOUT, learning_epochs=4, mini_batches=4,
        policy_hidden_layer_sizes=(128, 128, 64), value_hidden_layer_sizes=(128, 128, 64),
        max_env_steps=wrapped.num_envs * ROLLOUT * UPDATES, check_point_interval=ROLLOUT * 24,
    )
    if model_overrides is not None:
        settings.update(model_overrides)
    trainer = Trainer("vbot_navigation_section011", cfg_override=settings)
    cfg = trainer._rlcfg
    models = trainer._make_model(wrapped, cfg)
    if variant in ("F_posture", "G_goal_velocity"):
        torch.nn.init.constant_(models["policy"].log_std_parameter, math.log(0.5))
    agent_cfg = _get_cfg(cfg, wrapped, log_dir=str(results) if results else None)
    agent_cfg["experiment"]["experiment_name"] = "ppo"
    if results:
        agent_cfg["experiment"]["write_interval"] = ROLLOUT * 4
    agent = trainer._make_agent(models, wrapped, agent_cfg)
    return agent, cfg


def build(variant, num_envs, results=None, *, g_forward_speed=G_FORWARD_SPEED, model_file=None, reward_fn=None,
          env_cls=ExperimentEnv, model_overrides=None):
    env = make_environment(variant, num_envs, g_forward_speed=g_forward_speed, model_file=model_file,
                           reward_fn=reward_fn, env_cls=env_cls)
    wrapped = wrap_env(env)
    agent, cfg = build_agent(variant, wrapped, results, model_overrides=model_overrides)
    return env, wrapped, agent, cfg


def weights_hash(agent):
    digest = hashlib.sha256()
    for value in agent.models["policy"].state_dict().values():
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def export_curve(results, num_envs=NUM_ENVS):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(results / "ppo"), size_guidance={"scalars": 0})
    events.Reload()
    rows = {}
    for tag in events.Tags()["scalars"]:
        for entry in events.Scalars(tag):
            rows.setdefault(entry.step, {})[tag] = entry.value
    with (results / "training.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["vector_step", "environment_steps", *sorted(events.Tags()["scalars"])])
        writer.writeheader()
        for step, values in sorted(rows.items()):
            writer.writerow(dict(vector_step=step, environment_steps=step * num_envs, **values))


def train(variant, *, flat_from=None, model_file=None, initial_checkpoint=None, results=None):
    speed = G_FORWARD_SPEED
    stage = {}
    if flat_from is not None:
        parent = json.loads((flat_from / "config.json").read_text())
        if parent["variant"] != variant:
            raise ValueError(f"Checkpoint belongs to {parent['variant']}, requested {variant}")
        speed = parent.get("body_forward_speed")
        stage = dict(training_terrain="flat_approach", parent_run=flat_from.name)
        initial_checkpoint = flat_from / "final.pt"
    elif initial_checkpoint is not None:
        stage = dict(training_terrain="original_course", parent_checkpoint=initial_checkpoint.name,
                     parent_checkpoint_sha256=hashlib.sha256(initial_checkpoint.read_bytes()).hexdigest())
    if results is None:
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
        results = HERE / variant / "results" / stamp
    results.mkdir(parents=True, exist_ok=False)
    print(results, flush=True)
    set_seed(SEED)
    env, wrapped, agent, cfg = build(variant, NUM_ENVS, results, g_forward_speed=speed, model_file=model_file)
    if initial_checkpoint is not None:
        agent.load(str(initial_checkpoint))
    initial_hash = weights_hash(agent)
    write_json(results / "config.json", dict(variant=variant, training=asdict(cfg), updates=UPDATES,
               evaluation_seed=EVAL_SEED, evaluation_envs=EVAL_ENVS, device=str(wrapped.device),
               body_forward_speed=env.cfg.body_forward_speed,
               initial_policy_sha256=initial_hash,
               initial_policy_std=agent.models["policy"].log_std_parameter.detach().exp().cpu().tolist(), **stage))
    trainer = SequentialTrainer(env=wrapped, agents=agent, cfg=dict(
        timesteps=ROLLOUT * UPDATES, headless=True, disable_progressbar=True,
        close_environment_at_exit=False))
    trainer.train()
    final_hash = weights_hash(agent)
    if initial_hash == final_hash:
        raise RuntimeError("Training did not change policy weights")
    agent.save(str(results / "final.pt"))
    agent.writer.flush()
    agent.writer.close()
    export_curve(results)
    write_json(results / "trained.json", dict(environment_steps=NUM_ENVS * ROLLOUT * UPDATES,
               ppo_updates=UPDATES, final_policy_sha256=final_hash))
    return results


def load_for_evaluation(variant, results, saved_config, model_file=None, *, checkpoint=None, seed=EVAL_SEED,
                        reward_fn=None, env_cls=ExperimentEnv, model_overrides=None):
    set_seed(seed)
    # Absent in historical G configs, which used world XY commands.
    env, wrapped, agent, _ = build(variant, EVAL_ENVS, g_forward_speed=saved_config.get("body_forward_speed"),
                                   model_file=model_file, reward_fn=reward_fn, env_cls=env_cls,
                                   model_overrides=model_overrides)
    agent.load(str(checkpoint if checkpoint is not None else results / "final.pt"))
    agent.set_running_mode("eval")
    agent.set_mode("eval")
    return env, wrapped, agent


@torch.no_grad()
def evaluate(variant, results):
    saved_config = json.loads((results / "config.json").read_text())
    if saved_config["variant"] != variant:
        raise ValueError(f"Checkpoint belongs to {saved_config['variant']}, requested {variant}")
    if saved_config.get("training_terrain") == "flat_approach":
        with flat_approach_scene() as scene:
            check = walking_check(*load_for_evaluation(variant, results, saved_config, scene))
        write_json(results / "flat_evaluation.json", check)
        print(f"Flat walking check: {check['passed']}/{check['count']}", flush=True)
    env, wrapped, agent = load_for_evaluation(variant, results, saved_config)
    record, poses = course_check(env, wrapped, agent, record_replays=True)
    write_json(results / "evaluation.json", record)
    print(json.dumps(record["totals"]), flush=True)
    write_heading_metrics(results, record["episodes"], poses, env.cfg.ctrl_dt, env._route_xy[0])
    save_replays(results, variant, record["episodes"], poses, env.cfg.ctrl_dt, env.cfg.model_file)


@torch.no_grad()
def course_check(env, wrapped, agent, *, record_replays=False, seed=EVAL_SEED, fall_details=False, step_observer=None):
    env.record_replays = record_replays
    env.record_fall_details = fall_details
    obs, _ = wrapped.reset()
    poses = [env.state.data.dof_pos.copy()] if record_replays else []
    starts = env._body.get_pose(env.state.data)[:, :3].copy()
    active = np.ones(env.num_envs, dtype=bool)
    reached_ramp = np.zeros(env.num_envs, dtype=bool)
    bumper_contact = np.zeros(env.num_envs, dtype=bool)
    max_y = starts[:, 1].copy()
    max_hold = np.zeros(env.num_envs, dtype=int)
    episodes = []
    for step in range(1, env.cfg.max_episode_steps + 1):
        _, _, outputs = agent.act(obs, timestep=step - 1, timesteps=env.cfg.max_episode_steps)
        obs, _, terminated, truncated, _ = wrapped.step(outputs["mean_actions"])
        last = env.last_step
        if record_replays:
            poses.append(last["dof_pos"])
        reached_ramp |= active & last["ramp"]
        if "bumper_contact" in last:
            bumper_contact |= active & last["bumper_contact"]
        max_y[active] = np.maximum(max_y[active], last["xyz"][active, 1])
        max_hold[active] = np.maximum(max_hold[active], last["stable_steps"][active])
        done = (terminated | truncated).flatten().cpu().numpy()
        if step_observer is not None:
            step_observer(step, active, done)
        for i in np.flatnonzero(active & done):
            episodes.append(dict(start=int(i), start_xyz=starts[i].tolist(), final_xyz=last["xyz"][i].tolist(),
                elapsed_s=step * env.cfg.ctrl_dt, reached_ramp=bool(reached_ramp[i]), success=bool(last["success"][i]),
                fell=bool(last["fell"][i]), outside=bool(last["outside"][i]), wall_contact=bool(last["wall"][i]),
                timed_out=bool(truncated[i].item() and not terminated[i].item()),
                max_y_m=float(max_y[i]), longest_stable_s=max_hold[i] * env.cfg.ctrl_dt))
            if fall_details:
                episodes[-1].update(body_ground=bool(last["body_ground"][i]),
                                    lateral_tilt_fall=bool(last["lateral_tilt_fall"][i]))
            if "bumper_contact" in last:
                episodes[-1]["bumper_contact"] = bool(bumper_contact[i])
            if "termination_details" in last:
                episodes[-1]["termination_details"] = {
                    key: values[i].item() if np.isfinite(values[i]) else None
                    for key, values in last["termination_details"].items()
                }
        active &= ~done
        if not np.any(active):
            break
    if len(episodes) != env.num_envs:
        raise RuntimeError("Incomplete evaluation")
    totals = {key: sum(row[key] for row in episodes) for key in
              ("reached_ramp", "success", "fell", "outside", "wall_contact", "timed_out")}
    record = dict(seed=seed, count=len(episodes), totals=totals,
                  episodes=sorted(episodes, key=lambda row: row["start"]))
    return record, np.asarray(poses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate", type=Path, help="evaluate an existing result directory")
    mode.add_argument("--flat-from", type=Path, help="continue from a result directory on the flat approach")
    args = parser.parse_args()
    if args.flat_from:
        with flat_approach_scene() as scene:
            result_dir = train(args.variant, flat_from=args.flat_from, model_file=scene)
    else:
        result_dir = args.evaluate if args.evaluate else train(args.variant)
    evaluate(args.variant, result_dir)
