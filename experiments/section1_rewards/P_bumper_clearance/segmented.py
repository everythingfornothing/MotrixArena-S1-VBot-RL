"""Continue the segmented P experiment or train on the original course from START."""
import hashlib
import shutil
from datetime import datetime
from functools import partial, reduce
from zoneinfo import ZoneInfo

import numpy as np

from H_terrain_curriculum.curriculum import evaluation_rng, train_checkpoints
from I_rough_375.curriculum import MixedTerrainBatch
from J_rough_50.curriculum import start_positions
from J_rough_50.reward import gated_speed
from K_foot_contacts.curriculum import read
from N_observation_history.environment import LAGS
from N_observation_history.experiment import EVAL_SEEDS, evaluate
from P_bumper_clearance.environment import BumperEnv
from P_bumper_clearance.original_reward import EXTREME_PLANAR_SPEED_MPS, WEIGHTS, OriginalCourseRewardEnv, reward_components
from P_bumper_clearance.reward_audit import RewardAudit
from P_bumper_clearance.segmented_environment import (
    BANK_SIZE, FOOT_CLEARANCE, ROUGH_Y, SPAWN_COUNTS, TOP_OFFSETS, VALIDATION_STEPS,
    YAW_NOISE_DEG, SegmentedBumperEnv,
)
from flat_stage import flat_approach_scene
from run import HERE, ROLLOUT, build_agent, make_environment, wrap_env, write_json


COUNTS = (128, 128, 256, 512)
HEIGHTS = (0.0, 0.5, 0.75, 1.0)
UPDATES = 400
INTERVAL = 100
FRESH_OBS_DIM = 284
FRESH_NUM_ENVS = 1024
FRESH_START_X_OFFSETS_M = (-0.1, 0.1)
FRESH_START_Y_OFFSETS_M = (-0.1, 0.1)
FRESH_MODEL = dict(policy_hidden_layer_sizes=(512, 256, 128),
                   value_hidden_layer_sizes=(512, 256, 128),
                   activation="ELU", share_policy_value_features=False)
Q_CLEARANCE_THRESHOLD_M = 0.035


def build_training(variant, num_envs, results, *, model_file, threshold, platform_stop_cost=None):
    if num_envs != sum(COUNTS):
        raise ValueError("The segmented P run requires the configured 1,024 environments")
    envs = []
    for count, scene, cls in zip(COUNTS, model_file, (BumperEnv, BumperEnv, SegmentedBumperEnv, SegmentedBumperEnv),
                                 strict=True):
        envs.append(make_environment(variant, count, model_file=scene, reward_fn=gated_speed,
                                     env_cls=partial(cls, threshold=threshold, platform_stop_cost=platform_stop_cost)))
    checks = {}
    for env in envs[2:]:
        state = env.init_state()
        region = env.regions
        poses = env._body.get_pose(state.data)
        y, roll_rows = poses[:, 1], region != "start"
        for name, bounds in (("rough", ROUGH_Y), ("top", env.top_y)):
            selected = y[region == name]
            if not np.all((selected >= bounds[0]) & (selected <= bounds[1])):
                raise RuntimeError(f"Invalid {name} start positions")
        min_gap = float(env.foot_clearance(state.data)[roll_rows].min())
        if min_gap < FOOT_CLEARANCE - 1e-5:
            raise RuntimeError("A sampled segmented start penetrates the terrain")
        for _ in range(2):
            state = env.step(np.zeros((env.num_envs, 12), dtype=np.float32))
            if state.done.any():
                raise RuntimeError("A sampled start terminated during the first two PD steps")
        checks[str(env.num_envs)] = dict(counts=env.spawn_counts, pose_banks=env.spawn_validation,
                                        actual_batch_minimum_clearance_m=min_gap, initial_batch_verified=True)
    write_json(results / "spawn_validation.json", checks)
    print("Spawn clearance and first two PD steps passed for all 768 hard-terrain rows.", flush=True)
    batch = reduce(MixedTerrainBatch, map(wrap_env, envs))
    with evaluation_rng():
        agent, cfg = build_agent(variant, batch, results)
    return envs, batch, agent, cfg


def validate_start_spawns(env):
    state = env.init_state()
    poses = env._body.get_pose(state.data)
    feet = np.stack([foot.get_pose(state.data)[:, :3] for foot in env.feet], axis=1)
    radii = np.array([foot.size[0] for foot in env.feet])
    floor_center = env.start_floor.get_pose(state.data)[:, :3]
    feet_margin = env.start_floor.size[:2] - np.abs(feet[:, :, :2] - floor_center[:, None, :2])
    gaps = feet[:, :, 2] - radii - (floor_center[:, 2] + env.start_floor.size[2])[:, None]
    if np.any(feet_margin < radii[None, :, None]) or np.any(np.abs(gaps) > 1e-5):
        raise RuntimeError("START reset placed a foot off the platform or away from its top surface")

    heading = env._get_heading_from_quat(poses[:, 3:7])
    heading_from_forward = np.abs(np.rad2deg(heading - np.pi / 2))
    actions = np.zeros((env.num_envs, env.action_space.shape[0]), dtype=np.float32)
    for _ in range(2):
        state = env.step(actions)
        if state.done.any() or not state.obs[:, 67:71].all():
            raise RuntimeError("A START reset did not keep all four feet supported during the first two PD steps")
    return dict(num_envs=env.num_envs, min_foot_gap_m=float(gaps.min()), max_foot_gap_m=float(gaps.max()),
                max_heading_deviation_deg=float(heading_from_forward.max()), validated_control_steps=2)


def build_fresh_training(variant, num_envs, results, *, model_file, env_cls=OriginalCourseRewardEnv,
                         reward_fn=reward_components, model_overrides=None):
    if model_file is not None or num_envs != FRESH_NUM_ENVS:
        raise ValueError("Fresh training uses 1,024 environments on the original Section 1 course")
    env = make_environment(variant, num_envs, reward_fn=reward_fn, env_cls=partial(
        env_cls, threshold=Q_CLEARANCE_THRESHOLD_M, spawn_x_offsets_m=FRESH_START_X_OFFSETS_M,
        spawn_y_offsets_m=FRESH_START_Y_OFFSETS_M))
    batch = wrap_env(env)
    with evaluation_rng():
        checks = validate_start_spawns(env)
        agent, cfg = build_agent(variant, batch, results, model_overrides={**FRESH_MODEL, **(model_overrides or {})})
    env.reward_audit = RewardAudit(results, num_envs, cfg.rollouts, cfg.discount_factor, env.cfg.ctrl_dt)
    write_json(results / "spawn_validation.json", checks)
    print(f"Validated {num_envs} START spawns on {env.cfg.model_file}: {checks}", flush=True)
    model = agent.models["policy"]
    if model.num_observations != FRESH_OBS_DIM or model.share_features:
        raise RuntimeError("Fresh training requires 284 observations and separate policy/value trunks")
    actor_params = sum(p.numel() for p in model.policy_net.parameters())
    actor_params += sum(p.numel() for p in model.mean_layer.parameters()) + model.log_std_parameter.numel()
    critic_params = sum(p.numel() for p in model.value_net.parameters())
    critic_params += sum(p.numel() for p in model.value_layer.parameters())
    print(f"PyTorch PPO on {batch.device}, observations {batch.observation_space.shape}", flush=True)
    print(f"Actor ({actor_params:,} parameters): {model.policy_net}\n{model.mean_layer}", flush=True)
    print(f"Critic ({critic_params:,} parameters): {model.value_net}\n{model.value_layer}", flush=True)
    return (env,), batch, agent, cfg


def train_fresh_original(additional_updates=UPDATES, *, results=None):
    """Start with random weights on the original course using Q's observations."""
    if additional_updates < 1:
        raise ValueError("The number of PPO updates must be positive")
    if results is None:
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
        results = HERE / "P_bumper_clearance/results" / f"fresh_original_{stamp}"
    folder = results / "clearance"
    folder.mkdir(parents=True)
    settings = dict(reward_function="P_bumper_clearance.original_reward.reward_components",
                    reward_weights=WEIGHTS,
                    termination=dict(body_tilt_deg=60.0, extreme_planar_speed_mps=EXTREME_PLANAR_SPEED_MPS),
                    terrain_counts=[FRESH_NUM_ENVS], terrain_height_fractions=[1.0], spawn_region="START",
                    spawn_x_offsets_m=FRESH_START_X_OFFSETS_M, spawn_y_offsets_m=FRESH_START_Y_OFFSETS_M,
                    obs_dim=FRESH_OBS_DIM, frame_lags=LAGS, threshold_m=Q_CLEARANCE_THRESHOLD_M)
    write_json(results / "config.json", dict(initial_checkpoint=None, additional_updates=additional_updates,
               model=FRESH_MODEL, evaluation_seeds=EVAL_SEEDS, **settings))
    stage = folder / "training"
    summary = {}
    print(f"Fresh original-course Q run: {results}", flush=True)

    def assess(checkpoint, update):
        target = results / f"update_{update:03d}"
        env_cls = partial(OriginalCourseRewardEnv, threshold=Q_CLEARANCE_THRESHOLD_M)
        batches = {}
        with evaluation_rng():
            for seed in EVAL_SEEDS:
                batches[seed] = evaluate(checkpoint, "clearance", "original", None, seed, target,
                    env_cls=env_cls, experiment=f"Fresh original course {update}", save_video=update == additional_updates,
                    model_overrides=FRESH_MODEL, compare_control=False, reward_fn=reward_components)
                record = read(target / f"clearance/evaluation/original/{seed}/episodes.json")
                batches[seed]["rough_three_m"] = sum(row["max_y_m"] >= 1.5 for row in record["episodes"])
        totals = {key: sum(batch[key] for batch in batches.values()) for key in batches[EVAL_SEEDS[0]]}
        summary[update] = dict(original=totals, batches=batches)
        write_json(results / "summary.json", summary)
        return dict(totals=totals), False

    train_checkpoints(stage, None, None, settings, assess, build_training=build_fresh_training,
                      num_envs=FRESH_NUM_ENVS, stop_after_updates=additional_updates, assessment_interval=INTERVAL)
    last = read(stage / "checks.json")[-1]
    shutil.copyfile(stage / last["checkpoint"], folder / "final.pt")
    return results


def train_segmented(source):
    parent = read(source / "config.json")
    offset = parent["milestone_updates"][-1]
    if offset != 816 or parent["added_updates"] != 240:
        raise ValueError("Expected the retained P checkpoint from the earlier run's 240th update")
    source_checkpoint = source / "clearance/final.pt"
    weight_hash = hashlib.sha256(source_checkpoint.read_bytes()).hexdigest()
    if weight_hash != parent["retained_checkpoint_sha256"]:
        raise RuntimeError("The retained P checkpoint was changed")
    reward = read(source / "clearance/training/config.json")["reward_function"]
    threshold = parent["threshold_m"]["clearance"]
    training = dict(reward_function=reward, terrain_counts=COUNTS, terrain_height_fractions=HEIGHTS,
                    segmented_spawns=SPAWN_COUNTS, threshold_m=threshold,
                    initial_p_update=offset, final_p_update=offset + UPDATES)
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    root = source / f"segmented_{stamp}"
    folder = root / "clearance"
    folder.mkdir(parents=True)
    added_steps = sum(COUNTS) * ROLLOUT * UPDATES
    write_json(root / "config.json", dict(source=str(source.relative_to(HERE)), initial_checkpoint_sha256=weight_hash,
               terrain_counts=COUNTS, terrain_height_fractions=HEIGHTS, segmented_spawns=SPAWN_COUNTS,
               segmented_rough_y_m=ROUGH_Y, segmented_yaw_noise_deg=YAW_NOISE_DEG, top_entry_offsets_m=TOP_OFFSETS,
               bank_size_per_region=BANK_SIZE, spawn_clearance_m=FOOT_CLEARANCE, bank_validation_steps=VALIDATION_STEPS,
               evaluation_seeds=EVAL_SEEDS, assessment_interval=INTERVAL, additional_updates=UPDATES,
               added_steps=added_steps, cumulative_steps=parent["cumulative_steps_per_arm"] + added_steps,
               initial_p_update=offset, cumulative_p_updates=offset + UPDATES))
    print(f"Segmented P run: {root}", flush=True)
    baseline = read(source / "summary.json")[str(offset)]["clearance"]["original"]
    reference_dir = source / f"update_{offset:03d}" / "clearance/evaluation/original"
    references = {seed: read(reference_dir / str(seed) / "episodes.json") for seed in EVAL_SEEDS}
    baseline["rough_three_m"] = sum(row["max_y_m"] >= 1.5 for record in references.values()
                                    for row in record["episodes"])
    summary = {0: dict(cumulative_p_update=offset, original=baseline)}

    def assess(checkpoint, update):
        cumulative = offset + update
        target = root / f"update_{cumulative:03d}"
        eval_env = partial(BumperEnv, threshold=threshold)
        batches = {}
        with evaluation_rng():
            for seed in EVAL_SEEDS:
                batches[seed] = evaluate(checkpoint, "clearance", "original", None, seed, target,
                                          env_cls=eval_env, experiment=f"P segmented {cumulative}", save_video=update == UPDATES)
                relative = f"clearance/evaluation/original/{seed}/episodes.json"
                record = read(target / relative)
                if start_positions(record) != start_positions(references[seed]):
                    raise RuntimeError(f"Unpaired original-course starts for {seed}")
                batches[seed]["rough_three_m"] = sum(e["max_y_m"] >= 1.5 for e in record["episodes"])
        totals = {metric: sum(batch[metric] for batch in batches.values()) for metric in batches[EVAL_SEEDS[0]]}
        summary[update] = dict(cumulative_p_update=cumulative, original=totals, batches=batches)
        write_json(root / "summary.json", summary)
        print(f"Evaluation after {update} added updates: {totals}", flush=True)
        return dict(cumulative_update=cumulative, totals=totals), False

    stage = folder / "training"
    with flat_approach_scene() as flat, flat_approach_scene(HEIGHTS[1]) as medium, flat_approach_scene(HEIGHTS[2]) as rough:
        train_checkpoints(stage, source_checkpoint, (flat, medium, rough, None), training, assess,
                          build_training=partial(build_training, threshold=threshold), num_envs=sum(COUNTS),
                          stop_after_updates=UPDATES, assessment_interval=INTERVAL)
    last = read(stage / "checks.json")[-1]
    if last["update"] != UPDATES or tuple(summary) != (0, 100, 200, 300, 400):
        raise RuntimeError("The segmented continuation is incomplete")
    shutil.copyfile(stage / last["checkpoint"], folder / "final.pt")
    print(f"Finished segmented P run: {root}", flush=True)
