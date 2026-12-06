"""Equal-budget continuations from N using the calibrated bumper clearance."""
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

from J_rough_50.curriculum import COUNTS, HALF_HEIGHT, HEIGHT, start_positions
from K_foot_contacts.curriculum import read
from N_observation_history.environment import LAGS
from N_observation_history.experiment import EVAL_SEEDS, UPDATES, continue_and_evaluate
from O_rough_625.experiment import PARENT
from P_bumper_clearance.environment import BumperEnv, COST_PER_SECOND, GRID_M
from run import EVAL_ENVS, HERE, NUM_ENVS, ROLLOUT, SEED, write_json


def run_arm(root, arm, threshold):
    (root / arm).mkdir()
    name = "J_rough_50.reward.gated_speed"
    if threshold is not None:
        name += " minus P_bumper_clearance.environment.clearance_cost (rough patch)"
    settings = dict(reward_function=name, threshold_m=threshold,
                    max_penalty_per_second=COST_PER_SECOND if threshold is not None else 0.0)
    return continue_and_evaluate(root, arm, PARENT, partial(BumperEnv, threshold=threshold),
                                 LAGS, HALF_HEIGHT, "P", reward_settings=settings)


def train_and_compare(root, threshold):
    arms = {"control": None, "clearance": threshold}
    write_json(root / "config.json", dict(parent=str(PARENT.relative_to(HERE)),
               parent_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(),
               training_seed=SEED, evaluation_seeds=EVAL_SEEDS, terrain_counts=COUNTS,
               terrain_height_fractions=[0, HEIGHT, HALF_HEIGHT], frame_lags=LAGS, grid_m=GRID_M,
               threshold_m=arms, max_penalty_per_second=COST_PER_SECOND, control_dt=.01,
               fixed_updates=UPDATES, steps_per_arm=NUM_ENVS * ROLLOUT * UPDATES,
               eval_terrains=["original", "flat15"], video_seed=2026, video_start=1))
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        jobs = {arm: pool.submit(run_arm, root, arm, t) for arm, t in arms.items()}
        results = {arm: job.result() for arm, job in jobs.items()}
    for terrain in ("original", "flat15"):
        for seed in EVAL_SEEDS:
            path = f"evaluation/{terrain}/{seed}/episodes.json"
            expected = start_positions(read(PARENT.parent / path))
            for arm in arms:
                record = read(root / arm / path)
                if len(expected) != EVAL_ENVS or start_positions(record) != expected:
                    raise RuntimeError(f"Unpaired evaluation {arm}/{terrain}/{seed}")
                if any("bumper_contact" not in r for r in record["episodes"]):
                    raise RuntimeError("Missing physical contact measurement")
    write_json(root / "summary.json", results)
    print("Completed experiment P", root, flush=True)
