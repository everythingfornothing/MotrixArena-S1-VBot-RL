"""Calibrate the front-bumper warning and run matched P continuations if it transfers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from zoneinfo import ZoneInfo

from flat_stage import flat_approach_scene
from P_bumper_clearance.calibration import FIT_SEED, VALIDATION_SEED, analyze, collect
from run import HERE, NUM_ENVS


def measure(root, seed, half=False):
    if half:
        with flat_approach_scene(.5) as scene:
            collect(root / "diagnosis", seed, scene, "half")
    else:
        collect(root / "diagnosis", seed)
    print("Completed N traces", seed, "half" if half else "original", flush=True)


def main():
    root = HERE / "P_bumper_clearance/results" / datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    root.mkdir(parents=True)
    print("Experiment P", root, flush=True)
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(measure, root, seed) for seed in (FIT_SEED, VALIDATION_SEED)]
        jobs.append(pool.submit(measure, root, FIT_SEED, True))
        for job in jobs:
            job.result()
    diagnostic = analyze(root / "diagnosis")
    print("Warning calibration", diagnostic["counts"], diagnostic["cutoff_m"], diagnostic["passed"], flush=True)
    if diagnostic["passed"]:
        from P_bumper_clearance.experiment import train_and_compare
        train_and_compare(root, diagnostic["cutoff_m"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--continue-from", type=Path, help="continue both arms of a completed P run to 384 updates")
    resume.add_argument("--continue-clearance", type=Path, help="continue the P clearance arm from a completed P extension")
    resume.add_argument("--segmented-from", type=Path, help="run the four-terrain segmented continuation from P update 240")
    resume.add_argument("--fresh-original", "--fresh-segmented", action="store_true",
                        help="train from random weights with 1,024 START spawns on the original course")
    parser.add_argument("--num-envs", type=int, help="training environments per arm")
    parser.add_argument("--additional-updates", type=int, help="PPO updates for a continuation or a fresh run")
    parser.add_argument("--hard-height", type=float, help="height fraction for the hardest training terrain")
    parser.add_argument("--evaluate-after", type=int, nargs="+", default=(), help="evaluate after these added PPO updates")
    parser.add_argument("--checkpoint-after", type=int, help="resume from a numbered checkpoint within the source clearance run")
    args = parser.parse_args()
    if args.fresh_original:
        from P_bumper_clearance.segmented import FRESH_NUM_ENVS, UPDATES, train_fresh_original

        if (args.num_envs not in (None, FRESH_NUM_ENVS) or args.hard_height is not None
                or args.evaluate_after or args.checkpoint_after is not None):
            parser.error("the fresh run uses 1,024 original-course environments and the default evaluation schedule")
        updates = UPDATES if args.additional_updates is None else args.additional_updates
        if updates < 1:
            parser.error("--additional-updates must be positive")
        train_fresh_original(updates)
    elif args.segmented_from:
        from P_bumper_clearance.segmented import train_segmented
        train_segmented(args.segmented_from.resolve())
    elif args.continue_from or args.continue_clearance:
        from P_bumper_clearance.long_training import extend
        source = args.continue_from or args.continue_clearance
        num_envs = NUM_ENVS if args.num_envs is None else args.num_envs
        extend(source.resolve(), clearance_only=args.continue_clearance is not None, num_envs=num_envs,
               additional_updates=args.additional_updates, hard_height=args.hard_height, evaluate_after=args.evaluate_after,
               checkpoint_after=args.checkpoint_after)
    elif (args.num_envs is not None or args.additional_updates is not None or args.hard_height is not None
          or args.evaluate_after or args.checkpoint_after is not None):
        parser.error("training overrides require a continuation or --fresh-original")
    else:
        main()
