"""Learn a warning threshold from N on one START batch and test it on a second."""
from functools import partial

import numpy as np
from scipy.optimize import linear_sum_assignment

from H_terrain_curriculum.curriculum import CONFIG, VARIANT
from J_rough_50.reward import gated_speed
from O_rough_625.experiment import PARENT
from P_bumper_clearance.environment import BumperEnv
from run import course_check, load_for_evaluation, write_json


# Trace columns: body X/Y, bumper gap, bumper over rough, nose-up pitch, FR/FL/RR/RL, physical bumper hit.
X, Y, GAP, ROUGH, PITCH, HIT = 0, 1, 2, 3, 4, 9
FIT_SEED, VALIDATION_SEED = 2030, 2031


def collect(folder, seed, scene=None, label="original"):
    folder.mkdir(parents=True, exist_ok=True)
    env, wrapped, agent = load_for_evaluation(VARIANT, PARENT.parent, CONFIG, scene, checkpoint=PARENT,
                                              seed=seed, reward_fn=gated_speed, env_cls=partial(BumperEnv, trace=True))
    record, _ = course_check(env, wrapped, agent, seed=seed)
    trace = np.asarray(env.trace, dtype=np.float32)
    tracks = [trace[:round(r["elapsed_s"] / env.cfg.ctrl_dt), r["start"]] for r in record["episodes"]]
    np.savez_compressed(folder / f"{label}_{seed}.npz", **{f"start_{i:02}": t for i, t in enumerate(tracks)})
    write_json(folder / f"{label}_{seed}.json", record)
    return tracks


def window(track, t):
    # Exclude the final five control steps to enforce a minimum 50 ms lead.
    return float(track[t - 20:t - 4, GAP].min())


def match_windows(tracks):
    hits, safe = [], {}
    for i, track in enumerate(tracks):
        touches = np.flatnonzero(track[:, HIT])
        if len(touches) and touches[0] >= 50 and track[touches[0] - 5, ROUGH]:
            hits.append((i, int(touches[0])))
        # A safe anchor must survive the following second and advance >= 15 cm.
        candidates = np.arange(50, len(track) - 100, 5)
        ok = (track[candidates - 20, ROUGH] > 0) & (track[candidates, ROUGH] > 0)
        ok &= track[candidates + 100, Y] - track[candidates, Y] >= .15
        if len(touches):
            ok &= candidates + 100 < touches[0]
        if np.any(ok):
            safe[i] = candidates[ok]
    if not hits or not safe:
        return []
    # Match passage position on the same map; use each safe trajectory at most once.
    partners = list(safe)
    costs = np.full((len(hits), len(partners)), 1000.)
    times = np.zeros(costs.shape, dtype=int)
    for k, (i, t) in enumerate(hits):
        for j, partner in enumerate(partners):
            if i == partner:
                continue
            indices = safe[partner]
            d = np.linalg.norm(tracks[partner][indices, :2] - tracks[i][t, :2], axis=1)
            idx = d.argmin()
            costs[k, j], times[k, j] = d[idx], indices[idx]
    pairs = []
    for k, j in zip(*linear_sum_assignment(costs)):
        if costs[k, j] > .75:
            continue
        i, t = hits[k]
        partner, u = partners[j], int(times[k, j])
        pairs.append(dict(hit_start=i, safe_start=partner, hit_step=t+1, safe_step=u+1,
                          match_xy_m=float(costs[k, j]), hit_window_m=window(tracks[i], t),
                          safe_window_m=window(tracks[partner], u),
                          contact_gap_m=float(tracks[i][t, GAP])))
    return pairs


def counts(pairs, threshold):
    return dict(pairs=len(pairs), hits_warned=sum(p["hit_window_m"] < threshold for p in pairs),
                safe_warned=sum(p["safe_window_m"] < threshold for p in pairs))


def describe(tracks, pairs, side):
    """Describe orientation, clearance and stance over matched half-second snippets."""
    snippets = []
    for pair in pairs:
        end = pair[f"{side}_step"]
        snippets.append(tracks[pair[f"{side}_start"]][end - 51:end])
    if not snippets:
        return {}
    frames = np.stack(snippets)
    return dict(sample_times_s=[-.5, -.1, 0.0],
                median_gap_m=np.median(frames[:, [0, 40, 50], GAP], axis=0).tolist(),
                median_nose_up_deg=np.median(frames[:, [0, 40, 50], PITCH], axis=0).tolist(),
                median_contact_fraction_FR_FL_RR_RL=np.median(frames[:, :50, 5:9].mean(axis=1), axis=0).tolist())


def analyze(folder):
    pairs, context = {}, {}
    for seed in (FIT_SEED, VALIDATION_SEED):
        with np.load(folder / f"original_{seed}.npz") as f:
            tracks = [f[key] for key in sorted(f.files)]
        pairs[seed] = match_windows(tracks)
        context[seed] = {side: describe(tracks, pairs[seed], side) for side in ("hit", "safe")}
        context[seed]["total_bumper_contacts"] = sum(bool(np.any(t[:, HIT])) for t in tracks)
    train = pairs[FIT_SEED]
    # Maximize sensitivity + specificity on the calibration set, tie-breaking towards a smaller threshold.
    candidates = np.arange(1, 21) * .005
    def separation(t):
        c = counts(train, t)
        return c["hits_warned"] - c["safe_warned"]
    threshold = float(max(candidates, key=separation))
    batches = {seed: counts(rows, threshold) for seed, rows in pairs.items()}
    with np.load(folder / f"half_{FIT_SEED}.npz") as archive:
        half = [archive[key] for key in sorted(archive.files)]
    exposed = [t[(t[:, ROUGH] > 0) & (t[:, HIT] == 0)] for t in half]
    half_activity = dict(noncontact_rough_steps=sum(map(len, exposed)),
                         steps_below_cutoff=sum(int((t[:, GAP] < threshold).sum()) for t in exposed),
                         starts_below_cutoff=sum(bool(np.any(t[:, GAP] < threshold)) for t in exposed))
    # Require at least four pairs and a majority-correct warning in both classes on both batches.
    passed = all(c["pairs"] >= 4 and c["hits_warned"] * 3 >= 2 * c["pairs"]
                 and (c["pairs"] - c["safe_warned"]) * 3 >= 2 * c["pairs"] for c in batches.values())
    result = dict(fit_seed=FIT_SEED, validation_seed=VALIDATION_SEED, cutoff_m=threshold, passed=passed,
                  window_before_contact_ms=[200, 50], minimum_class_accuracy=2/3, minimum_pairs=4,
                  columns=["body_x_m","body_y_m","gap_m","over_rough","nose_up_deg","FR","FL","RR","RL","contact"],
                  gap_note="Sampled surface distance on a 1 cm grid. Gap is a 0.20 m placeholder outside the rough region.",
                  sample_rate_hz=100, fit_candidates_m=candidates.tolist(),
                  counts=batches, matched_windows=pairs, window_context=context, half_terrain_check=half_activity)
    write_json(folder / "calibration.json", result)
    return result
