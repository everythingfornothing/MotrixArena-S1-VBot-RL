"""Log applied rewards and compare progress with terminal cost in the same discounted return."""
import csv

import numpy as np

from P_bumper_clearance.original_reward import DOF_VEL_DIAGNOSTIC_RAD_S, NAVIGATION_TERMS, TERMINATION_DETAILS, WEIGHTS


TERMS = (*WEIGHTS, "bumper_clearance")
FAILURE_FIELDS = (
    "ppo_update", "vector_step", "env", "episode_steps", "fell", "outside", "wall",
    "positive_forward_progress", "positive_navigation", "positive_all", "failure_cost", "net_return",
    "forward_exceeds_failure", "navigation_exceeds_failure", "all_positive_exceeds_failure",
    "tail_steps", "tail_positive_forward_progress", "tail_positive_navigation", "tail_positive_all",
    "tail_failure_cost", "tail_net_return", "tail_navigation_exceeds_failure",
    "final_x_m", "final_y_m", "final_z_m", *TERMINATION_DETAILS,
)


class RewardAudit:
    def __init__(self, path, num_envs, rollout, gamma, dt, *, additional_terms=()):
        self.path = path
        self.terms = (*TERMS, *additional_terms)
        self.num_envs = num_envs
        self.rollout = rollout
        self.gamma = gamma
        self.tail_length = round(1. / dt)
        self.step = 0
        self.returns = np.zeros((num_envs, 4), dtype=np.float64)
        self.tails = np.zeros((self.tail_length, num_envs, 4), dtype=np.float32)
        self.lengths = np.zeros(num_envs, dtype=int)
        self.weights = np.ones(num_envs, dtype=np.float64)
        self.tail_weights = gamma ** np.arange(self.tail_length)
        self.failures = []
        self.reset_rollout()
        self.write_rows("failure_returns.csv", FAILURE_FIELDS, [])

    def reset_rollout(self):
        self.rewards = dict.fromkeys((*self.terms, "total"), 0.)
        self.peaks = dict.fromkeys(("raw_action_abs_max", "applied_action_abs_max", "target_offset_rad_max",
                                    "torque_abs_max_nm", "joint_velocity_abs_max_rad_s"), 0.)
        self.counts = dict.fromkeys(("raw_action_outside_unit", "torque_at_limit", "joint_velocity_gt_30_rad_s"), 0)
        self.control_values = 0

    def reset_episodes(self):
        self.returns.fill(0.)
        self.tails.fill(0.)
        self.lengths.fill(0)
        self.weights.fill(1.)

    def observe_control(self, raw, applied, torque, velocity, torque_limits, action_scale):
        if not all(np.isfinite(signal).all() for signal in (applied, torque, velocity)):
            raise FloatingPointError("Non-finite actuator command or joint velocity")
        raw, applied, torque, velocity = map(np.abs, (raw, applied, torque, velocity))
        measurements = (raw.max(), applied.max(), applied.max() * action_scale, torque.max(), velocity.max())
        for key, measurement in zip(self.peaks, measurements, strict=True):
            self.peaks[key] = max(self.peaks[key], float(measurement))
        self.counts["raw_action_outside_unit"] += np.count_nonzero(raw > 1.)
        self.counts["torque_at_limit"] += np.count_nonzero(torque >= torque_limits - 1e-5)
        self.counts["joint_velocity_gt_30_rad_s"] += np.count_nonzero(velocity > DOF_VEL_DIAGNOSTIC_RAD_S)
        self.control_values += raw.size

    def record(self, terms, reward, done, outcome):
        weighted = np.stack([terms[key] for key in self.terms], axis=1)
        if not np.allclose(weighted.sum(axis=1), reward, atol=2e-6):
            raise RuntimeError("Logged weighted components do not sum to the PPO reward")
        for key, value in zip(self.terms, weighted.sum(axis=0, dtype=np.float64), strict=True):
            self.rewards[key] += float(value)
        self.rewards["total"] += float(reward.sum(dtype=np.float64))
        positive = np.maximum(weighted, 0.)
        positive_navigation = np.sum([np.maximum(terms[k], 0.) for k in NAVIGATION_TERMS], axis=0)
        step_terms = np.column_stack((np.maximum(terms["forward_progress"], 0.), positive_navigation,
                                      positive.sum(axis=1), reward))
        self.returns += self.weights[:, None] * step_terms
        self.tails[self.step % self.tail_length] = step_terms
        self.lengths += 1
        self.step += 1
        update = (self.step - 1) // self.rollout + 1

        failure = terms["termination"]
        details = outcome.get("termination_details", {})
        positions = outcome.get("xyz")
        for row in np.flatnonzero(failure < 0.):
            if not done[row]:
                raise RuntimeError("A failed row did not terminate")
            steps = int(self.lengths[row])
            progress, navigation, all_positive, net_return = self.returns[row]
            cost = float(-failure[row] * self.weights[row])
            count = min(self.tail_length, steps)
            indices = np.arange(self.step - count, self.step) % self.tail_length
            tail_progress, tail_navigation, tail_positive, tail_net = self.tail_weights[:count] @ self.tails[indices, row]
            tail_cost = float(-failure[row] * self.tail_weights[count - 1])
            diagnostics = {key: values[row].item() if np.isfinite(values[row]) else None
                           for key, values in details.items()}
            if positions is not None:
                diagnostics.update(zip(("final_x_m", "final_y_m", "final_z_m"), positions[row].tolist(), strict=True))
            self.failures.append(dict(ppo_update=update, vector_step=self.step, env=int(row), episode_steps=steps,
                fell=bool(outcome["fell"][row]), outside=bool(outcome["outside"][row]), wall=bool(outcome["wall"][row]),
                positive_forward_progress=progress, positive_navigation=navigation, positive_all=all_positive,
                failure_cost=cost, net_return=net_return, forward_exceeds_failure=progress > cost,
                navigation_exceeds_failure=navigation > cost, all_positive_exceeds_failure=all_positive > cost,
                tail_steps=count, tail_positive_forward_progress=tail_progress, tail_positive_navigation=tail_navigation,
                tail_positive_all=tail_positive, tail_failure_cost=tail_cost, tail_net_return=tail_net,
                tail_navigation_exceeds_failure=tail_navigation > tail_cost, **diagnostics))

        self.weights *= self.gamma
        self.weights[done] = 1.
        self.returns[done] = 0.
        self.lengths[done] = 0
        if self.step % self.rollout == 0:
            transitions = self.num_envs * self.rollout
            row = dict(ppo_update=update, transitions=transitions, failures=len(self.failures),
                       falls=sum(f["fell"] for f in self.failures),
                       tilt_only_in_rough=sum(f.get("tilt_only_in_rough", False) for f in self.failures),
                       extreme_speed_failures=sum(f.get("extreme_speed", False) for f in self.failures),
                       nonfinite_state_failures=sum(f.get("nonfinite_state", False) for f in self.failures),
                       falls_forward_exceeds_failure=sum(f["fell"] and f["forward_exceeds_failure"] for f in self.failures),
                       falls_navigation_exceeds_failure=sum(f["fell"] and f["navigation_exceeds_failure"] for f in self.failures),
                       falls_tail_navigation_exceeds_failure=sum(f["fell"] and f["tail_navigation_exceeds_failure"] for f in self.failures))
            row.update({f"mean_{key}": value / transitions for key, value in self.rewards.items()})
            row.update(self.peaks)
            row.update({f"{key}_fraction": value / self.control_values for key, value in self.counts.items()})
            self.write_rows("reward_terms.csv", row.keys(), [row])
            self.write_rows("failure_returns.csv", FAILURE_FIELDS, self.failures)
            self.failures.clear()
            self.reset_rollout()

    def write_rows(self, filename, fields, rows):
        with (self.path / filename).open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerows(rows)
