"""First-section experiment environment shared by the reward variants."""
from inspect import signature

import numpy as np

from motrix_envs.navigation.vbot.cfg import VBotSection011EnvCfg
from motrix_envs.navigation.vbot.vbot_section011_np import VBotSection011Env


class ExperimentEnv(VBotSection011Env):
    def __init__(self, num_envs, reward_fn, progress_fn=None, *, body_forward_speed=None, model_file=None,
                 platform_stop_cost=None, spawn_x_offsets_m=None, spawn_y_offsets_m=None,
                 stop_at_goal=True, max_command_yaw_rate=1.0):
        cfg = VBotSection011EnvCfg(body_forward_speed=body_forward_speed, stop_at_goal=stop_at_goal,
                                   max_command_yaw_rate=max_command_yaw_rate)
        if model_file is not None:
            cfg.model_file = str(model_file)
        if spawn_x_offsets_m is not None:
            cfg.spawn_x_offsets_m = spawn_x_offsets_m
        if spawn_y_offsets_m is not None:
            cfg.spawn_y_offsets_m = spawn_y_offsets_m
        super().__init__(cfg, num_envs)
        self.platform_stop_cost = platform_stop_cost
        self.platform_stop_samples = 0
        self.platform_stop_cost_sum = 0.0
        self.reward_fn = reward_fn
        reward_parameters = signature(reward_fn).parameters
        self.reward_uses_tilt = "tilt_rad" in reward_parameters
        self.reward_uses_goal_vector = "goal_vector_xy" in reward_parameters
        self.reward_uses_gyro_xy = "gyro_xy" in reward_parameters
        self.progress_fn = progress_fn
        self.record_replays = False
        self.record_fall_details = False
        self.platform = self.model.get_geom("C_finish_platform")
        self.foot_pairs = np.array([
            (self.model.get_geom_index(name), self.platform.index)
            for name in self.cfg.asset.foot_names
        ], dtype=np.uint32)

    def reset(self, data, done=None):
        obs, info = super().reset(data, done)
        info["stable_steps"] = np.zeros(data.shape[0], dtype=np.int32)
        if self.progress_fn is not None:
            info["previous_base_pose"] = self._body.get_pose(data).copy()
        return obs, info

    def _step_reward(self, state, progress, stable, failed, command, velocity, reward_inputs):
        return self.reward_fn(progress, stable, failed, self.cfg.ctrl_dt, command, velocity, **reward_inputs)

    def _additional_failure(self):
        return False

    def _platform_result(self, state, pose, center, linear, gyro, gravity, failed):
        xy = pose[:, :2]
        distance = state.info["previous_distance"]
        stable = (
            (distance <= 0.35)
            & np.all(np.abs(xy - center[:, :2]) <= self.platform.size[:2], axis=1)
            & (pose[:, 2] > center[:, 2] + self.platform.size[2] + 0.12)
            & (gravity[:, 2] < -0.9) & (np.linalg.norm(linear, axis=1) <= 0.15)
            & (np.linalg.norm(gyro, axis=1) <= 0.35) & ~failed
        )
        if np.any(stable):
            supports = self.model.get_contact_query(state.data[stable]).is_colliding(self.foot_pairs)
            stable[stable] = supports.sum(axis=1) >= 2
        hold = np.where(stable, state.info["stable_steps"] + 1, 0)
        state.info["stable_steps"] = hold
        success = hold >= round(1.0 / self.cfg.ctrl_dt)
        return stable, success

    def update_state(self, state):
        # Use the velocity commands seen by the policy before taking this action.
        command = state.obs[:, 45:48] / self.commands_scale
        reward_inputs = {}
        if self.reward_uses_goal_vector:
            # World XY goal offset in the same observation as the command. A
            # waypoint switch during the physics step applies to the next action.
            reward_inputs["goal_vector_xy"] = state.obs[:, 60:62].copy()
        old_distance = state.info["previous_distance"]
        # Observation 64 is the signed bearing to the active waypoint, divided by pi.
        old_bearing = state.obs[:, 64]
        old_waypoint = state.info["waypoint_index"].copy()
        state = super().update_state(state)
        data = state.data
        pose = self._body.get_pose(data)
        xy = pose[:, :2]
        linear = self.model.get_sensor_value(self.cfg.sensor.base_linvel, data)
        gyro = self.model.get_sensor_value(self.cfg.sensor.base_gyro, data)
        gravity = state.obs[:, 6:9]
        # Map inner wall faces and far edge of the finish platform (world metres).
        far_edge_y = self.cfg.finish_xy[1] + self.platform.size[1]
        outside = (np.abs(xy[:, 0]) > 5) | (xy[:, 1] < -3.5) | (xy[:, 1] > far_edge_y)
        tilted = gravity[:, 2] > -0.5
        wall = np.linalg.norm(self.model.get_sensor_value("base_wall_contact", data), axis=1) > 0.01
        floor_contact = self.model.get_sensor_value("base_floor_contact", data)
        rough_contact = self.model.get_sensor_value("base_rough_contact", data)
        ground = (np.linalg.norm(floor_contact, axis=1) > 0.01) | (np.linalg.norm(rough_contact, axis=1) > 0.01)
        fall = ground | tilted
        collision = state.terminated
        failed = collision | outside | tilted | self._additional_failure()
        center = self.platform.get_pose(data)[:, :3]
        distance = state.info["previous_distance"]
        stable, success = self._platform_result(state, pose, center, linear, gyro, gravity, failed)
        # Euler yaw rate from body-frame angular velocity and projected gravity.
        # Use the roll/pitch relation only while the body is away from the pitch singularity.
        yaw_rate = -(gravity[:, 1] * gyro[:, 1] + gravity[:, 2] * gyro[:, 2]) / np.maximum(
            gravity[:, 1] ** 2 + gravity[:, 2] ** 2, 1e-5)
        velocity = np.column_stack((linear[:, :2], yaw_rate))
        heading_active = ((old_waypoint == state.info["waypoint_index"])
                          & (old_distance > 0.35) & (distance > 0.35) & ~failed)
        heading_improvement = np.where(heading_active, np.pi * (np.abs(old_bearing) - np.abs(state.obs[:, 64])), 0.0)
        progress = old_distance - distance
        if self.progress_fn is not None:
            previous = state.info["previous_base_pose"]
            # Both ends of the movement are measured against the target of this action,
            # including the step on which the waypoint changes.
            progress = self.progress_fn(previous[:, :2], xy, self._route_xy[old_waypoint],
                                        self._get_heading_from_quat(previous[:, 3:7]),
                                        self._get_heading_from_quat(pose[:, 3:7]))
            state.info["previous_base_pose"] = pose.copy()
        reward_inputs["heading_improvement"] = heading_improvement
        if self.reward_uses_tilt:
            reward_inputs["tilt_rad"] = np.arctan2(np.linalg.norm(gravity[:, :2], axis=1), -gravity[:, 2])
        if self.reward_uses_gyro_xy:
            reward_inputs["gyro_xy"] = gyro[:, :2]
        state.reward = self._step_reward(state, progress, stable, failed, command, velocity, reward_inputs)
        if self.platform_stop_cost is not None:
            stopping = (distance < 0.30) & (command == 0).all(axis=1) & ~failed
            stopping &= np.all(np.abs(xy - center[:, :2]) <= self.platform.size[:2], axis=1)
            stopping &= pose[:, 2] > center[:, 2] + self.platform.size[2] + 0.12
            if stopping.any():
                contacts = self.model.get_contact_query(data[stopping]).is_colliding(self.foot_pairs)
                stopping[stopping] = contacts.any(axis=1)
                cost = self.platform_stop_cost(gyro[stopping], self.cfg.ctrl_dt)
                state.reward[stopping] -= cost
                self.platform_stop_samples += int(cost.size)
                self.platform_stop_cost_sum += float(cost.sum())
        state.terminated = failed | success
        # Preserve the last transition for evaluation before NpEnv resets done rows.
        self.last_step = dict(xyz=pose[:, :3].copy(), ramp=(xy[:, 1] >= 2.0), success=success,
                              fell=fall, outside=outside, wall=wall, stable_steps=state.info["stable_steps"].copy(),
                              base_collision=collision, tilted=tilted)
        if self.record_replays:
            self.last_step["dof_pos"] = data.dof_pos.copy()
        if self.record_fall_details:
            self.last_step["body_ground"] = ground
            self.last_step["lateral_tilt_fall"] = tilted & (np.abs(gravity[:, 1]) > np.abs(gravity[:, 0]))
        return state
