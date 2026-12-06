"""Experiment R Stage 4: Bonus-02 + Bonus-05 waypoint scoring + clean 1.00s platform stable-stop."""
import os
import sys

# Use all 10 physical CPU cores (benchmarked 23% faster than 20 HT threads on i9-10900X).
_LOGICAL_CPUS = os.cpu_count() or 1
_PHYSICAL_CORES = max(1, _LOGICAL_CPUS // 2) if _LOGICAL_CPUS >= 16 else _LOGICAL_CPUS
_CPU_COUNT = str(_PHYSICAL_CORES)
for _var in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, _CPU_COUNT)

import argparse
import hashlib
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from xml.etree import ElementTree as ET
from zoneinfo import ZoneInfo

import numpy as np
import torch
from skrl.utils import set_seed

_EXP_ROOT = Path(__file__).resolve().parents[1]
if str(_EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXP_ROOT))

torch.set_num_threads(int(_CPU_COUNT))

from H_terrain_curriculum.curriculum import VARIANT, evaluation_rng, train_checkpoints
from K_foot_contacts.curriculum import read
from P_bumper_clearance.reward_audit import RewardAudit, TERMS
from P_bumper_clearance.segmented_environment import BANK_SIZE, TOP_OFFSETS, SegmentedBumperEnv, SpawnTerrain
from R.environment import (
    ACTION_FILTER_ALPHA,
    HIP_ACTION_CLIP,
    LEG_ACTION_CLIP,
    REnv,
    STAGE2_BANK_SEED,
    STAGE2_Y_BOUNDS,
    validate_regional_batch,
)
from R.evaluation import summarize_gait_traces
from R.observations import (
    EVAL_SEEDS,
    FORCE_DIM,
    FRESH_MODEL,
    FRESH_START_X_OFFSETS_M,
    FRESH_START_Y_OFFSETS_M,
    OLD_DIM,
    Q_CLEARANCE_THRESHOLD_M,
    ROUGH_SEED,
    FootForceWrapper,
    load_eval_banks,
    state_matches,
)
from R.reward import (
    FOOT_CLEARANCE_CAP_M,
    POSTURE_FULL_DEG,
    POSTURE_ZERO_DEG,
    R_WEIGHTS,
    WAYPOINT_ADDITIONAL_TERMS,
    WAYPOINT_STOP_WEIGHTS,
    gait_patterns,
    r_reward_components,
    swing_clearance_score,
    waypoint_and_clean_stop_terms,
)
from R.scenes import stage_scene
from environment import ExperimentEnv
from motrix_envs.navigation.vbot.cfg import Section011BonusZone
from replays import FPS, HEIGHT, WIDTH, _render_model
from run import HERE, ROLLOUT, build_agent, make_environment, write_json

import motrixsim as mtx


DEFAULT_PARENT = HERE / "R/results/stage3_20261205-225123"
STAGE4_NUM_ENVS = 1024
STAGE4_UPDATES = 50
CHECK_INTERVAL = 25
TOP_SEED = 90715
STAGE4_SPAWN_COUNTS = dict(start=512, rough_front=192, rough_bottleneck=128, top=192)
BONUS_ZONES = (
    Section011BonusZone("Bonus-02", (0.0, 0.0), 4),
    Section011BonusZone("Bonus-05", (0.0, 4.399157524108887), 2),
)
R_WAYPOINT_REWARD_NAMES = (*TERMS, *WAYPOINT_ADDITIONAL_TERMS)


class RWaypointEnv(REnv):
    """REnv with Bonus-02 + Bonus-05 waypoint switching, final-leg 1.00s stop rule, and anti-farming braking."""

    def __init__(self, *args, bonus_zones=BONUS_ZONES, **kwargs):
        super().__init__(*args, **kwargs)
        self._cfg.stop_at_goal = True
        self._cfg.bonus_zones = tuple(bonus_zones)
        self._route_xy = np.asarray([z.xy for z in self._cfg.bonus_zones] + [self._cfg.finish_xy], dtype=np.float32)
        self._route_points = np.asarray([z.points for z in self._cfg.bonus_zones] + [0], dtype=np.int32)

    def reset(self, data, done=None):
        obs, info = super().reset(data, done)
        info["prev_bonus_score"] = info["bonus_score"].copy()
        return obs, info

    def update_state(self, state):
        self._bonus_before_step = state.info["bonus_score"].copy()
        self._waypoint_before_step = state.info["waypoint_index"].copy()
        state = super().update_state(state)
        self.last_step["waypoint_index"] = state.info["waypoint_index"].copy()
        self.last_step["bonus_score"] = state.info["bonus_score"].copy()
        self.last_step["bonus_gained"] = (state.info["bonus_score"] - self._bonus_before_step).copy()
        return state

    def _platform_result(self, state, pose, center, linear, gyro, gravity, failed):
        on_final_leg = state.info["waypoint_index"] == len(self._cfg.bonus_zones)
        stable, success = ExperimentEnv._platform_result(self, state, pose, center, linear, gyro, gravity, failed)
        # Formal requirement: must visit all configured bonus waypoints BEFORE platform stable-stop counts.
        if not np.all(on_final_leg):
            stable = stable & on_final_leg
            state.info["stable_steps"] = np.where(on_final_leg, state.info["stable_steps"], 0)
            success = state.info["stable_steps"] >= round(1.0 / self.cfg.ctrl_dt)
        xy = pose[:, :2]
        on_platform = (
            np.all(np.abs(xy - center[:, :2]) <= self.platform.size[:2], axis=1)
            & (pose[:, 2] > center[:, 2] + self.platform.size[2] + 0.12)
            & ~failed
        )
        foot_count = np.zeros(pose.shape[0], dtype=np.int32)
        if np.any(on_platform):
            contacts = self.model.get_contact_query(state.data[on_platform]).is_colliding(self.foot_pairs)
            foot_count[on_platform] = contacts.sum(axis=1)
        self._stop_ctx = dict(
            on_platform=on_platform,
            on_final_leg=on_final_leg,
            linear_3d=linear,
            gyro_3d=gyro,
            platform_foot_count=foot_count,
            success=success,
            bonus_gained=np.maximum(state.info["bonus_score"] - self._bonus_before_step, 0),
        )
        return stable, success

    def _step_reward(self, state, progress, stable, failed, command, velocity, reward_inputs):
        base = super()._step_reward(state, progress, stable, failed, command, velocity, reward_inputs)
        ctx = self._stop_ctx
        extra = waypoint_and_clean_stop_terms(
            self.cfg.ctrl_dt,
            command,
            failed,
            ctx["on_platform"],
            ctx["on_final_leg"],
            ctx["linear_3d"],
            ctx["gyro_3d"],
            self.get_dof_vel(state.data),
            state.info["current_actions"],
            ctx["platform_foot_count"],
            stable,
            ctx["success"],
            ctx["bonus_gained"],
        )
        if self._bad_state.any():
            for values in extra.values():
                values[self._bad_state] = 0.0
        self.reward_terms.update(extra)
        return base + np.sum(list(extra.values()), axis=0)


class RWaypointRegionalEnv(RWaypointEnv):
    """Stage 4 training env: 100% 1.0x terrain with region-aligned initial waypoint indices."""

    def __init__(self, *args, spawn_counts=None, bank_seed=STAGE2_BANK_SEED, **kwargs):
        super().__init__(*args, **kwargs)
        counts = dict(STAGE4_SPAWN_COUNTS if spawn_counts is None else spawn_counts)
        expected = ("start", "rough_front", "rough_bottleneck", "top")
        if (tuple(counts.keys()) != expected
                or any(type(v) is not int or v < 0 for v in counts.values())
                or sum(counts.values()) != self.num_envs):
            raise ValueError(f"Expected Stage 4 spawn_counts keys {expected} summing to {self.num_envs}")
        self.spawn_counts = counts
        self.regions = np.repeat(tuple(counts), tuple(counts.values()))
        self._reset_regions = None
        self.spawn_validation = {}
        rng = np.random.default_rng(bank_seed)
        data = mtx.SceneData(self.model, batch=[BANK_SIZE])
        self._place(data, np.tile(self._init_dof_pos, (BANK_SIZE, 1)))
        self.spawn_surface = SpawnTerrain(self, data)
        platform_edge = float(self.platform.get_pose(data)[0, 1] - self.platform.size[1])
        self.y_bounds = {
            **STAGE2_Y_BOUNDS,
            "top": (platform_edge - TOP_OFFSETS[1], platform_edge - TOP_OFFSETS[0]),
        }
        self.spawn_poses = {
            region: self._validated_bank(data, rng, region, limits, min_support=2, validation_steps=22)
            for region, limits in self.y_bounds.items()
            if counts[region] > 0
        }

    _place = SegmentedBumperEnv._place
    _validated_bank = SegmentedBumperEnv._validated_bank
    foot_clearance = SegmentedBumperEnv.foot_clearance

    def reset(self, data, done=None):
        rows = self.regions if data.shape[0] == self.num_envs else self.regions[self.state.done]
        self._reset_regions = rows
        try:
            obs, info = super().reset(data, done)
        finally:
            self._reset_regions = None

        # Align initial waypoint_index and initial frame obs with each spawn region so rough_bottleneck/top head forward.
        n_zones = len(self._cfg.bonus_zones)
        if n_zones >= 2:
            target_idx = np.zeros(len(rows), dtype=np.int32)
            target_idx[rows == "rough_bottleneck"] = 1
            target_idx[rows == "top"] = n_zones
            changed = target_idx > 0
            if np.any(changed):
                info["waypoint_index"][changed] = target_idx[changed]
                info["pose_commands"][changed, :2] = self._route_xy[target_idx[changed]]
                pose = self._body.get_pose(data)
                pos_err = info["pose_commands"][:, :2] - pose[:, :2]
                dist = np.linalg.norm(pos_err, axis=1)
                info["previous_distance"][changed] = dist[changed]
                info["bonus_score"][rows == "rough_bottleneck"] = int(self._route_points[0])
                info["bonus_score"][rows == "top"] = int(self._route_points[:n_zones].sum())
                info["prev_bonus_score"] = info["bonus_score"].copy()

                # Refresh navigation channels in frame 0 and re-tile across all 4 history frames.
                width = self._frames.shape[-1]
                frame = obs[:, :width].copy()
                heading = self._get_heading_from_quat(pose[:, 3:7])
                reached = self._cfg.stop_at_goal & (dist < 0.3)
                desired_vel_xy, _ = self._planar_command(pos_err, heading, reached)
                desired_heading = np.arctan2(pos_err[:, 1], pos_err[:, 0])
                h_err = desired_heading - heading
                h_err = np.where(h_err > np.pi, h_err - 2 * np.pi, h_err)
                h_err = np.where(h_err < -np.pi, h_err + 2 * np.pi, h_err)
                yaw_cmd = np.clip(h_err, -self._cfg.max_command_yaw_rate, self._cfg.max_command_yaw_rate)
                yaw_cmd = np.where(np.abs(h_err) < np.deg2rad(8), 0.0, yaw_cmd)
                yaw_cmd = np.where(reached, 0.0, yaw_cmd)
                vel_cmd = np.concatenate([desired_vel_xy, yaw_cmd[:, None]], axis=-1)
                lookahead = np.minimum(1.0, self._cfg.lookahead_m / (dist + 1e-6))
                pos_err_norm = (pos_err / 5.0) * lookahead[:, None]
                dist_norm = np.linalg.norm(pos_err_norm, axis=1)
                frame[changed, 45:48] = (vel_cmd * self.commands_scale)[changed]
                frame[changed, 60:62] = pos_err_norm[changed]
                frame[changed, 63] = dist_norm[changed]
                frame[changed, 64] = (h_err / np.pi)[changed]
                frame[changed, 65] = reached[changed].astype(np.float32)
                obs = np.tile(frame, (1, obs.shape[1] // width))
        return obs, info

    def _reset_physics(self, data):
        super()._reset_physics(data)
        if self._reset_regions is None:
            return
        for region, poses in self.spawn_poses.items():
            selected = self._reset_regions == region
            if selected.any():
                sample = np.random.randint(len(poses), size=selected.sum())
                self._place(data[selected], poses[sample])


class RWaypointDiagnosticEnv(RWaypointEnv):
    """Lightweight diagnostic telemetry for waypoint scoring + 1.00s platform stop."""

    reward_names = R_WAYPOINT_REWARD_NAMES

    def update_state(self, state):
        state = super().update_state(state)
        data = state.data
        pose = self._body.get_pose(data)
        quat = pose[:, 3:7]
        v = self.model.get_sensor_value(self.cfg.sensor.base_linvel, data)
        gyro = self.model.get_sensor_value(self.cfg.sensor.base_gyro, data)
        yaw = self._get_heading_from_quat(quat)
        heading = np.column_stack((np.cos(yaw), np.sin(yaw)))
        feet = np.stack([foot.get_pose(data)[:, :3] for foot in self.feet], axis=1)
        bottom = feet[..., 2] - self.foot_radii[None, :]
        contacts = state.obs[:, 67:71].astype(bool)
        lift_m, _ = swing_clearance_score(bottom, contacts, pose[:, 2])
        patterns = gait_patterns(contacts)
        torque = data.actuator_ctrls
        self.sample = dict(
            xyz=self.last_step["xyz"],
            speed_forward_mps=(v[:, :2] * heading).sum(axis=1),
            lin_speed_3d_mps=np.linalg.norm(v, axis=1),
            gyro_norm_rad_s=np.linalg.norm(gyro, axis=1),
            goal_dist_m=state.info["previous_distance"].copy(),
            stable_steps=self.last_step["stable_steps"],
            waypoint_index=self.last_step["waypoint_index"],
            bonus_score=self.last_step["bonus_score"],
            actual_foot_contacts=contacts,
            foot_bottom_world_z_m=bottom,
            foot_swing_lift_m=lift_m,
            gait_diag_2=patterns["diag_2"],
            gait_ipsi_pace=patterns["ipsi_pace"],
            gait_pair_bound=patterns["pair_bound"],
            gait_bad_support=patterns["bad_support"],
            torque_saturated=np.abs(torque) >= self.PD_TORQUE_LIMITS_NM - 1e-5,
            action_clipped=np.abs(self.raw_actions) > self.action_clip[None, :],
        )
        return state


def save_waypoint_replays(results_dir, label, episodes, poses, dt, scene_path, *,
                          bonus_zones=BONUS_ZONES, width=WIDTH, height=HEIGHT, fps=FPS):
    """Render MP4 replays with translucent green Bonus-02 / Bonus-05 scoring zone cylinders."""
    import imageio_ffmpeg

    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco as mj

    # Build base render XML and inject visual translucent green cylinders for Bonus-02, Bonus-05, and finish target.
    scene_path = Path(scene_path)
    folder = scene_path.parent
    scene_xml = ET.parse(scene_path)
    robot = ET.parse(folder / scene_xml.find("include").get("file")).getroot()
    robot.find("compiler").set("meshdir", str(folder / "meshes"))
    asset, world = robot.find("asset"), robot.find("worldbody")
    for element in list(world):
        if element.get("name") != "base":
            world.remove(element)
    asset.remove(asset.find("mesh[@name='arrow_cone']"))
    for tag in ("actuator", "sensor", "keyframe"):
        for element in robot.findall(tag):
            robot.remove(element)
    asset.append(scene_xml.find("asset/texture[@type='skybox']"))
    track_file = scene_xml.find("asset/model[@name='section01V']").get("file")
    track = ET.parse(folder / track_file)
    track_assets = folder / track.find("compiler").get("assetdir")
    textures = {t.get("name"): t for t in track.findall("asset/texture")}
    for material in track.findall("asset/material"):
        attrs = {k: material.get(k) for k in ("name", "rgba")}
        layer = material.find("layer[@role='rgb']")
        if layer is not None:
            name = layer.get("texture")
            attrs["texture"] = name
            if asset.find(f"texture[@name='{name}']") is None:
                ET.SubElement(asset, "texture", dict(type="2d", name=name,
                              file=str(track_assets / textures[name].get("file"))))
        elif material.get("emissionintensity"):
            attrs["emission"] = "0.4"
        ET.SubElement(asset, "material", attrs)
    for mesh in track.findall("asset/mesh"):
        entry = ET.SubElement(asset, "mesh", dict(name=mesh.get("name"), file=str(track_assets / mesh.get("file"))))
        if mesh.get("scale") is not None:
            entry.set("scale", mesh.get("scale"))
    world.extend(track.findall("worldbody/body"))

    # Add translucent green scoring cylinders matching 0201_CP_section01.xml (radius 1.0 m).
    cp_body = ET.SubElement(world, "body", name="bonus_zone_markers", pos="0 0 0")
    zone_heights = {"Bonus-02": (0.45, 0.45), "Bonus-05": (1.15, 0.55)}
    for zone in bonus_zones:
        zc, zh = zone_heights.get(zone.name, (0.836, 0.65))
        ET.SubElement(
            cp_body,
            "geom",
            name=f"visual_{zone.name}",
            type="cylinder",
            size=f"1.0 {zh}",
            pos=f"{zone.xy[0]} {zone.xy[1]} {zc}",
            rgba="0.05 0.90 0.25 0.22",
            contype="0",
            conaffinity="0",
        )
    # Subtle golden target ring at 2026 platform center (radius 0.35 m).
    ET.SubElement(
        cp_body,
        "geom",
        name="visual_finish_target",
        type="cylinder",
        size="0.35 0.03",
        pos="0.0 7.8296285 1.32",
        rgba="1.0 0.85 0.1 0.45",
        contype="0",
        conaffinity="0",
    )

    ET.SubElement(world, "light", pos="0 -2 5", dir="0.3 0.3 -1", directional="true",
                  diffuse=".55 .55 .55", specular="0 0 0")
    visual = ET.SubElement(robot, "visual")
    ET.SubElement(visual, "global", offwidth=str(WIDTH), offheight=str(HEIGHT))
    ET.SubElement(visual, "quality", offsamples="2", shadowsize="2048")
    ET.SubElement(visual, "headlight", ambient=".48 .48 .48", diffuse=".40 .40 .40", specular="0 0 0")
    model = mj.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))

    data = mj.MjData(model)
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 148, -22, 2.20
    options = mj.MjvOption()
    options.sitegroup[:] = 0
    replay_dir = results_dir / "replays"
    replay_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    with mj.Renderer(model, height=height, width=width) as renderer:
        for row in episodes:
            start = row["start"]
            outcome = "success" if row["success"] else ("fall" if row["fell"] else "timeout")
            path = replay_dir / f"start_{start:02d}_score{row['bonus_score']}_{outcome}.mp4"
            last = round(row["elapsed_s"] / dt)
            trajectory = poses[:last + 1, start]
            count = max(2, int(np.ceil(last * dt * fps - 1e-9)))
            steps = np.rint(np.arange(count) / (fps * dt)).astype(int)
            steps[-1] = last
            with tempfile.TemporaryDirectory(dir=replay_dir) as temp:
                output = Path(temp) / path.name
                cmd = [
                    imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                    "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "20", "-pix_fmt", "yuv420p", "-threads", "3", "-movflags", "+faststart",
                    "-metadata", f"title={label} | start {start:02d} | score={row['bonus_score']}", str(output),
                ]
                with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
                    for step in steps:
                        pose = trajectory[step]
                        data.qpos[:3] = pose[3:6]
                        data.qpos[3:7] = pose[[9, 6, 7, 8]]
                        data.qpos[7:] = pose[10:22]
                        mj.mj_kinematics(model, data)
                        mj.mj_camlight(model, data)
                        cam.lookat[:] = (pose[3], pose[4] + 0.18, max(0.28, pose[5] - 0.10))
                        renderer.update_scene(data, camera=cam, scene_option=options)
                        encoder.stdin.write(renderer.render().tobytes())
                    encoder.stdin.close()
                    if encoder.wait() != 0:
                        raise RuntimeError(f"Could not encode {path}")
                output.replace(path)
            saved.append(path)
            print(f"{label} {path.name} ({row['elapsed_s']:.2f} s, score={row['bonus_score']})", flush=True)
    return saved


@torch.inference_mode()
def evaluate_waypoint_batch(checkpoint, target, *, seed=2026, num_envs=16, fixed_starts=None,
                            initial_waypoint_idx=0, rayon_threads=None, save_video=False,
                            video_label="R Waypoints"):
    """Evaluate Bonus-02 + Bonus-05 waypoint scoring + formal 1.00s platform stable-stop."""
    if rayon_threads is not None:
        os.environ["RAYON_NUM_THREADS"] = str(rayon_threads)
    target.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    with stage_scene(1.0) as scene:
        cls = partial(RWaypointDiagnosticEnv, threshold=Q_CLEARANCE_THRESHOLD_M, fixed_starts=fixed_starts)
        env = make_environment(VARIANT, num_envs, model_file=str(scene), reward_fn=r_reward_components, env_cls=cls)
        wrapped = FootForceWrapper(env)
        agent, _ = build_agent(VARIANT, wrapped, model_overrides=FRESH_MODEL)
        agent.checkpoint_modules["scheduler"] = agent.scheduler
        agent.load(str(checkpoint))
        agent.set_running_mode("eval")
        agent.set_mode("eval")

        env.record_replays = save_video
        obs, _ = wrapped.reset()
        if initial_waypoint_idx > 0:
            env.state.info["waypoint_index"][:] = initial_waypoint_idx
            env.state.info["pose_commands"][:, :2] = env._route_xy[initial_waypoint_idx]
            root_pos = env._body.get_pose(env.state.data)[:, :3]
            env.state.info["previous_distance"][:] = np.linalg.norm(
                env.state.info["pose_commands"][:, :2] - root_pos[:, :2], axis=1
            )
            env.state.info["bonus_score"][:] = int(env._route_points[:initial_waypoint_idx].sum())
            env.state.info["prev_bonus_score"][:] = env.state.info["bonus_score"].copy()

        dt = env.cfg.ctrl_dt
        starts = env._body.get_pose(env.state.data)[:, :3].copy()
        poses = [env.state.data.dof_pos.copy()] if save_video else None
        alive = np.ones(num_envs, dtype=bool)
        samples = [[] for _ in range(num_envs)]
        bonus_events = [[] for _ in range(num_envs)]
        outcomes = [None] * num_envs
        max_y = starts[:, 1].copy()
        min_goal = np.full(num_envs, np.inf, dtype=np.float64)
        max_stable_steps = np.zeros(num_envs, dtype=int)

        for step in range(1, env.cfg.max_episode_steps + 1):
            _, _, outputs = agent.act(obs, timestep=step - 1, timesteps=env.cfg.max_episode_steps)
            obs, _, terminated, truncated, _ = wrapped.step(outputs["mean_actions"])
            term = terminated.flatten().cpu().numpy()
            trunc = truncated.flatten().cpu().numpy()
            if poses is not None:
                poses.append(env.last_step["dof_pos"])
            for i in np.flatnonzero(alive):
                samples[i].append({k: v[i].copy() for k, v in env.sample.items()})
                max_y[i] = max(max_y[i], float(env.last_step["xyz"][i, 1]))
                wi = int(env.sample["waypoint_index"][i])
                if wi == len(BONUS_ZONES):
                    min_goal[i] = min(min_goal[i], float(env.sample["goal_dist_m"][i]))
                max_stable_steps[i] = max(max_stable_steps[i], int(env.sample["stable_steps"][i]))
                while len(bonus_events[i]) < wi and len(bonus_events[i]) < len(BONUS_ZONES):
                    z_idx = len(bonus_events[i])
                    if z_idx >= initial_waypoint_idx:
                        zone = BONUS_ZONES[z_idx]
                        bonus_events[i].append(dict(
                            zone=zone.name,
                            time_s=round(step * dt, 2),
                            base_xyz_m=env.last_step["xyz"][i].tolist(),
                            points=zone.points,
                        ))
                    else:
                        bonus_events[i].append(None)
                if term[i] or trunc[i]:
                    entries = [e for e in bonus_events[i] if e is not None]
                    ep_tr = samples[i]
                    in_zone = [
                        f for f in ep_tr
                        if int(f["waypoint_index"]) == len(BONUS_ZONES) and float(f["goal_dist_m"]) <= 0.35
                    ]
                    outcomes[i] = dict(
                        start=int(i),
                        start_xyz=starts[i].tolist(),
                        final_xyz=env.last_step["xyz"][i].tolist(),
                        max_y_m=float(max_y[i]),
                        forward_gain_m=float(max_y[i] - starts[i, 1]),
                        bonus_entries=entries,
                        bonus_count=len(entries),
                        bonus_score=int(sum(e["points"] for e in entries)),
                        visited_bonus_02=any(e["zone"] == "Bonus-02" for e in entries),
                        visited_bonus_05=any(e["zone"] == "Bonus-05" for e in entries),
                        entered_stop_zone=bool(min_goal[i] < 0.30),
                        longest_stable_s=float(max_stable_steps[i] * dt),
                        stop_zone_median_gyro_rad_s=(
                            float(np.median([float(f["gyro_norm_rad_s"]) for f in in_zone])) if in_zone else None
                        ),
                        stop_zone_median_linvel_mps=(
                            float(np.median([float(f["lin_speed_3d_mps"]) for f in in_zone])) if in_zone else None
                        ),
                        elapsed_s=float(step * dt),
                        fell=bool(env.last_step["fell"][i]),
                        outside=bool(env.last_step["outside"][i]),
                        wall_contact=bool(env.last_step["wall"][i]),
                        timed_out=bool(trunc[i] and not term[i]),
                        success=bool(env.last_step["success"][i]),
                    )
                    alive[i] = False
            if not alive.any():
                break

        traces = [{k: np.asarray([frame[k] for frame in ep]) for k in ep[0]} for ep in samples if ep]
        gait = summarize_gait_traces(traces, dt)
        rows = [o for o in outcomes if o is not None]
        holds = np.array([r["longest_stable_s"] for r in rows], dtype=float)
        zone_gyros = [r["stop_zone_median_gyro_rad_s"] for r in rows if r["stop_zone_median_gyro_rad_s"] is not None]
        summary = dict(
            seed=seed,
            count=len(rows),
            entered_rough=sum(r["max_y_m"] >= -1.5 for r in rows),
            to_2m=sum(r["max_y_m"] >= 0.5 for r in rows),
            to_3m=sum(r["max_y_m"] >= 1.5 for r in rows),
            reached_ramp=sum(r["max_y_m"] >= 2.0 for r in rows),
            visited_bonus_02=sum(r["visited_bonus_02"] for r in rows),
            visited_bonus_05=sum(r["visited_bonus_05"] for r in rows),
            visited_both_bonuses=sum(r["visited_bonus_02"] and r["visited_bonus_05"] for r in rows),
            entered_stop_zone=sum(r["entered_stop_zone"] for r in rows),
            hold_05s=int((holds >= 0.5).sum()),
            success_both_bonuses_and_1s_stop=sum(
                r["success"] and r["visited_bonus_02"] and r["visited_bonus_05"] for r in rows
            ),
            success_stable_1s=sum(r["success"] for r in rows),
            max_hold_s=float(holds.max()) if len(holds) else 0.0,
            median_hold_s=float(np.median(holds)) if len(holds) else 0.0,
            stop_zone_median_gyro_rad_s=float(np.median(zone_gyros)) if zone_gyros else None,
            falls=sum(r["fell"] for r in rows),
            timeouts=sum(r["timed_out"] for r in rows),
            gait=gait,
            episodes=rows,
        )
        write_json(target / "evaluation.json", summary)

        if save_video and poses is not None and rows:
            pose_arr = np.asarray(poses)
            # Pick best full-task success (prefer start 01, then fastest full success)
            successes = [r for r in rows if r["success"]]
            selected = []
            s01 = next((r for r in successes if r["start"] == 1), None)
            if s01 is not None:
                selected.append(s01)
            other = [r for r in successes if r not in selected]
            if other:
                selected.append(min(other, key=lambda r: r["elapsed_s"]))
            if not selected:
                selected.append(max(rows, key=lambda r: (r["bonus_score"], r["longest_stable_s"], r["max_y_m"])))
            save_waypoint_replays(target, video_label, selected, pose_arr, dt, scene)
    return summary


def build_stage4_training(variant, num_envs, results, *, model_file, parent_run, updates, spawn_counts):
    env_cls = partial(
        RWaypointRegionalEnv,
        threshold=Q_CLEARANCE_THRESHOLD_M,
        spawn_counts=spawn_counts,
        spawn_x_offsets_m=FRESH_START_X_OFFSETS_M,
        spawn_y_offsets_m=FRESH_START_Y_OFFSETS_M,
    )
    env = make_environment(
        variant, num_envs, model_file=str(model_file), reward_fn=r_reward_components, env_cls=env_cls
    )
    wrapped = FootForceWrapper(env)
    settings = read(parent_run / "training/config.json")["training"]
    settings["max_env_steps"] = num_envs * ROLLOUT * updates
    settings["check_point_interval"] = 0
    with evaluation_rng():
        validation = validate_regional_batch(env)
        agent, cfg = build_agent(variant, wrapped, results, model_overrides=settings)
    if wrapped.device.type != "cuda":
        raise RuntimeError(f"Expected CUDA training, found {wrapped.device}")
    agent.checkpoint_modules["scheduler"] = agent.scheduler
    env.reward_audit = RewardAudit(
        results, num_envs, cfg.rollouts, cfg.discount_factor, env.cfg.ctrl_dt,
        additional_terms=WAYPOINT_ADDITIONAL_TERMS,
    )
    write_json(results / "spawn_validation.json", validation)
    print(
        f"[R Stage4 Waypoints] CPU threads={_CPU_COUNT}, device={wrapped.device}, obs={wrapped.observation_space.shape}, "
        f"zones={[z.name for z in BONUS_ZONES]}, spawns={spawn_counts}",
        flush=True,
    )
    return (env,), wrapped, agent, cfg


def verify_stage4_restore(agent, root, checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.keys() != agent.checkpoint_modules.keys() or saved["state_preprocessor"]["running_mean"].shape != (332,):
        raise RuntimeError("Expected a complete 332-dim Stage 3 checkpoint with scheduler")
    for name, module in agent.checkpoint_modules.items():
        if not state_matches(module.state_dict(), saved[name]):
            raise RuntimeError(f"Failed to restore {name} exactly from Stage 3")
    info = dict(
        modules=sorted(saved),
        observation_dim=OLD_DIM + FORCE_DIM,
        initial_learning_rate=agent.optimizer.param_groups[0]["lr"],
        action_std=agent.models["policy"].log_std_parameter.detach().exp().cpu().tolist(),
    )
    write_json(root / "continuation_validation.json", info)
    print(
        f"[R Stage4 Waypoints] Restored Stage 3 checkpoint: lr={info['initial_learning_rate']:.6f}, "
        f"mean_std={float(np.mean(info['action_std'])):.3f}",
        flush=True,
    )


def _waypoint_worker(checkpoint, target, seed, num_envs, fixed_starts, init_wi, rayon_threads, save_video, label):
    return evaluate_waypoint_batch(
        checkpoint,
        target,
        seed=seed,
        num_envs=num_envs,
        fixed_starts=fixed_starts,
        initial_waypoint_idx=init_wi,
        rayon_threads=rayon_threads,
        save_video=save_video,
        video_label=label,
    )


def assess_milestone(checkpoint, update, root):
    target = root / f"milestone_{update:03d}"
    target.mkdir(parents=True, exist_ok=True)
    _, _, fixed_top = load_eval_banks()
    start16 = evaluate_waypoint_batch(checkpoint, target / "start_2026", seed=2026, num_envs=16)
    top16 = evaluate_waypoint_batch(
        checkpoint, target / "top_16", seed=TOP_SEED, num_envs=16, fixed_starts=fixed_top[:16],
        initial_waypoint_idx=len(BONUS_ZONES),
    )
    return dict(
        start16_bonus02=start16["visited_bonus_02"],
        start16_bonus05=start16["visited_bonus_05"],
        start16_both=start16["visited_both_bonuses"],
        start16_zone=start16["entered_stop_zone"],
        start16_full_success=start16["success_both_bonuses_and_1s_stop"],
        start16_timeouts=start16["timeouts"],
        start16_zone_gyro=start16["stop_zone_median_gyro_rad_s"],
        top16_stable_1s=top16["success_stable_1s"],
        top16_timeouts=top16["timeouts"],
        top16_zone_gyro=top16["stop_zone_median_gyro_rad_s"],
    ), False


def final_evaluation(root):
    checks = read(root / "training/checks.json")
    checkpoint = root / "training" / checks[-1]["checkpoint"]
    eval_dir = root / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    start_ref, _, fixed_top = load_eval_banks()
    cpu_total = int(_CPU_COUNT)
    jobs = [
        ("orig_top_64", TOP_SEED, len(fixed_top), fixed_top, len(BONUS_ZONES), False, "R Stage4 top"),
        *[
            (f"orig_start_{seed}", seed, len(start_ref[seed]), None, 0, seed == 2026, f"R Stage4 START {seed}")
            for seed in EVAL_SEEDS
        ],
    ]
    workers = min(len(jobs), max(1, cpu_total // 2))
    threads_per_worker = max(1, cpu_total // workers)
    results_map = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        futures = {
            name: pool.submit(
                _waypoint_worker,
                checkpoint,
                eval_dir / name,
                seed,
                n_envs,
                fixed,
                init_wi,
                threads_per_worker,
                save_vid,
                label,
            )
            for name, seed, n_envs, fixed, init_wi, save_vid, label in jobs
        }
        for name, fut in futures.items():
            results_map[name] = fut.result()

    eps = [ep for seed in EVAL_SEEDS for ep in results_map[f"orig_start_{seed}"]["episodes"]]
    holds = np.array([r["longest_stable_s"] for r in eps], dtype=float)
    gyros = [r["stop_zone_median_gyro_rad_s"] for r in eps if r["stop_zone_median_gyro_rad_s"] is not None]
    start_64 = dict(
        count=len(eps),
        entered_rough=sum(r["max_y_m"] >= -1.5 for r in eps),
        to_2m=sum(r["max_y_m"] >= 0.5 for r in eps),
        to_3m=sum(r["max_y_m"] >= 1.5 for r in eps),
        reached_ramp=sum(r["max_y_m"] >= 2.0 for r in eps),
        visited_bonus_02=sum(r["visited_bonus_02"] for r in eps),
        visited_bonus_05=sum(r["visited_bonus_05"] for r in eps),
        visited_both_bonuses=sum(r["visited_bonus_02"] and r["visited_bonus_05"] for r in eps),
        entered_stop_zone=sum(r["entered_stop_zone"] for r in eps),
        hold_05s=int((holds >= 0.5).sum()),
        success_both_bonuses_and_1s_stop=sum(
            r["success"] and r["visited_bonus_02"] and r["visited_bonus_05"] for r in eps
        ),
        falls=sum(r["fell"] for r in eps),
        timeouts=sum(r["timed_out"] for r in eps),
        median_hold_s=float(np.median(holds)),
        stop_zone_median_gyro_rad_s=float(np.median(gyros)) if gyros else None,
        gait_seed2026=results_map["orig_start_2026"]["gait"],
    )
    top_64 = {k: v for k, v in results_map["orig_top_64"].items() if k != "episodes"}

    summary = dict(
        checkpoint=str(checkpoint.relative_to(root)),
        updates=checks[-1]["update"],
        bonus_zones=[dict(name=z.name, xy=list(z.xy), points=z.points) for z in BONUS_ZONES],
        success_rule="Bonus-02 (+4) + Bonus-05 (+2) + official_platform_stable_1.0s",
        original_1x=dict(start_64=start_64, top_64=top_64),
    )
    write_json(root / "summary.json", summary)
    print(f"[R Stage4 Waypoints] Final evaluation complete: {root / 'summary.json'}", flush=True)
    return summary


def train(root, *, parent=DEFAULT_PARENT, updates=STAGE4_UPDATES, interval=CHECK_INTERVAL, skip_final_eval=False):
    parent = parent.resolve()
    parent_checks = read(parent / "training/checks.json")
    checkpoint = parent / "training" / parent_checks[-1]["checkpoint"]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Stage 3 checkpoint not found: {checkpoint}")

    root.mkdir(parents=True)
    cfg = dict(
        experiment="R_stage4_waypoints",
        parent_run=str(parent.relative_to(HERE)),
        parent_checkpoint=str(checkpoint.relative_to(HERE)),
        parent_checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        updates=updates,
        check_interval=interval,
        cpu_threads=int(_CPU_COUNT),
        num_envs=STAGE4_NUM_ENVS,
        terrain_height_fraction=1.0,
        spawn_counts=STAGE4_SPAWN_COUNTS,
        bonus_zones=[dict(name=z.name, xy=list(z.xy), points=z.points) for z in BONUS_ZONES],
        stop_at_goal=True,
        success_rule="Bonus-02 (+4) + Bonus-05 (+2) + official_platform_stable_1.0s",
        observation_dim=OLD_DIM + FORCE_DIM,
        action_scale=0.25,
        hip_action_clip=HIP_ACTION_CLIP,
        leg_action_clip=LEG_ACTION_CLIP,
        action_filter_alpha=ACTION_FILTER_ALPHA,
        posture_gate_deg=[POSTURE_FULL_DEG, POSTURE_ZERO_DEG],
        foot_clearance_cap_m=FOOT_CLEARANCE_CAP_M,
        reward_weights={**R_WEIGHTS, **WAYPOINT_STOP_WEIGHTS},
        model=FRESH_MODEL,
    )
    write_json(root / "config.json", cfg)
    with stage_scene(1.0) as full_scene:
        train_checkpoints(
            root / "training",
            checkpoint,
            full_scene,
            cfg,
            partial(assess_milestone, root=root),
            build_training=partial(
                build_stage4_training,
                parent_run=parent,
                updates=updates,
                spawn_counts=STAGE4_SPAWN_COUNTS,
            ),
            num_envs=STAGE4_NUM_ENVS,
            stop_after_updates=updates,
            assessment_interval=interval,
            on_resume=partial(verify_stage4_restore, root=root, checkpoint=checkpoint),
        )
    if not skip_final_eval:
        final_evaluation(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--parent", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--updates", type=int, default=STAGE4_UPDATES)
    parser.add_argument("--interval", type=int, default=CHECK_INTERVAL)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--skip-final-eval", action="store_true")
    args = parser.parse_args()
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    root = (args.results or HERE / "R/results" / f"stage4_waypoints_{stamp}").resolve()
    if args.evaluate_only:
        final_evaluation(root)
    else:
        train(root, parent=args.parent, updates=args.updates, interval=args.interval,
              skip_final_eval=args.skip_final_eval)


if __name__ == "__main__":
    main()
