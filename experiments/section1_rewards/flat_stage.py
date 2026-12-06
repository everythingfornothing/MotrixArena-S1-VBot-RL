"""Flat approach to the Section 1 ramp and the eight-second walking check."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
import torch

from motrix_envs.navigation.vbot.cfg import VBotSection011EnvCfg


@contextmanager
def flat_approach_scene(height_fraction=0.0):
    """Expose the flat slab at zero, or scale the collision heightfield above it."""
    if not 0.0 <= height_fraction <= 1.0:
        raise ValueError("Expected a terrain height fraction between zero and one")
    original = Path(VBotSection011EnvCfg().model_file).resolve()
    scene = ET.parse(original)
    terrain_file = scene.find("./asset/model[@name='section01C']").attrib["file"]
    terrain = ET.parse(original.parent / terrain_file)
    heightfield = terrain.find(".//geom[@name='V_Adixing_Plane']")
    if height_fraction == 0.0:
        heightfield.set("pos", "0 0 -3")
    else:
        asset = terrain.find(f"./asset/hfield[@name='{heightfield.get('hfield')}']")
        size = asset.get("size").split()
        size[2] = str(float(size[2]) * height_fraction)
        asset.set("size", " ".join(size))
    with TemporaryDirectory(prefix="vbot-flat-approach-") as tmp:
        folder = Path(tmp)
        for entry in original.parent.iterdir():
            if entry.name not in (original.name, terrain_file):
                (folder / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
        scene.write(folder / original.name, encoding="utf-8")
        terrain.write(folder / terrain_file, encoding="utf-8")
        yield folder / original.name


@torch.inference_mode()
def walking_check(env, wrapped, agent, *, poses=None):
    """Count uninterrupted progress during seconds 3–8, using first episodes only."""
    env.record_replays = poses is not None
    obs, _ = wrapped.reset()
    if poses is not None:
        poses.append(env.state.data.dof_pos.copy())
    start = env._body.get_pose(env.state.data)[:, :3].copy()
    alive = np.ones(env.num_envs, dtype=bool)
    every_second = round(1 / env.cfg.ctrl_dt)
    distances = []
    for step in range(1, 8 * every_second + 1):
        _, _, outputs = agent.act(obs, timestep=step - 1, timesteps=env.cfg.max_episode_steps)
        obs, _, terminated, truncated, _ = wrapped.step(outputs["mean_actions"])
        if poses is not None:
            poses.append(env.last_step["dof_pos"])
        alive &= ~(terminated | truncated).flatten().cpu().numpy()
        if step >= 3 * every_second and step % every_second == 0:
            delta = env.last_step["xyz"][:, :2] - env.cfg.finish_xy
            distances.append(np.where(alive, np.linalg.norm(delta, axis=1), np.nan))
    progress = -np.diff(distances, axis=0).T
    passed = alive & (progress >= 0.10).all(axis=1)
    return dict(survived_8s=int(alive.sum()), passed=int(passed.sum()), count=env.num_envs,
                episodes=[dict(start=i, start_xyz=start[i].tolist(), survived_8s=bool(alive[i]),
                               progress_m=[float(v) if np.isfinite(v) else None for v in row],
                               passed=bool(passed[i])) for i, row in enumerate(progress)])
