"""Render recorded MotrixSim evaluation poses against the Section 1 visual meshes."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

FPS = 25
WIDTH, HEIGHT = 960, 540
OUTCOME_FLAGS = (("success", "success"), ("fell", "fall"), ("outside", "outside"),
                 ("wall_contact", "wall"), ("timed_out", "timeout"))


def _render_model(mj, scene_path, flat_surface=False, terrain_height_fraction=1.0):
    scene_path = Path(scene_path)
    folder = scene_path.parent
    scene = ET.parse(scene_path)
    robot = ET.parse(folder / scene.find("include").get("file")).getroot()
    robot.find("compiler").set("meshdir", str(folder / "meshes"))
    asset, world = robot.find("asset"), robot.find("worldbody")
    # Render only the physical robot. The other moving bodies are navigation arrows.
    for element in list(world):
        if element.get("name") != "base":
            world.remove(element)
    asset.remove(asset.find("mesh[@name='arrow_cone']"))
    for tag in ("actuator", "sensor", "keyframe"):
        for element in robot.findall(tag):
            robot.remove(element)

    asset.append(scene.find("asset/texture[@type='skybox']"))
    track_file = scene.find("asset/model[@name='section01V']").get("file")
    track = ET.parse(folder / track_file)
    track_assets = folder / track.find("compiler").get("assetdir")
    if flat_surface:
        collision = ET.parse(folder / scene.find("asset/model[@name='section01C']").get("file"))
        slab = collision.find(".//default[@class='C_Adiban_005']/geom")
        visible = track.find(".//worldbody//geom[@mesh='V_Section_1_terrain_BK']")
        visible.attrib.clear()
        visible.attrib.update(type="box", size=slab.get("size"), pos=slab.get("pos"),
                              rgba="0.35 0.39 0.42 1", contype="0", conaffinity="0")
    # Map the course's Motrix PBR materials to their baked RGB textures.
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
        if mesh.get("name") == "V_Section_1_terrain_BK" and terrain_height_fraction != 1.0:
            entry.set("scale", f"1 1 {terrain_height_fraction}")
    world.extend(track.findall("worldbody/body"))
    ET.SubElement(world, "light", pos="0 -2 5", dir="0.3 0.3 -1", directional="true",
                  diffuse=".55 .55 .55", specular="0 0 0")
    visual = ET.SubElement(robot, "visual")
    ET.SubElement(visual, "global", offwidth=str(WIDTH), offheight=str(HEIGHT))
    ET.SubElement(visual, "quality", offsamples="2", shadowsize="2048")
    ET.SubElement(visual, "headlight", ambient=".48 .48 .48", diffuse=".40 .40 .40", specular="0 0 0")
    return mj.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))


def _outcome(row):
    return "-".join(name for flag, name in OUTCOME_FLAGS if row[flag]) or "terminated"


def select_replays(episodes):
    """Keep a paired start and, when available, one contrasting outcome."""
    ordered = sorted(episodes, key=lambda row: row["start"])
    if len(ordered) < 2:
        return ordered
    paired = next((row for row in ordered if row["start"] == 1), ordered[0])
    outcome = _outcome(paired)
    others = [row for row in ordered if _outcome(row) != outcome]
    if not others:
        return [paired]
    extra = next((row for row in others if row["success"]), others[0])
    return [paired, extra]


def save_replays(results, variant, episodes, poses, dt, scene_path, *, flat_surface=False,
                 terrain_height_fraction=1.0, width=WIDTH, height=HEIGHT, fps=FPS):
    import imageio_ffmpeg

    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco as mj

    model = _render_model(mj, scene_path, flat_surface, terrain_height_fraction)
    data = mj.MjData(model)
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 148, -20, 1.95
    options = mj.MjvOption()
    options.sitegroup[:] = 0
    replay_dir = results / "replays"
    replay_dir.mkdir(exist_ok=True)
    # The renderer contains the base free joint followed by the twelve leg hinges.
    # Motrix stores xyzw quaternions, MuJoCo stores wxyz. No physics is re-simulated here.
    if model.nq != 19 or poses.shape[-1] != 36:
        raise ValueError("Unexpected Section 1 robot joint layout")
    saved = set()
    with mj.Renderer(model, height=height, width=width) as renderer:
        for row in select_replays(episodes):
            start = row["start"]
            outcome = "flat_8s" if flat_surface and "success" not in row else _outcome(row)
            path = replay_dir / f"start_{start:02d}_{outcome}.mp4"
            last = round(row["elapsed_s"] / dt)
            trajectory = poses[:last + 1, start]
            np.testing.assert_allclose(trajectory[[0, -1], 3:6], [row["start_xyz"], row["final_xyz"]], atol=1e-5)
            # Each CFR frame represents its time bin. Include the actual terminal pose
            # in the last bin and keep duration within one frame of simulation time.
            count = max(2, int(np.ceil(last * dt * fps - 1e-9)))
            steps = np.rint(np.arange(count) / (fps * dt)).astype(int)
            steps[-1] = last
            with tempfile.TemporaryDirectory(dir=replay_dir) as temp:
                output = Path(temp) / path.name
                command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                           "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast",
                           "-crf", "20", "-pix_fmt", "yuv420p", "-threads", "3", "-movflags", "+faststart",
                           "-metadata", f"title={variant} | start {start:02d} | {outcome}", str(output)]
                with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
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
            saved.add(path)
            print(f"{variant} {path.name} ({row['elapsed_s']:.2f} s)", flush=True)
    # Re-evaluating an existing result may select different videos. Prune only
    # previously generated names, after all new videos have been encoded.
    labels = {name for _, name in OUTCOME_FLAGS} | {"terminated"}
    for old in replay_dir.glob("start_[0-9][0-9]_*.mp4"):
        suffix = old.stem.split("_", 2)[2]
        if old not in saved and set(suffix.split("-")) <= labels:
            old.unlink()
