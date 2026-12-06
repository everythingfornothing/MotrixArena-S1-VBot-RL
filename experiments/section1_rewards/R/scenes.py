"""Scene builders combining terrain height scaling with 3D foot contact-force sensors."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from motrix_envs.navigation.vbot.cfg import VBotSection011EnvCfg
from R.observations import FORCE_NAMES, FORCE_SAMPLES, SENSORS
from K_foot_contacts.environment import FOOT_NAMES


@contextmanager
def stage_scene(height_fraction=0.0):
    """Build a Section 1 scene with scaled/flat rough terrain and R3 contact-force sensors."""
    if not 0.0 <= height_fraction <= 1.0:
        raise ValueError("Expected a terrain height fraction between 0.0 and 1.0")
    original = Path(VBotSection011EnvCfg().model_file).resolve()
    scene = ET.parse(original)
    terrain_file = scene.find("./asset/model[@name='section01C']").attrib["file"]
    terrain = ET.parse(original.parent / terrain_file)

    heightfield = terrain.find(".//geom[@name='V_Adixing_Plane']")
    if height_fraction == 0.0:
        heightfield.set("pos", "0 0 -3")
    elif height_fraction < 1.0:
        asset = terrain.find(f"./asset/hfield[@name='{heightfield.get('hfield')}']")
        size = asset.get("size").split()
        size[2] = str(float(size[2]) * height_fraction)
        asset.set("size", " ".join(size))

    sensors = scene.find("sensor")
    for name, foot in zip(FORCE_NAMES, FOOT_NAMES, strict=True):
        ET.SubElement(
            sensors,
            "contact",
            name=name,
            subtree1=f"{foot}_foot",
            subtree2="C_ground_root",
            data="force",
            num=str(FORCE_SAMPLES),
        )
    for name, foot, fields in SENSORS:
        ET.SubElement(
            sensors,
            "contact",
            name=name,
            subtree1=f"{foot}_foot",
            subtree2="C_ground_root",
            data=fields,
            num=str(FORCE_SAMPLES),
        )

    with TemporaryDirectory(prefix=f"vbot-r-h{int(round(height_fraction * 100)):03d}-") as tmp:
        folder = Path(tmp)
        for entry in original.parent.iterdir():
            if entry.name not in (original.name, terrain_file):
                (folder / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
        scene.write(folder / original.name, encoding="utf-8")
        terrain.write(folder / terrain_file, encoding="utf-8")
        yield folder / original.name
