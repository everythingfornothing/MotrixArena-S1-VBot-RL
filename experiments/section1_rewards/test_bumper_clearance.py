"""Check the terrain orientation and metric against the native contact query."""
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

import motrixsim as mtx
import numpy as np

from motrix_envs.navigation.vbot.cfg import VBotSection011EnvCfg
from P_bumper_clearance.environment import RoughClearance, clearance_cost


class BumperClearanceTest(unittest.TestCase):
    def test_cost_bounds(self):
        gaps = np.array([-.01, 0., .0175, .035, .08])
        np.testing.assert_allclose(clearance_cost(gaps, .035, .01), [.005, .005, .0025, 0, 0])

    def test_native_bumper_contacts_across_rough_patch(self):
        directory = Path(VBotSection011EnvCfg().model_file).parent
        terrain = ET.parse(directory / "0126_C_section01.xml")
        hfield = terrain.find("./asset/hfield")
        image = directory / "assets" / hfield.get("file")
        bumper = ET.parse(directory / "vbot.xml").find(".//geom[@name='collision_front_dangban_box']")
        xml = f"""<mujoco><option gravity="0 0 0" timestep=".001"/><asset>
          <hfield name="terrain" file="{image}" size="{hfield.get('size')}"/></asset>
          <worldbody><geom name="C_V_Adixing_Plane" type="hfield" hfield="terrain"/>
            <body><freejoint/><geom name="collision_front_dangban_box" type="box"
             size="{bumper.get('size')}" mass=".1"/></body></worldbody></mujoco>"""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "probe.xml"
            path.write_text(xml)
            model = mtx.load_model(str(path))
            distance = RoughClearance(model)
            xy = np.random.default_rng(21).uniform([-2., -1.25], [2., 1.25], (12, 2))
            data = mtx.SceneData(model, batch=[len(xy)])
            pair = np.array([[distance.bumper.index, model.get_geom("C_V_Adixing_Plane").index]], dtype=np.uint32)
            q = data.dof_pos.copy()
            q[:, :2] = xy
            q[:, 3:] = [0, 0, 0, 1]
            velocity = np.zeros_like(data.dof_vel)
            first = np.full(len(xy), np.nan)
            for z in np.arange(.37, .01, -.003):
                q[:, 2] = z
                data.set_dof_pos(q, model)
                data.set_dof_vel(velocity)
                model.forward_kinematic(data)
                model.step(data)
                hits = model.get_contact_query(data).is_colliding(pair).ravel()
                first[np.isnan(first) & hits] = z
                if np.isfinite(first).all():
                    break
            self.assertTrue(np.isfinite(first).all())
            q[:, 2] = first
            data.set_dof_pos(q, model)
            model.forward_kinematic(data)
            gaps, rough = distance.measure(data)
            self.assertTrue(rough.all())
            self.assertLess(float(gaps.max()), .015)
            q[:, 2] += .10
            data.set_dof_pos(q, model)
            model.forward_kinematic(data)
            raised, _ = distance.measure(data)
            self.assertTrue((raised > .035).all())
