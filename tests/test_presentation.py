"""Functional smoke check for the presentation's navigation and exhibits."""
import sys
import unittest
import io
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class PresentationCheck(unittest.TestCase):
    def test_all_chapters_and_exhibits(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception, str(app.exception))
        chapters = list(app.radio(key="section").options)
        for chapter in chapters:
            app.radio(key="section").set_value(chapter).run()
            self.assertFalse(app.exception, f"{chapter}: {app.exception}")
            if chapter == "The Mathematics":
                for topic in list(app.selectbox(key="math_topic").options):
                    app.selectbox(key="math_topic").set_value(topic).run()
                    self.assertFalse(app.exception, f"{topic}: {app.exception}")
                    self.assertTrue(app.latex, f"No displayed equation for {topic}")
            if chapter == "Measured Results":
                for family in list(app.radio(key="result_family").options):
                    app.radio(key="result_family").set_value(family).run()
                    self.assertFalse(app.exception, f"{family}: {app.exception}")
            if chapter == "Volume Analysis":
                for projection in list(app.selectbox(key="volume_projection").options):
                    app.selectbox(key="volume_projection").set_value(projection).run()
                    self.assertFalse(app.exception, f"{projection}: {app.exception}")
                app.radio(key="volume_input_mode").set_value("Analyze a volume").run()
                self.assertFalse(app.exception, str(app.exception))
                # AppTest does not expose a file-uploader driver. Exercise the
                # real loader and analysis, then the uploaded-result UI path.
                from volume_analysis import load_volume, analyze_volume
                payload = io.BytesIO()
                np.save(payload, np.arange(210, dtype=np.float32).reshape(5, 6, 7))
                loaded = load_volume(payload.getvalue(), "test.npy", spacing=(0.5, 1.0, 3.0))
                app.session_state["active_volume_analysis"] = (loaded.array, analyze_volume(loaded), "test.npy")
                app.run()
                self.assertFalse(app.exception, str(app.exception))
                self.assertTrue(any(m.value == "210" for m in app.metric))
                for axis in [0, 1, 2]:
                    app.selectbox(key="volume_slice_axis").set_value(axis).run()
                    self.assertFalse(app.exception, str(app.exception))
                app.button(key="clear_volume").click().run()
                self.assertNotIn("active_volume_analysis", app.session_state)
        app.radio(key="section").set_value("Mission Control").run()
        app.button[-1].click().run()
        self.assertEqual(app.radio(key="section").value, "The Research Story")
        app.toggle(key="presenter_notes").set_value(True).run()
        self.assertFalse(app.exception, str(app.exception))


if __name__ == "__main__":
    unittest.main()
