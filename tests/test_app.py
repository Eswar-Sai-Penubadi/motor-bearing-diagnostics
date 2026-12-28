import unittest

from streamlit.testing.v1 import AppTest


class Dashboard(unittest.TestCase):
    def test_controls(self):
        ui = AppTest.from_file("app.py", default_timeout=30).run()
        self.assertFalse(ui.exception)
        self.assertEqual(len(ui.metric), 4)
        next(w for w in ui.selectbox if w.label == "Bearing ID").set_value("KI04").run()
        self.assertEqual(ui.metric[3].value, "Inner race")
        next(w for w in ui.radio if w.label == "Sensor").set_value(
            "Phase current"
        ).run()
        self.assertFalse(ui.exception)
        next(w for w in ui.radio if w.label == "Source").set_value(
            "Training examples"
        ).run()
        self.assertFalse(ui.exception)
