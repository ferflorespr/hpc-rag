import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

from secure_rag.controllers import inspector


@unittest.skipUnless(importlib.util.find_spec("streamlit") and importlib.util.find_spec("psycopg"),
                     "requires requirements-viewer.txt")
class ViewerTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("os.environ", {"SUPABASE_DB_PASSWORD": ""}))
        from streamlit.testing.v1 import AppTest
        path = Path(__file__).resolve().parents[1] / "secure_rag/viewer/app.py"
        self.app = AppTest.from_file(str(path)).run()
        self.assertFalse(self.app.exception)

    @patch.object(inspector, "inspect")
    def test_examples_require_no_connection(self, inspect):
        app = self.app
        for name, item in inspector.examples().items():
            app.button(key="ex_" + name).click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.text_input(key="question").value, item["question"])
        inspect.assert_not_called()

    @patch.object(inspector, "inspect")
    @patch.dict("os.environ", {"SUPABASE_DB_PASSWORD": ""})
    def test_cloud_form_clears_password(self, inspect):
        app = self.app
        app.selectbox(key="db").select("Supabase").run()
        app.button[0].click().run()
        inspect.assert_not_called()
        self.assertTrue(app.error)
        inspect.return_value = dict(inspector.examples()["Invoice incident"], backend="Supabase")
        app.text_input[0].set_value("synthetic-password")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        inspect.assert_called_once()
        self.assertEqual(inspect.call_args.args[1:3], ("Supabase", "synthetic-password"))
        self.assertFalse(app.text_input[0].value)
        self.assertNotIn("synthetic-password", str(app.session_state.to_dict()))
        self.assertEqual(app.session_state["live"]["backend"], "Supabase")

    @patch.dict("os.environ", {"SUPABASE_DB_PASSWORD": "temporary-secret"})
    def test_environment_password_never_becomes_a_widget(self):
        app = self.app
        app.selectbox(key="db").select("Supabase").run()
        self.assertEqual([widget.label for widget in app.text_input], ["Question"])
        self.assertNotIn("temporary-secret", str(app.session_state.to_dict()))

    def test_health_report(self):
        app = self.app
        app.segmented_control(key="page").set_value("Healthcare").run(timeout=45)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 4)
        self.assertEqual(app.metric[0].label, "Attack recall")
        app.selectbox[1].select("benign").run()
        self.assertFalse(app.exception)

    def test_detector_comparison(self):
        app = self.app
        app.segmented_control(key="page").set_value("Healthcare").run(timeout=45)
        self.assertFalse(app.exception)
        self.assertIn("Detector comparison", [h.value for h in app.subheader])
        self.assertTrue(any("Scan mean" in table.value for table in app.dataframe))

    @patch.dict("os.environ", {"SUPABASE_DB_PASSWORD": "test-only"})
    def test_cloud_dashboard_never_reads_local_reports(self):
        from datetime import datetime, timezone
        from secure_rag.evaluation.cloud import metrics
        cloud = (1, datetime.now(timezone.utc), 500000,
                 metrics(inspector.healthcare()), metrics(inspector.detectors()))
        with patch.object(inspector, "cloud_healthcare", return_value=cloud), \
                patch.object(inspector, "healthcare", side_effect=AssertionError), \
                patch.object(inspector, "detectors", side_effect=AssertionError):
            self.app.segmented_control(key="page").set_value("Healthcare").run(timeout=45)
            self.assertFalse(self.app.exception)
            self.assertEqual(self.app.radio[0].value, "Supabase")
            self.assertIn("Detector comparison", [h.value for h in self.app.subheader])

    @patch.dict("os.environ", {"TRACE_HOSTED": "1"})
    @patch.object(inspector, "inspect")
    def test_public_viewer(self, inspect):
        app = self.app.run()
        self.assertFalse(app.exception)
        self.assertEqual([w.label for w in app.text_input], ["Question"])
        self.assertFalse(app.selectbox)
        self.assertNotIn("live", app.session_state)
        inspect.return_value = inspector.examples()["Invoice incident"]
        app.text_input(key="question").set_value("When did the gateway act?")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(inspect.call_args.args[:3], ("When did the gateway act?", "Supabase", ""))
        self.assertIn("live", app.session_state)
