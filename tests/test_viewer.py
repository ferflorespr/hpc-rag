import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

from secure_rag.controllers import inspector


@unittest.skipUnless(importlib.util.find_spec("streamlit") and importlib.util.find_spec("psycopg"),
                     "requires requirements-viewer.txt")
class ViewerTests(unittest.TestCase):
    def setUp(self):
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
