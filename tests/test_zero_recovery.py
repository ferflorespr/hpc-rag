"""Exercise the public Gradio callback without reserving accelerator hardware."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

from secure_rag.rag import space


class RecoveryTests(TestCase):
    def setUp(self):
        script = Path(__file__).resolve().parents[1] / "deployment/zero/app.py"
        spec = spec_from_file_location("test_space_entrypoint", script)
        self.app = module_from_spec(spec)
        modules = dict(models=Mock(), gradio=MagicMock(), spaces=Mock())
        modules["spaces"].GPU.side_effect = lambda **kwargs: lambda handler: handler
        with patch.dict("sys.modules", modules):
            spec.loader.exec_module(self.app)

    def test_allocation_failure_returns_cited_cpu_answer(self):
        query = "What happened to the invoice?"
        result = {"status": "answered", "answer_mode": "generated", "answer": "Quarantined.",
                  "citations": [dict(source="MAIL-47", chunk=0, evidence="Mail gateway log")]}
        with patch.object(self.app, "infer", side_effect=RuntimeError("allocation")), \
                patch.object(self.app, "run_pipeline", return_value=(result, {"compute": "Hugging Face CPU"})) as run:
            answer, citations, trace = self.app.ask(query)
        run.assert_called_once_with(query, "cpu")
        self.assertEqual(answer, "Quarantined.")
        self.assertEqual(citations[0][0], "MAIL-47")
        self.assertEqual(trace["compute"], "Hugging Face CPU")

    def test_no_replay_on_database_failure(self):
        with patch.object(self.app.pipeline, "ask", side_effect=space.RetrievalError("unavailable")) as ask:
            answer, rows, trace = self.app.ask("What happened?")
        self.assertEqual(ask.call_count, 1)
        self.assertEqual(trace["status"], "retrieval_unavailable")
        self.assertIn("Supabase", answer)
        self.assertFalse(rows)

    def test_service_outage_returns_readable_output(self):
        with patch.object(self.app, "infer", side_effect=RuntimeError()), \
                patch.object(self.app, "run_pipeline", side_effect=MemoryError()):
            answer, rows, trace = self.app.ask("What happened?")
        self.assertEqual(trace["status"], "inference_unavailable")
        self.assertTrue(answer)
        self.assertFalse(rows)
