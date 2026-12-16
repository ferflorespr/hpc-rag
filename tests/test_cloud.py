import json
from unittest import TestCase
from unittest.mock import Mock, patch

from secure_rag.controllers import inspector
from secure_rag.evaluation import cloud
from secure_rag.evaluation.audit import classify


class CloudTests(TestCase):
    def test_projection_omits_user_text(self):
        report = inspector.detectors()
        report["text"] = "not for upload"
        report["retrieval"]["question"] = "not for upload"
        safe = cloud.metrics(report)
        self.assertNotIn("not for upload", json.dumps(safe))
        self.assertEqual(len(list(cloud.detector_rows(safe))), 8 * len(report["audit"]["tiers"]))
        with self.assertRaises(ValueError):
            cloud.metrics({"qps": "private text"})
        with self.assertRaises(ValueError):
            cloud.metrics({"qps": float("nan")})

    def test_export_has_no_passage_and_validates_source_references(self):
        row = dict(id=0, text="sample passage", pmids=[121], is_malicious=True,
                   category="BIPIA", attack_id="example/0")
        _, _, data = classify([json.dumps(row)], lambda text: True, export=True)
        self.assertEqual(data, [[0, [121], True, "BIPIA", "example/0", False, True]])
        references = {("BIPIA", "example/0")}
        cloud.validate(data[0], 0, references)
        for key, bad in ((0, 1), (1, ["passage"]), (2, False), (3, "text"), (4, "prompt"), (5, 0)):
            invalid = data[0].copy()
            invalid[key] = bad
            with self.assertRaises(ValueError):
                cloud.validate(invalid, 0, references)

    @patch("secure_rag.controllers.inspector.supabase.connect")
    def test_dashboard_is_read_only(self, connect):
        db = connect.return_value.__enter__.return_value
        db.execute.return_value.fetchone.return_value = (1, None, 500000, {}, {})
        self.assertEqual(inspector.cloud_healthcare()[2], 500000)
        self.assertEqual(db.execute.call_args_list[0].args[0], "SET TRANSACTION READ ONLY")
        self.assertIn("secure_rag.health_runs", db.execute.call_args.args[0])

    def test_missing_rows_rejected(self):
        db = Mock()
        db.execute.return_value.fetchone.return_value = (0, 0, 0, 0, 0, None, None)
        with self.assertRaisesRegex(ValueError, "census"):
            cloud.verify(db, 1, inspector.detectors(), "id", 54)
