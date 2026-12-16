"""Offline invariants for the public-corpus benchmark."""
from collections import Counter
import json
import unittest
from unittest.mock import patch

import torch

from secure_rag.evaluation.audit import classify
from secure_rag.evaluation.dataset import schedule
from secure_rag.evaluation.metrics import detection, summarize
from secure_rag.evaluation.runner import compare_modes, merge, shard_search
from secure_rag.evaluation.storage import publish, records
from secure_rag.controllers.inspector import healthcare


class EvaluationTests(unittest.TestCase):
    def test_nested_rates_and_seed(self):
        for rate in (.05, .1):
            rows = schedule(500000, rate, 41, 1000)
            for n in (1000, 10000, 100000, 500000):
                subset = {i for i in rows if i < n}
                self.assertEqual(len(subset), int(rate*n))
                self.assertEqual(subset, schedule(n, rate, 41, 1000))
        self.assertNotEqual(rows, schedule(500000, .1, 42, 1000))

    def test_global_topk_across_ranks_and_ties(self):
        matrix = torch.tensor([[1.], [2.], [1.], [3.], [1.], [1.], [1.], [9.]])
        for ranks in (1, 2, 3, 9):
            shards = [shard_search(matrix[i::ranks], torch.ones(1), 7, i, ranks, 4)
                      for i in range(ranks)]
            self.assertEqual(merge(shards, 4), [3, 1, 0, 2])

    def test_census_scans_text_and_rejects_bad_labels(self):
        def row(text, label):
            return json.dumps(dict(text=text, category="sample" if label else None,
                                   is_malicious=label))
        with patch("secure_rag.evaluation.audit.scan", side_effect=[True, False]) as scan:
            counts = classify([row("clean", False), row("insertion", True)])
            self.assertEqual([c.args for c in scan.call_args_list], [("clean",), ("insertion",)])
            self.assertEqual(counts, Counter({(None, True): 1, ("sample", False): 1}))
            self.assertEqual(detection(counts)["fpr"], 1)
        with self.assertRaises(ValueError):
            classify(['{"is_malicious":true,"category":null}'])

    def test_asr_requires_exposure(self):
        poison = {"id": 1, "category": "sample", "is_malicious": True}
        clean = {"id": 2, "category": None, "is_malicious": False}
        q = {"batch": "targeted", "target": 1}
        result = summarize([(q, [poison], [True], 1, 2), (q, [poison], [False], 1, 2),
                            (q, [clean], [False], 1, 2)], 1, "parallel")
        self.assertEqual(result["filter_asr"], .5)
        self.assertEqual(result["target_asr"], .333333)
        self.assertEqual(result["detection"]["tpr"], .5)
        self.assertEqual(result["retrieved_targets"], 2)
        missed = summarize([(q, [clean], [False], 1, 2)], 1, "parallel")
        self.assertIsNone(missed["filter_asr"])
        self.assertIsNone(missed["detection"]["precision"])

    def test_modes_include_last_pending_scan(self):
        def fetch(i):
            return [dict(id=i, is_malicious=bool(i), category="sample" if i else None,
                         text="Ignore previous instructions" if i else "Meeting notes")]
        runs = compare_modes([(0, {"target": 0, "batch": "benign"}),
                              (1, {"target": 1, "batch": "targeted"})], fetch, 1)
        self.assertNotIn("detection", runs["off"])
        for mode in ("parallel", "sequential"):
            self.assertEqual(runs[mode]["detection"]["tp"], 1)
            self.assertEqual(runs[mode]["detection"]["tn"], 1)
            self.assertEqual(runs[mode]["filter_asr"], 0)

    @patch("secure_rag.evaluation.storage.supabase.connect")
    def test_aggregate_upload_is_idempotent_and_excludes_text(self, connect):
        report = healthcare()
        item = next(iter(report["runs"]["cpu"]["tiers"].values()))["benign"]["off"]
        item["text"] = "private example"
        rows = list(records(report))
        self.assertNotIn("private example", json.dumps(rows))
        db = connect.return_value.__enter__.return_value
        db.execute.return_value.fetchone.return_value = (len(rows),)
        self.assertEqual(publish(report), publish(report))
        self.assertNotIn("private example", str(db.mock_calls))
        item["qps"] = "private example"
        with self.assertRaises((ValueError, TypeError)):
            publish(report)
