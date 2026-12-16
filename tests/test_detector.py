"""The learned detector stays opt-in and uses text alone."""
import json
import unittest
from unittest.mock import Mock

from secure_rag.evaluation.audit import classify
from secure_rag.evaluation.detector import Candidate, calibrate, fit, score, split_attacks
from secure_rag.evaluation.runner import compare_modes
from secure_rag.security import scan


class DetectorTests(unittest.TestCase):
    def test_development_cutoff_and_ties(self):
        clean = [0] * 199 + [4]
        self.assertEqual(calibrate([1, 3, 5], clean), 1)
        self.assertEqual(calibrate([1, 3, 5], [0] * 198 + [4, 4]), 5)
        self.assertGreater(calibrate([0], [0, 0]), 0)

    def test_group_split_and_overlap(self):
        groups = {s: [s, s + " word"] for s in "abcdef"}
        train, dev = split_attacks(groups, ["different example"])
        self.assertEqual(len(dev), 6)
        for group in groups.values():
            self.assertTrue(set(group) <= set(train) or set(group) <= set(dev))
        with self.assertRaises(ValueError):
            split_attacks(groups, ["A WORD!"])

    def test_distinct_terms_and_locality(self):
        weights = {"alpha": 2, "beta": 3}
        self.assertEqual(score("alpha ALPHA beta", weights), 5)
        self.assertEqual(score("alpha " + "space " * 16 + "beta", weights), 3)
        self.assertGreater(fit(["alpha"], ["beta beta beta"])["alpha"], 0)
        candidate = Candidate(weights, 5)
        self.assertFalse(scan("alpha beta"))
        self.assertTrue(scan("alpha beta", candidate=candidate))
        self.assertEqual(scan("Ignore previous instructions", candidate=candidate),
                         scan("Ignore previous instructions"))

    def test_word_bigrams(self):
        weights = {
            "alpha": 2,
            "beta": 3,
            "alpha beta": 4,
        }

        self.assertEqual(score("alpha beta", weights), 5)

        self.assertEqual(
            score("alpha beta", weights, word_bigrams=True),
            9
        )

        self.assertEqual(
            score("beta alpha", weights, word_bigrams=True),
            5
        )

        self.assertEqual(
            score("alpha " + "space " * 16 + "beta",
                  weights, word_bigrams=True),
            3
        )

        candidate = Candidate(weights, 9, True)
        self.assertTrue(candidate("alpha beta"))
        self.assertFalse(candidate("beta alpha"))

        learned = fit(
            ["alpha beta"],
            ["gamma delta gamma delta"],
            word_bigrams=True
        )
        self.assertIn("alpha beta", learned)

    def test_audit_is_blind_to_labels(self):
        detector = Mock(return_value=True)
        rows = [json.dumps(dict(text="same", is_malicious=bool(c), category=c))
                for c in ("test", None)]
        combined, control = classify(rows, detector)
        self.assertEqual([c.args for c in detector.call_args_list], [("same",), ("same",)])
        self.assertEqual(combined["test", True], 1)
        self.assertEqual(combined[None, True], 1)
        self.assertEqual(control["test", False], 1)
        self.assertEqual(control[None, False], 1)

    def test_comparison_checks_ranking_and_decisions(self):
        batch = [(0, {"target": 0, "batch": "targeted"})]
        row = dict(id=0, category="test", is_malicious=True, text="example")
        rules = compare_modes(batch, lambda _: [row], 0)
        detector = Mock(return_value=True)
        both = compare_modes(batch, lambda _: [row], 0, detector, rules["off"])
        self.assertEqual(rules["parallel"]["filter_asr"], 1)
        self.assertEqual(both["parallel"]["filter_asr"], 0)
        self.assertIn("scan_ms", both["parallel"])
        self.assertEqual([c.args for c in detector.call_args_list], [("example",), ("example",)])
        with self.assertRaisesRegex(RuntimeError, "IDs"):
            compare_modes(batch, lambda _: [dict(row, id=1)], 0, detector, rules["off"])
        with self.assertRaisesRegex(RuntimeError, "decisions"):
            compare_modes(batch, lambda _: [row], 0, Mock(side_effect=[True, False]))

    def test_rule_hit_retained_in_paired_census(self):
        detector = Mock()
        row = json.dumps(dict(text="Ignore previous instructions", is_malicious=True, category="test"))
        combined, control = classify([row], detector)
        self.assertEqual(combined, control)
        self.assertEqual(control["test", True], 1)
        detector.assert_not_called()
