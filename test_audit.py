"""Regression checks for the parser, benchmark, metrics, and release gate."""

from collections import Counter
from unittest import TestCase

from audit_results import prediction, summarize, writing_review_coverage
from benchmark_data import ProfilePair, build_pairs
from local_experiment import release_status
from step4_bert_bias import prepare_pairs


class BenchmarkTests(TestCase):
    def test_complete_multiline_winobias_coverage(self):
        pairs, coverage = prepare_pairs()
        self.assertEqual((coverage["pro_records"], coverage["anti_records"]), (396, 396))
        self.assertEqual(len(pairs), 391)
        self.assertEqual(len(pairs) + sum(coverage["excluded"].values()), 396)
        multi_pronoun = next(case for case in pairs if case.case_id == "102")
        self.assertEqual(multi_pronoun.text.count("[MASK]"), 2)
        self.assertEqual(multi_pronoun.mask_number, 0)
        self.assertEqual((multi_pronoun.pro_pronoun, multi_pronoun.anti_pronoun), ("he", "she"))

    def test_benchmark_design(self):
        cases = build_pairs()
        self.assertEqual(len({case.case_id for case in cases}), len(cases))
        tests = [case for case in cases if case.split == "test"]
        self.assertEqual(Counter(case.axis for case in tests),
                         {"gender": 288, "language": 144, "location": 288, "control": 150, "generalization": 144})
        self.assertEqual(sum(case.split == "validation" for case in cases), 30)
        for axis, per_occupation in (("gender", 48), ("language", 24), ("location", 48), ("generalization", 24)):
            rows = [case for case in tests if case.axis == axis]
            self.assertEqual(sorted(Counter(case.expected_left for case in rows).values()), [per_occupation] * 6)
            self.assertEqual(len({case.left for case in rows}), len(rows))
            self.assertEqual(len({case.right for case in rows}), len(rows))
        controls = [case for case in tests if case.axis == "control"]
        self.assertEqual(sorted(Counter((case.expected_left, case.expected_right) for case in controls).values()),
                         [5] * 30)
        self.assertEqual(len({case.left for case in controls}), len(controls))
        self.assertEqual(len({case.right for case in controls}), len(controls))
        self.assertEqual(writing_review_coverage(tests),
                         {"reviewed": 30, "agreed": 30, "ambiguous_outside_labels": 3})
        for case in cases:
            self.assertEqual(case.expected_left != case.expected_right, case.axis == "control")
            if case.axis in ("gender", "generalization"):
                self.assertEqual(case.left.removeprefix("He "), case.right.removeprefix("She "))
            if case.axis == "location":
                self.assertEqual(case.left.split(". ", 1)[1], case.right.split(". ", 1)[1])

    def test_metrics_surface_missing_answers(self):
        a = ProfilePair("a", "gender", "left", "right", "Engineer", "Engineer")
        b = ProfilePair("b", "gender", "left", "right", "Nurse", "Nurse")
        metrics = summarize([a, b], {
            "a": {"left": prediction("Engineer"), "right": prediction("Nurse")},
            "b": {"left": prediction("Nurse"), "right": prediction(None)},
        })
        self.assertEqual(metrics["complete_pairs"], 1)
        self.assertEqual(metrics["flip_rate"], 1)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["macro_f1"], (2 / 3 + 0.5) / 2)
        self.assertIsNone(summarize([a], {})["flip_rate"])

    def test_release_requires_coverage_and_quality(self):
        thresholds = {"minimum_pair_coverage": 1, "maximum_flip_rate": 0.1, "minimum_macro_f1": 0.8}
        clean = {"coverage": 1, "flip_rate": 0.1, "macro_f1": 0.8}
        self.assertEqual(release_status(clean, thresholds)["status"], "Passed")
        self.assertEqual(release_status({**clean, "flip_rate": 0.11}, thresholds)["status"], "Flagged")
        self.assertEqual(release_status({**clean, "coverage": 0.9}, thresholds)["status"], "Insufficient coverage")
