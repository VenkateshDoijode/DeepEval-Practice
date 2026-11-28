"""Tests for hallucination wiring and context data.

Everything runs offline; the live test is skipped unless ANTHROPIC_API_KEY
is set.
"""

import os
import unittest

from deepeval.metrics import HallucinationMetric

from deepeval_engine import (
    DATA_FILE,
    _judge,
    load_raw,
    missing_fields,
    to_test_case,
)
from metrics import hallucination
from test_cases.stub_judge import StubJudge


class TestHallucinationWiring(unittest.TestCase):
    """Sanity-check the hallucination module's contract with the engine."""

    def test_required_fields(self):
        """Hallucination needs `context` — the ground truth to check against."""
        self.assertEqual(hallucination.REQUIRED_FIELDS, ("context",))

    def test_create_metric_returns_deepeval_metric(self):
        """create_metric must build the real deepeval metric with our cutoff."""
        metric = hallucination.create_metric(threshold=0.8, model=StubJudge())
        self.assertIsInstance(metric, HallucinationMetric)
        self.assertEqual(metric.threshold, 0.8)


class TestFieldGating(unittest.TestCase):
    """The engine skips a metric when the case lacks its required fields."""

    def test_missing_fields_detected(self):
        """A case with no `context` must report it as missing."""
        raw_case = next(
            raw
            for raw in load_raw(DATA_FILE)
            if raw.get("name") == "savings_apy_wrong"
        )
        self.assertEqual(
            missing_fields(to_test_case(raw_case, 0), "hallucination"),
            ["context"],
        )

    def test_present_fields_not_missing(self):
        """A fully-specified case reports nothing missing."""
        raw_case = next(
            raw
            for raw in load_raw(DATA_FILE)
            if raw.get("name") == "balance_inquiry"
        )
        self.assertEqual(
            missing_fields(to_test_case(raw_case, 0), "hallucination"), []
        )


class TestHallucinationData(unittest.TestCase):
    """Guard the test-data file: hallucination cases need context."""

    def test_hallucination_cases_have_context(self):
        """Every case asking for hallucination supplies ground-truth context."""
        for index, raw in enumerate(load_raw(DATA_FILE)):
            if "hallucination" in raw.get("metrics", []):
                test_case = to_test_case(raw, index)
                self.assertTrue(test_case.context, raw.get("name"))

    @unittest.skipUnless(
        os.environ.get("ANTHROPIC_API_KEY"), "needs a judge API key"
    )
    def test_live_hallucination_scores(self):
        """End-to-end: a real judge call returns a sane [0, 1] score."""
        raw_case = next(
            raw
            for raw in load_raw(DATA_FILE)
            if raw.get("name") == "overdraft_fee_wrong"
        )
        metric = hallucination.create_metric(
            threshold=raw_case.get("threshold", 0.5), model=_judge()
        )
        metric.measure(to_test_case(raw_case, 0))
        self.assertIsInstance(metric.score, float)
        self.assertTrue(0.0 <= metric.score <= 1.0)


if __name__ == "__main__":
    unittest.main()
