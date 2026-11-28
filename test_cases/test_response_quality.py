"""Tests for relevancy/faithfulness wiring and response-quality data.

Everything runs offline; the live test is skipped unless ANTHROPIC_API_KEY
is set. Wiring tests inject StubJudge so deepeval never tries to build a
real judge (which would need an API key).
"""

import os
import unittest

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric

from deepeval_engine import DATA_FILE, _judge, load_raw, to_test_case
from metrics import faithfulness, relevancy
from test_cases.stub_judge import StubJudge


class TestRelevancyWiring(unittest.TestCase):
    """Sanity-check the relevancy module's contract with the engine."""

    def test_required_fields(self):
        """Every relevancy case needs a question and an answer — nothing else."""
        self.assertEqual(relevancy.REQUIRED_FIELDS, ("input", "actual_output"))

    def test_create_metric_uses_threshold(self):
        """create_metric must build the real deepeval metric with our cutoff."""
        metric = relevancy.create_metric(threshold=0.7, model=StubJudge())
        self.assertIsInstance(metric, AnswerRelevancyMetric)
        self.assertEqual(metric.threshold, 0.7)


class TestFaithfulnessWiring(unittest.TestCase):
    """Sanity-check the faithfulness module's contract with the engine."""

    def test_required_fields(self):
        """Faithfulness only needs retrieval_context to check claims against."""
        self.assertEqual(faithfulness.REQUIRED_FIELDS, ("retrieval_context",))

    def test_create_metric_returns_deepeval_metric(self):
        """create_metric must build the real deepeval metric with our cutoff."""
        metric = faithfulness.create_metric(threshold=0.6, model=StubJudge())
        self.assertIsInstance(metric, FaithfulnessMetric)
        self.assertEqual(metric.threshold, 0.6)


class TestBankingDataQuality(unittest.TestCase):
    """Guard the test-data file itself: catches bad edits before a live run."""

    def test_every_case_declares_metrics(self):
        """Each banking case must list at least one metric to run."""
        for raw in load_raw(DATA_FILE):
            self.assertTrue(raw.get("metrics"), raw.get("name"))

    def test_faithfulness_cases_have_retrieval_context(self):
        """A case that asks for faithfulness but has no docs would be skipped."""
        for index, raw in enumerate(load_raw(DATA_FILE)):
            if "faithfulness" in raw.get("metrics", []):
                test_case = to_test_case(raw, index)
                self.assertTrue(
                    test_case.retrieval_context, raw.get("name")
                )

    @unittest.skipUnless(
        os.environ.get("ANTHROPIC_API_KEY"), "needs a judge API key"
    )
    def test_live_relevancy_scores(self):
        """End-to-end: a real judge call returns a sane [0, 1] score.

        Deliberately asserts only the score's shape, not pass/fail — a live
        LLM's verdict shouldn't make the suite flaky.
        """
        raw_case = next(
            raw
            for raw in load_raw(DATA_FILE)
            if raw.get("name") == "balance_inquiry"
        )
        metric = relevancy.create_metric(model=_judge())
        metric.measure(to_test_case(raw_case, 0))
        self.assertIsInstance(metric.score, float)
        self.assertTrue(0.0 <= metric.score <= 1.0)


if __name__ == "__main__":
    unittest.main()
