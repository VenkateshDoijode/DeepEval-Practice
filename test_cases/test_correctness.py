"""Tests for correctness wiring and loader error paths.

Everything runs offline; the live test is skipped unless ANTHROPIC_API_KEY
is set.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

from deepeval.metrics import GEval

from deepeval_engine import DATA_FILE, _judge, load_raw, to_test_case
from metrics import correctness
from test_cases.stub_judge import StubJudge


class TestCorrectnessWiring(unittest.TestCase):
    """Sanity-check the correctness module's contract with the engine."""

    def test_required_fields(self):
        """Correctness needs `expected_output` — the reference answer."""
        self.assertEqual(correctness.REQUIRED_FIELDS, ("expected_output",))

    def test_create_metric_returns_named_geval(self):
        """create_metric must build a GEval named 'Correctness' with our cutoff."""
        metric = correctness.create_metric(threshold=0.6, model=StubJudge())
        self.assertIsInstance(metric, GEval)
        self.assertEqual(metric.name, "Correctness")
        self.assertEqual(metric.threshold, 0.6)


class TestLoaderErrors(unittest.TestCase):
    """The loader must fail loud (ValueError) on malformed test data."""

    def _write_temp(self, content: str, suffix: str = ".json") -> Path:
        """Write content to a temp file; auto-deleted after the test."""
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=suffix, delete=False)
        tmp.write(content)
        tmp.close()
        self.addCleanup(os.unlink, tmp.name)
        return Path(tmp.name)

    def test_non_json_suffix_raises(self):
        """Only .json test-data files are accepted."""
        with self.assertRaises(ValueError):
            load_raw(self._write_temp("[]", suffix=".yaml"))

    def test_non_list_document_raises(self):
        """The data file must hold a list of cases, not a single object."""
        with self.assertRaises(ValueError):
            load_raw(self._write_temp(json.dumps({"input": "i"})))

    def test_missing_input_raises(self):
        """A case without `input` can't be evaluated — fail at load time."""
        with self.assertRaises(ValueError):
            to_test_case({"actual_output": "o"}, 0)

    def test_missing_actual_output_raises(self):
        """A case without `actual_output` can't be evaluated either."""
        with self.assertRaises(ValueError):
            to_test_case({"input": "i"}, 0)

    def test_unknown_metric_raises(self):
        """A typo'd metric name fails loud instead of silently skipping."""
        raw = {"input": "i", "actual_output": "o", "metrics": ["telepathy"]}
        with self.assertRaises(ValueError):
            to_test_case(raw, 0)


class TestCorrectnessData(unittest.TestCase):
    """Guard the test-data file: correctness cases need expected_output."""

    def test_correctness_cases_have_expected_output(self):
        """Every case asking for correctness supplies a reference answer."""
        for index, raw in enumerate(load_raw(DATA_FILE)):
            if "correctness" in raw.get("metrics", []):
                test_case = to_test_case(raw, index)
                self.assertTrue(test_case.expected_output, raw.get("name"))

    @unittest.skipUnless(
        os.environ.get("ANTHROPIC_API_KEY"), "needs a judge API key"
    )
    def test_live_correctness_scores(self):
        """End-to-end: a real judge call returns a sane [0, 1] score."""
        raw_case = next(
            raw
            for raw in load_raw(DATA_FILE)
            if raw.get("name") == "savings_apy_wrong"
        )
        metric = correctness.create_metric(model=_judge())
        metric.measure(to_test_case(raw_case, 0))
        self.assertIsInstance(metric.score, float)
        self.assertTrue(0.0 <= metric.score <= 1.0)


if __name__ == "__main__":
    unittest.main()
