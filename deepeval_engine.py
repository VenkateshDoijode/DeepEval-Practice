#!/usr/bin/env python3
"""A tiny evaluation runner built on the deepeval framework.

How it works, end to end:
    1. Read the raw case dicts from testdata/banking_llm_tests.json.
    2. Turn each dict into a deepeval ``LLMTestCase`` object.
    3. For each case, build the deepeval metrics named in its "metrics" list
       (skipping any metric whose required fields the case doesn't have).
    4. Call deepeval's own ``evaluate()``, which runs the metrics and prints
       a PASS/FAIL report for us.

    python deepeval_engine.py            # evaluate every case
    python deepeval_engine.py --check    # dry run: show what would run
    python deepeval_engine.py --demo     # offline demo: heuristic scores
    python -m unittest discover test_cases

Set ANTHROPIC_API_KEY or OPENAI_API_KEY in the environment or a .env file.
"""

import argparse
import datetime
import json
import logging
import os
import sys
from pathlib import Path

# Put this script's directory on the import path so `metrics` resolves no
# matter which directory the script is launched from.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from deepeval import evaluate
from deepeval.evaluate.configs import DisplayConfig
from deepeval.evaluate.console_report import EvaluationConsoleReport
from deepeval.evaluate.utils import TestResult
from deepeval.test_case import LLMTestCase
from deepeval.tracing.api import MetricData

import offline_scorer
from metrics import correctness, faithfulness, hallucination, relevancy

logger = logging.getLogger("llm_testing")

# --- settings -----------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_FILE = ROOT_DIR / "testdata" / "banking_llm_tests.json"
RESULTS_DIR = ROOT_DIR / "results"  # per-case evidence JSON lands here
JUDGE = "anthropic"  # which LLM judges the metrics: "anthropic" or "openai"
ANTHROPIC_MODEL = "claude-sonnet-4-5-20250929"
THRESHOLD = 0.5  # default pass/fail cutoff; a case may override it

# Maps the metric names used in the JSON data to the module that builds the
# matching deepeval metric object.
METRICS = {
    "relevancy": relevancy,
    "hallucination": hallucination,
    "correctness": correctness,
    "faithfulness": faithfulness,
}


def load_raw(path) -> list:
    """Read the JSON test-data file and return the raw case dicts.

    Each dict in the list describes one evaluation case (question, answer,
    reference fields, which metrics to run).

    Raises:
        ValueError: on a non-JSON file or a document that isn't a list.
    """
    path = Path(path)
    if path.suffix != ".json":
        raise ValueError(f"test data must be a .json file: {path}")
    raw_items = json.loads(path.read_text())
    if not isinstance(raw_items, list):
        raise ValueError(f"{path} must contain a JSON list of test cases")
    return raw_items


def to_test_case(raw: dict, index: int) -> LLMTestCase:
    """Build a deepeval ``LLMTestCase`` from one raw dict.

    ``LLMTestCase`` is deepeval's standard data object; every metric reads
    the fields it needs (input, actual_output, expected_output, context,
    retrieval_context) from it.

    Raises:
        ValueError: on a missing required field or unknown metric name.
    """
    # input and actual_output are the only fields every metric needs.
    for field_name in ("input", "actual_output"):
        if field_name not in raw:
            raise ValueError(
                f"case #{index} missing required field '{field_name}'"
            )
    # A case that omits "metrics" gets all four; typo'd names fail loud.
    unknown = [name for name in raw.get("metrics", METRICS) if name not in METRICS]
    if unknown:
        raise ValueError(
            f"case '{raw.get('name', index)}' unknown metrics: {', '.join(unknown)}"
        )
    return LLMTestCase(
        input=raw["input"],
        actual_output=raw["actual_output"],
        # .get() returns None when the key is absent; deepeval treats None
        # as "field not provided", and we skip metrics needing that field.
        expected_output=raw.get("expected_output"),
        context=raw.get("context"),
        retrieval_context=raw.get("retrieval_context"),
    )


def missing_fields(test_case: LLMTestCase, metric_name: str) -> list:
    """Return the fields the named metric needs that this case doesn't have.

    Each metric module declares a REQUIRED_FIELDS tuple (e.g. correctness
    needs "expected_output"). An empty return value means the metric can run.
    """
    return [
        field_name
        for field_name in METRICS[metric_name].REQUIRED_FIELDS
        if not getattr(test_case, field_name, None)
    ]


def _load_dotenv(path: Path) -> None:
    """Populate os.environ from a .env file without overriding real vars.

    Lets secrets (API keys) live in a local .env file instead of being
    hardcoded. setdefault() means a real environment variable always wins.
    """
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        stripped = line.strip()
        # Skip blank lines, comments, and anything without KEY=VALUE shape.
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _judge():
    """Return the judge model deepeval metrics should score with.

    Reads the API key with os.environ["KEY"] so a missing key fails loud at
    startup instead of halfway through the run. Returning None tells
    deepeval to use its built-in default (OpenAI GPT).
    """
    if JUDGE == "openai":
        os.environ["OPENAI_API_KEY"]
        return None  # deepeval's default GPT judge
    from deepeval.models import AnthropicModel

    return AnthropicModel(
        model=ANTHROPIC_MODEL, api_key=os.environ["ANTHROPIC_API_KEY"]
    )


def _print_plan(items: list) -> int:
    """Dry run: show which metrics would run per case, no judge calls.

    ``items`` is a list of (raw_dict, LLMTestCase) pairs. A metric shows
    SKIP when the case lacks the fields it needs.
    """
    for raw, test_case in items:
        logger.info(
            "%s (should_pass=%s)", raw.get("name", "?"), raw.get("should_pass", True)
        )
        for name in raw.get("metrics", METRICS):
            missing = missing_fields(test_case, name)
            status = "SKIP (missing: %s)" % ", ".join(missing) if missing else "run"
            logger.info("    %-14s %s", name, status)
    return 0


def _run_case(raw: dict, test_case: LLMTestCase, judge) -> bool:
    """Run one case's metrics via deepeval; return True if all pass.

    Builds only the metrics whose required fields exist on the case, then
    hands them to deepeval's evaluate(), which calls the judge LLM once per
    metric and prints a per-metric report table.
    """
    logger.info("\n=== %s ===", raw.get("name", "?"))
    metrics = []
    for name in raw.get("metrics", METRICS):
        missing = missing_fields(test_case, name)
        if missing:
            logger.info("    skipping %s (missing: %s)", name, ", ".join(missing))
            continue
        metrics.append(
            METRICS[name].create_metric(
                threshold=raw.get("threshold", THRESHOLD), model=judge
            )
        )
    if not metrics:
        return False  # nothing could run -> treat as a failed case
    case_name = str(raw.get("name", "case"))
    # results_folder makes deepeval write the full run evidence (scores,
    # reasons, prompts) to results/<case>/test_run_<timestamp>.json.
    result = evaluate(
        test_cases=[test_case],
        metrics=metrics,
        display_config=DisplayConfig(
            results_folder=str(RESULTS_DIR), results_subfolder=case_name
        ),
    )
    # Reuse deepeval's console report to also save HTML + Markdown copies of
    # the same results next to the JSON — no extra judge calls needed.
    report = EvaluationConsoleReport(result.test_results)
    report_dir = str(RESULTS_DIR / case_name)
    report.export_to_html(output_dir=report_dir, evaluation_name=case_name)
    report.export_to_markdown(output_dir=report_dir, evaluation_name=case_name)
    # EvaluationResult.test_results is one TestResult per case; .success is
    # True only when every metric on that case met its threshold.
    return all(test_result.success for test_result in result.test_results)


def _run_demo_case(raw: dict, test_case: LLMTestCase) -> bool:
    """Score one case with local heuristics (no judge); write demo evidence.

    Produces the same artifacts as a judged run — console table plus
    results/<case>/demo_result_<ts>.json, .html and .md — so the whole
    pipeline can be exercised without an API key. Scores are NOT real
    judge verdicts; reasons are labeled '[heuristic demo]'.
    """
    case_name = str(raw.get("name", "case"))
    logger.info("\n=== %s (demo: heuristic scores, not a real judge) ===", case_name)
    threshold = raw.get("threshold", THRESHOLD)
    metric_data = []
    for name in raw.get("metrics", METRICS):
        missing = missing_fields(test_case, name)
        if missing:
            logger.info("    skipping %s (missing: %s)", name, ", ".join(missing))
            continue
        result = offline_scorer.score(name, test_case)
        metric_data.append(
            MetricData(
                name=name,
                score=result["score"],
                reason=result["reason"],
                threshold=threshold,
                success=result["score"] >= threshold,
                evaluation_model="heuristic-demo",
            )
        )
    if not metric_data:
        return False
    test_result = TestResult(
        name=case_name,
        success=all(data.success for data in metric_data),
        conversational=False,
        metrics_data=metric_data,
        input=test_case.input,
        actual_output=test_case.actual_output,
    )
    report = EvaluationConsoleReport([test_result])
    report.render_to_terminal()
    _write_demo_evidence(case_name, raw, metric_data, report)
    return test_result.success


def _write_demo_evidence(case_name, raw, metric_data, report) -> None:
    """Persist a demo run: our JSON summary plus deepeval's HTML/MD reports."""
    case_dir = RESULTS_DIR / case_name
    case_dir.mkdir(parents=True, exist_ok=True)
    report.export_to_html(output_dir=str(case_dir), evaluation_name=case_name)
    report.export_to_markdown(output_dir=str(case_dir), evaluation_name=case_name)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    evidence = {
        "case": case_name,
        "judge": "heuristic-demo",
        "should_pass": raw.get("should_pass", True),
        "metrics": [
            {
                "metric": data.name,
                "score": data.score,
                "success": data.success,
                "threshold": data.threshold,
                "reason": data.reason,
            }
            for data in metric_data
        ],
    }
    (case_dir / f"demo_result_{timestamp}.json").write_text(
        json.dumps(evidence, indent=2)
    )


def _parse_args():
    """Build the CLI parser: --data for the file, --check for a dry run."""
    parser = argparse.ArgumentParser(description="Run the LLM eval suite.")
    parser.add_argument(
        "--data", type=Path, default=DATA_FILE, help="JSON test-data file"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="dry run: print the metric plan without calling a judge",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="offline demo: heuristic scores instead of a judge LLM",
    )
    return parser.parse_args()


def main() -> int:
    """Entry point: load data, optionally dry-run, else evaluate each case.

    Returns the process exit code: 0 when every case passed, 1 otherwise.
    """
    # Send log output to stdout with no timestamps so the report reads clean.
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(message)s")
    args = _parse_args()
    _load_dotenv(ROOT_DIR / ".env")
    # Pair each raw dict with its LLMTestCase so reporting can see both.
    items = [
        (raw, to_test_case(raw, index))
        for index, raw in enumerate(load_raw(args.data))
    ]
    if args.check:
        return _print_plan(items)
    all_ok = True
    if args.demo:
        # Demo mode needs no judge/API key — heuristic scores only.
        for raw, test_case in items:
            all_ok = _run_demo_case(raw, test_case) and all_ok
        return 0 if all_ok else 1
    # Resolve the judge once; all cases share it. Fails loud if no API key.
    judge = _judge()
    for raw, test_case in items:
        # "X and all_ok" keeps _run_case() being called for every case even
        # after a failure (a plain "all_ok and X" would short-circuit).
        all_ok = _run_case(raw, test_case, judge) and all_ok
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
