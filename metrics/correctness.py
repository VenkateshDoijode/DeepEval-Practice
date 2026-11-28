"""Correctness metric.

DeepEval has no built-in "correctness" metric, so we use GEval — deepeval's
generic metric that scores a test case against a free-text criterion. Here
the criterion asks the judge whether the actual output is factually
equivalent to the expected (reference) output.

Needs on the test case: ``expected_output``.
"""

from deepeval.metrics import GEval
from deepeval.test_case import SingleTurnParams

# LLMTestCase fields this metric requires. Without a reference answer there
# is nothing to be correct *against*, so the engine skips it.
REQUIRED_FIELDS = ("expected_output",)

# The instruction handed to the judge LLM. GEval turns this into a rubric
# and asks for a 0.0-1.0 score plus a reason.
_CRITERIA = (
    "Determine whether the actual output is factually correct and equivalent "
    "in meaning to the expected output. Differences in wording or extra "
    "correct detail are fine; wrong or missing key facts are not."
)


def create_metric(*, threshold: float = 0.5, model=None) -> GEval:
    """Build a configured correctness metric (GEval).

    Args:
        threshold: pass/fail cutoff in [0, 1].
        model: judge model (a deepeval model instance); None uses deepeval's
            default judge.
    """
    kwargs = {
        "name": "Correctness",
        "criteria": _CRITERIA,
        # evaluation_params tells GEval which LLMTestCase fields to feed the
        # judge — here: the question, the answer, and the reference answer.
        "evaluation_params": [
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        "threshold": threshold,
    }
    if model is not None:
        kwargs["model"] = model
    return GEval(**kwargs)
