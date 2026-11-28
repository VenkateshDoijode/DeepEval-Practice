"""Hallucination metric.

Wraps deepeval's HallucinationMetric. The judge LLM checks each claim in
the answer against the provided ``context`` — 1.0 means every claim is
supported, 0.0 means the answer contradicts or fabricates facts.

Note: in deepeval 4.x the score shares every metric's direction — 1.0 is
fully grounded (a pass), ``threshold`` is the MINIMUM passing score.

Needs on the test case: ``context`` (list of ground-truth strings).
"""

from deepeval.metrics import HallucinationMetric

# LLMTestCase fields this metric requires. Without context there is no
# ground truth to check claims against, so the engine skips it.
REQUIRED_FIELDS = ("context",)


def create_metric(*, threshold: float = 0.5, model=None) -> HallucinationMetric:
    """Build a configured HallucinationMetric.

    Args:
        threshold: pass/fail cutoff in [0, 1].
        model: judge model (a deepeval model instance); None uses deepeval's
            default judge.
    """
    kwargs = {"threshold": threshold}
    if model is not None:
        kwargs["model"] = model
    return HallucinationMetric(**kwargs)
