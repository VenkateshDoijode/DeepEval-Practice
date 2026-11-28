"""Faithfulness metric.

Wraps deepeval's FaithfulnessMetric. The judge LLM breaks the answer into
individual claims and scores the fraction entailed (supported) by the
``retrieval_context`` documents — the same check RAG systems use to make
sure the answer only says what the retrieved docs support.

Needs on the test case: ``retrieval_context`` (list of retrieved docs).
"""

from deepeval.metrics import FaithfulnessMetric

# LLMTestCase fields this metric requires. HallucinationMetric looks at
# `context` (the ground truth); faithfulness looks at `retrieval_context`
# (what the retriever actually returned) — they answer different questions.
REQUIRED_FIELDS = ("retrieval_context",)


def create_metric(*, threshold: float = 0.5, model=None) -> FaithfulnessMetric:
    """Build a configured FaithfulnessMetric.

    Args:
        threshold: pass/fail cutoff in [0, 1].
        model: judge model (a deepeval model instance); None uses deepeval's
            default judge.
    """
    kwargs = {"threshold": threshold}
    if model is not None:
        kwargs["model"] = model
    return FaithfulnessMetric(**kwargs)
