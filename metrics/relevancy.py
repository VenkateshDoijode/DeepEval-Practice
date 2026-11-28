"""Answer relevancy metric.

Wraps deepeval's AnswerRelevancyMetric. Under the hood the judge LLM
extracts the statements made by the answer and scores how well they
address the input question — 1.0 means every statement is on-topic.

Needs on the test case: ``input``, ``actual_output``.
"""

from deepeval.metrics import AnswerRelevancyMetric

# LLMTestCase fields this metric requires. The engine reads this to skip
# the metric on cases that can't support it.
REQUIRED_FIELDS = ("input", "actual_output")


def create_metric(*, threshold: float = 0.5, model=None) -> AnswerRelevancyMetric:
    """Build a configured AnswerRelevancyMetric.

    Args:
        threshold: pass/fail cutoff in [0, 1]; a case passes when the
            metric's score reaches it.
        model: judge model (a deepeval model instance, e.g. AnthropicModel).
            None tells deepeval to use its built-in default (OpenAI GPT).
    """
    kwargs = {"threshold": threshold}
    # Only pass model through when one was supplied — deepeval builds its
    # own default judge (and needs an API key for it) when model is None.
    if model is not None:
        kwargs["model"] = model
    return AnswerRelevancyMetric(**kwargs)
