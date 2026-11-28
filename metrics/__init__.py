"""Metric wrappers around the deepeval library.

Each module exposes ``create_metric(threshold=..., model=...)`` plus a
``REQUIRED_FIELDS`` tuple naming the LLMTestCase fields it needs.
"""

from metrics import correctness, faithfulness, hallucination, relevancy

__all__ = ["relevancy", "hallucination", "correctness", "faithfulness"]
