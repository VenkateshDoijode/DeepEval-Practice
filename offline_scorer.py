"""Offline heuristic scorers for --demo runs (no judge API needed).

Crude token-overlap stand-ins for the deepeval metrics: deterministic,
free, and instant — but NOT real judge scores. Every reason is prefixed
'[heuristic demo]' so demo evidence can't be mistaken for a judged run.
"""

import re

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "and", "or", "but", "with",
    "by", "from", "as", "it", "its", "this", "that", "these", "those",
    "what", "which", "who", "whom", "how", "when", "where", "why",
    "do", "does", "did", "not", "no", "yes", "i", "you", "he", "she",
    "we", "they", "me", "him", "her", "us", "them", "my", "your", "his",
    "our", "their", "can", "could", "will", "would", "shall", "should",
    "there", "here", "than", "then", "so", "such",
}

SUPPORT_THRESHOLD = 0.4


def score(metric_name: str, test_case) -> dict:
    """Return {"score": 0-1, "reason": str} for one metric on a test case."""
    if metric_name == "relevancy":
        return _score_relevancy(test_case)
    if metric_name == "correctness":
        value = _f1(
            _tokens(test_case.expected_output or ""),
            _tokens(test_case.actual_output),
        )
        return _result(value, "token F1 vs expected output")
    # hallucination checks `context`, faithfulness `retrieval_context`
    contexts = (
        test_case.context
        if metric_name == "hallucination"
        else test_case.retrieval_context
    )
    return _score_grounding(test_case, contexts)


def _score_relevancy(test_case) -> dict:
    """Fraction of the question's content words covered by the answer."""
    question_terms = set(_tokens(test_case.input))
    if not question_terms:
        return _result(0.0, "input has no content words")
    covered = question_terms & set(_tokens(test_case.actual_output))
    return _result(
        len(covered) / len(question_terms),
        f"covers {len(covered)}/{len(question_terms)} question terms",
    )


def _score_grounding(test_case, contexts) -> dict:
    """Fraction of answer sentences supported by a context sentence."""
    sentences = _sentences(test_case.actual_output)
    if not sentences:
        return _result(1.0, "empty output")
    supported = sum(1 for sentence in sentences if _supported(sentence, contexts))
    return _result(
        supported / len(sentences),
        f"{supported}/{len(sentences)} sentences supported",
    )


def _result(value: float, detail: str) -> dict:
    return {"score": value, "reason": f"[heuristic demo] {detail}"}


def _tokens(text: str) -> list:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [word for word in words if word not in STOPWORDS]


def _sentences(text: str) -> list:
    parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return [part.strip() for part in parts if part.strip()]


def _f1(reference_tokens: list, candidate_tokens: list) -> float:
    reference_set, candidate_set = set(reference_tokens), set(candidate_tokens)
    if not reference_set or not candidate_set:
        return 0.0
    overlap = reference_set & candidate_set
    if not overlap:
        return 0.0
    precision = len(overlap) / len(candidate_set)
    recall = len(overlap) / len(reference_set)
    return 2 * precision * recall / (precision + recall)


def _supported(sentence: str, contexts) -> bool:
    sentence_tokens = _tokens(sentence)
    if not sentence_tokens:
        return True
    for context_text in contexts:
        for context_sentence in _sentences(context_text) or [context_text]:
            if _f1(_tokens(context_sentence), sentence_tokens) >= SUPPORT_THRESHOLD:
                return True
    return False
