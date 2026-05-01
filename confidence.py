"""
TriageOS — Confidence Calibration Engine
Computes a multi-signal confidence score that determines reply vs. escalate.
"""
import numpy as np
from typing import List, Optional
from models import Chunk, ConfidenceBreakdown, ConfidenceResult
from config import settings


def _retrieval_confidence(chunks: List[Chunk]) -> float:
    """Average relevance score of retrieved chunks, normalized to 0–1."""
    if not chunks:
        return 0.0
    scores = [c.relevance_score for c in chunks]
    avg = float(np.mean(scores))
    return min(max(avg, 0.0), 1.0)


def _coverage_confidence(query: str, chunks: List[Chunk]) -> float:
    """
    What fraction of the query's meaningful tokens appear in at least one
    retrieved chunk?  Higher coverage → higher confidence the corpus
    actually addresses the question.
    """
    stop_words = {
        "i", "me", "my", "the", "a", "an", "is", "are", "was", "were",
        "be", "been", "being", "have", "has", "had", "do", "does", "did",
        "will", "would", "shall", "should", "may", "might", "can", "could",
        "to", "of", "in", "for", "on", "with", "at", "by", "from", "as",
        "into", "through", "during", "before", "after", "above", "below",
        "and", "but", "or", "nor", "not", "so", "yet", "if", "then",
        "that", "this", "it", "its", "what", "which", "who", "whom",
        "how", "when", "where", "why", "all", "each", "every", "both",
        "few", "more", "most", "other", "some", "such", "no", "only",
        "own", "same", "than", "too", "very", "just", "because",
        "please", "help", "need", "want", "get", "hi", "hello", "thanks",
    }
    query_tokens = set(query.lower().split()) - stop_words
    if not query_tokens:
        return 0.5  # Neutral

    corpus_text = " ".join(c.text.lower() for c in chunks)
    covered = sum(1 for t in query_tokens if t in corpus_text)
    return covered / len(query_tokens)


def _score_gap(chunks: List[Chunk]) -> float:
    """
    If the top chunk score is much higher than the rest, we're more
    confident (single strong match).  If scores are clustered low,
    confidence drops.
    """
    if len(chunks) < 2:
        return 0.5
    top = chunks[0].relevance_score
    second = chunks[1].relevance_score
    gap = top - second
    # Normalize gap: large gap = confident, tiny gap = uncertain
    return min(gap * 2.0, 1.0)


def calibrate(
    query: str,
    chunks: List[Chunk],
    risk_score: int = 0,
    grounding_ratio: float = 1.0,
) -> ConfidenceResult:
    """
    Compute a composite confidence score from multiple signals.
    Returns a ConfidenceResult with the decision (reply / escalate / low_confidence_reply).
    """
    ret_conf = _retrieval_confidence(chunks)
    cov_conf = _coverage_confidence(query, chunks)
    gap_conf = _score_gap(chunks)

    # Grounding confidence comes from the grounding verifier
    grounding_conf = grounding_ratio

    # Weighted composite
    composite = (
        0.30 * ret_conf +
        0.25 * cov_conf +
        0.15 * gap_conf +
        0.30 * grounding_conf
    )

    # Risk penalty: high risk pushes confidence down
    if risk_score >= 5:
        composite *= 0.7
    elif risk_score >= 3:
        composite *= 0.85

    composite = min(max(composite, 0.0), 1.0)

    breakdown = ConfidenceBreakdown(
        retrieval_confidence=round(ret_conf, 3),
        coverage_confidence=round(cov_conf, 3),
        grounding_confidence=round(grounding_conf, 3),
        composite_score=round(composite, 3),
    )

    # Decision thresholds
    if composite >= settings.confidence_threshold_reply:
        decision = "reply"
        reason = "High confidence — grounded corpus match"
    elif composite >= settings.confidence_threshold_escalate:
        decision = "low_confidence_reply"
        reason = f"Moderate confidence ({composite:.0%}) — replying with disclaimer"
    else:
        decision = "escalate"
        reason = f"Low confidence ({composite:.0%}) — insufficient corpus coverage"

    return ConfidenceResult(
        score=round(composite, 3),
        breakdown=breakdown,
        decision=decision,
        reason=reason,
    )
