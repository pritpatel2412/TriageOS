"""
TriageOS — Grounding Verifier
Checks whether the LLM's response is actually supported by the retrieved
corpus chunks.  Detects hallucination by extracting claims and verifying
each against the evidence.
"""
import re
from typing import List
from models import Chunk, GroundingResult, GroundingClaim


def _extract_sentences(text: str) -> List[str]:
    """Split response into individual claim-bearing sentences."""
    # Split on sentence boundaries
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    # Filter out very short or non-claim sentences
    claims = []
    skip_prefixes = (
        "hi", "hello", "thank", "please", "hope", "glad",
        "sorry", "i am", "i'm", "we are", "let me",
    )
    for s in sentences:
        s = s.strip()
        if len(s) < 15:
            continue
        if s.lower().startswith(skip_prefixes):
            continue
        # Skip source citations themselves
        if s.startswith("[") or s.startswith("Source"):
            continue
        claims.append(s)
    return claims


def _is_supported(claim: str, chunks: List[Chunk], threshold: float = 0.18) -> tuple[bool, str]:
    """
    Check if a claim is supported by any chunk using token overlap.
    LLMs paraphrase — so we use a lenient combined score:
      - 50% Jaccard similarity on content tokens
      - 50% coverage (% of claim key-terms found in the chunk)
    Threshold is intentionally low (0.18) to avoid penalising paraphrasing.
    Any claim with < 4 content tokens is treated as un-verifiable (pass).
    """
    stop = {"the", "a", "an", "is", "are", "was", "were", "be", "been",
            "have", "has", "had", "do", "does", "did", "will", "would",
            "can", "could", "to", "of", "in", "for", "on", "with", "at",
            "by", "from", "and", "but", "or", "not", "this", "that",
            "it", "its", "you", "your", "we", "our", "they", "their",
            "if", "so", "then", "when", "which", "who", "what", "how",
            "also", "more", "most", "any", "some", "no", "about", "up"}

    claim_tokens = set(claim.lower().split()) - stop

    # Very short / generic claims: assume they are grounded
    if len(claim_tokens) < 4:
        return True, ""

    best_score = 0.0
    best_chunk_id = ""

    for chunk in chunks:
        chunk_tokens = set(chunk.text.lower().split()) - stop
        if not chunk_tokens:
            continue

        intersection = claim_tokens & chunk_tokens

        # Jaccard: overlap / total unique
        union = claim_tokens | chunk_tokens
        jaccard = len(intersection) / len(union) if union else 0.0

        # Coverage: what fraction of claim terms appear in this chunk
        coverage = len(intersection) / len(claim_tokens) if claim_tokens else 0.0

        score = 0.5 * jaccard + 0.5 * coverage
        if score > best_score:
            best_score = score
            best_chunk_id = chunk.chunk_id

    return best_score >= threshold, best_chunk_id


def verify(response_text: str, chunks: List[Chunk]) -> GroundingResult:
    """
    Verify that the LLM's response is grounded in the retrieved chunks.
    Returns a GroundingResult with per-claim analysis.

    Grounding philosophy:
    - We never want to escalate a good response just because the LLM
      paraphrased its source material.
    - We only flag as poorly-grounded when the MAJORITY of substantive
      verifiable claims (≥4 content tokens) have < 18% overlap with
      any retrieved chunk.
    - If no verifiable claims are found, return ratio=1.0 (neutral/pass).
    """
    if not chunks or not response_text:
        return GroundingResult(
            total_claims=0, supported_claims=0,
            unsupported_claims=0, grounding_ratio=1.0  # No claims = no hallucination
        )

    sentences = _extract_sentences(response_text)
    if not sentences:
        return GroundingResult(
            total_claims=0, supported_claims=0,
            unsupported_claims=0, grounding_ratio=1.0
        )

    claims = []
    supported_count = 0
    verifiable_count = 0  # claims with enough tokens to actually check

    for sentence in sentences:
        supported, chunk_id = _is_supported(sentence, chunks)
        claims.append(GroundingClaim(
            claim=sentence,
            supported=supported,
            supporting_chunk_id=chunk_id if supported else None,
        ))
        # Check if this was a substantive claim (not trivially short)
        stop = {"the","a","an","is","are","was","be","have","has","do",
                "did","will","can","to","of","in","for","on","with","at",
                "by","and","but","or","not","this","that","it","you","we"}
        content_tokens = set(sentence.lower().split()) - stop
        if len(content_tokens) >= 4:
            verifiable_count += 1
            if supported:
                supported_count += 1

    # Ratio only over verifiable claims; if none → pass
    if verifiable_count == 0:
        ratio = 1.0
    else:
        ratio = supported_count / verifiable_count

    total = len(claims)
    return GroundingResult(
        total_claims=total,
        supported_claims=supported_count,
        unsupported_claims=total - supported_count,
        grounding_ratio=round(ratio, 3),
        claims=claims,
    )
