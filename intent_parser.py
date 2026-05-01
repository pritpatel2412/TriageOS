"""
TriageOS — LLM-Powered Intent Parser
Decomposes multi-intent tickets, infers domain with confidence scoring,
and handles ambiguous / cross-domain cases.
"""
import re
from typing import List
from models import TicketRow, ParsedIntent, SubIntent
from llm_client import call_llm

# ── Domain Keywords (expanded) ──────────────────────────────────────────────

DOMAIN_KEYWORDS = {
    "hackerrank": {
        "strong": ["hackerrank", "hacker rank", "codepair", "codescreen"],
        "medium": ["test", "coding challenge", "assessment", "proctoring",
                    "score", "plagiarism", "candidate", "invite", "codingtest",
                    "test link", "test report", "test variant", "coding test",
                    "test invitation", "mcq", "subjective question"],
        "weak":   ["developer", "interview", "screening", "recruitment"],
    },
    "claude": {
        "strong": ["claude", "anthropic", "claude.ai"],
        "medium": ["conversation", "artifact", "subscription", "pro plan",
                    "claude pro", "sonnet", "opus", "haiku", "prompt",
                    "message limit", "context window", "api key"],
        "weak":   ["ai assistant", "chatbot", "ai model"],
    },
    "visa": {
        "strong": ["visa", "visa card", "visa.co"],
        "medium": ["card", "transaction", "payment", "chargeback", "merchant",
                    "cvv", "credit card", "debit card", "atm", "declined",
                    "traveller", "cheque", "stolen card", "lost card",
                    "contactless", "tap to pay", "visa direct"],
        "weak":   ["bank", "purchase", "refund", "fraud"],
    },
}


def _infer_domain(text: str, company: str = "") -> tuple[str, float]:
    """
    Infer domain from text + company field.
    Returns (domain, confidence) where confidence is 0.0–1.0.
    """
    # If company is explicitly provided and valid, use it with high confidence
    comp = company.strip().lower()
    if comp and comp not in ("none", "nan", "", "unknown"):
        for domain in DOMAIN_KEYWORDS:
            if domain in comp:
                return domain, 0.95
        # Company given but doesn't match known domains
        # Still try text-based inference

    text_lower = text.lower()
    scores = {}

    for domain, keyword_groups in DOMAIN_KEYWORDS.items():
        score = 0.0
        for kw in keyword_groups.get("strong", []):
            if kw in text_lower:
                score += 3.0
        for kw in keyword_groups.get("medium", []):
            if kw in text_lower:
                score += 1.5
        for kw in keyword_groups.get("weak", []):
            if kw in text_lower:
                score += 0.5
        scores[domain] = score

    best = max(scores, key=scores.get)
    best_score = scores[best]

    if best_score == 0:
        return "unknown", 0.0

    # Confidence = how much the best outweighs the rest
    total = sum(scores.values())
    confidence = best_score / total if total > 0 else 0.0
    return best, min(confidence, 1.0)


def _split_intents_heuristic(text: str) -> List[str]:
    """
    Split multi-intent tickets using heuristic sentence boundaries.
    Handles numbered lists, question marks, and conjunctions.
    """
    # Split on numbered lists
    parts = re.split(r'\n\s*\d+[\.\)]\s*', text)
    if len(parts) > 1:
        return [p.strip() for p in parts if p.strip() and len(p.strip()) > 10]

    # Split on clear sentence boundaries with intent signals
    intent_splits = re.split(
        r'(?<=[.!?])\s+(?:also|additionally|furthermore|besides|and also|separately|another thing)\s+',
        text, flags=re.IGNORECASE
    )
    if len(intent_splits) > 1:
        return [s.strip() for s in intent_splits if s.strip()]

    # Split on double newlines
    parts = [s.strip() for s in text.split("\n\n") if s.strip() and len(s.strip()) > 15]
    if len(parts) > 1:
        return parts

    # Single intent
    return [text.strip()]


def _decompose_with_llm(text: str) -> List[SubIntent]:
    """
    Use LLM to decompose a multi-intent ticket into structured sub-intents.
    Falls back to heuristic if LLM is unavailable.
    """
    system = """You are an intent decomposition engine. Given a support ticket, 
extract each distinct request/question as a separate intent.
Return ONLY a JSON array of objects, each with:
- "text": the extracted intent text
- "category": one of [account_access, billing, technical, feature_request, general, security]
Example: [{"text": "I can't log in", "category": "account_access"}, {"text": "I was double charged", "category": "billing"}]
If there's only one intent, still return a single-element array."""

    resp = call_llm(system, f"Ticket: {text}", temperature=0.0, max_tokens=500)
    data = resp.as_json()

    if data and isinstance(data, list):
        sub_intents = []
        for item in data:
            if isinstance(item, dict) and "text" in item:
                sub_intents.append(SubIntent(
                    text=item["text"],
                    category=item.get("category", "general"),
                ))
        if sub_intents:
            return sub_intents

    # Fallback to heuristic
    parts = _split_intents_heuristic(text)
    return [SubIntent(text=p, category="general") for p in parts]


def parse(row: TicketRow) -> ParsedIntent:
    """
    Main entry: infer domain, decompose intents, classify.
    """
    domain, confidence = _infer_domain(row.issue, row.company)

    # Also check subject for domain hints
    if domain == "unknown" and row.subject:
        alt_domain, alt_conf = _infer_domain(row.subject, "")
        if alt_conf > 0.3:
            domain, confidence = alt_domain, alt_conf * 0.8

    # Decompose intents
    sub_intents = _decompose_with_llm(row.issue)
    is_multi = len(sub_intents) > 1

    # Extract flat intent list for backward compatibility
    intents = [si.text for si in sub_intents]

    return ParsedIntent(
        domain=domain,
        intents=intents,
        sub_intents=sub_intents,
        original=row,
        domain_confidence=round(confidence, 3),
        is_multi_intent=is_multi,
    )
