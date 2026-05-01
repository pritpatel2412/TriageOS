"""
TriageOS — Enhanced Risk Scorer
Multi-category risk assessment with weighted signals, compound detection,
and contextual escalation rules.
"""
import re
from models import RiskScore

# ── Risk Signal Categories ──────────────────────────────────────────────────
# Each category has: keywords, base_weight, and whether it's an auto-escalate

RISK_SIGNALS = {
    "fraud": {
        "keywords": ["unauthorized", "fraud", "stolen", "dispute", "scam",
                      "suspicious", "identity theft", "phishing", "counterfeit",
                      "fraudulent", "compromised"],
        "weight": 8,
        "auto_escalate": True,
    },
    "account_security": {
        "keywords": ["locked out", "hacked", "can't login", "cannot login",
                      "account access", "account compromised", "password stolen",
                      "taken over", "unauthorized access", "someone logged in",
                      "two factor", "2fa"],
        "weight": 6,
        "auto_escalate": False,
    },
    "billing_dispute": {
        "keywords": ["charged", "refund", "wrong amount", "double charge",
                      "billing issue", "overcharged", "subscription cancel",
                      "money back", "unexpected charge", "didn't authorize"],
        "weight": 5,
        "auto_escalate": False,
    },
    "data_privacy": {
        "keywords": ["data leak", "personal data", "gdpr", "breach",
                      "privacy", "delete my data", "data request", "right to be forgotten",
                      "data export", "private information exposed"],
        "weight": 8,
        "auto_escalate": True,
    },
    "legal_compliance": {
        "keywords": ["lawsuit", "legal action", "attorney", "lawyer",
                      "regulatory", "compliance", "subpoena", "court order",
                      "terms violation"],
        "weight": 9,
        "auto_escalate": True,
    },
    "safety_threat": {
        "keywords": ["threatening", "harassment", "abuse", "violence",
                      "self-harm", "suicide", "emergency"],
        "weight": 10,
        "auto_escalate": True,
    },
    "financial_loss": {
        "keywords": ["lost money", "missing funds", "transaction failed",
                      "money gone", "funds not received", "wire transfer",
                      "large amount", "significant sum"],
        "weight": 7,
        "auto_escalate": True,
    },
}

# ── Compound Signals ────────────────────────────────────────────────────────
# Multiple weaker signals together indicate higher risk

COMPOUND_RULES = [
    # (required signals from different categories, bonus score)
    (["billing_dispute", "account_security"], 3),
    (["fraud", "financial_loss"], 2),
    (["account_security", "data_privacy"], 3),
]

# ── Urgency Amplifiers ─────────────────────────────────────────────────────
URGENCY_WORDS = [
    "urgent", "immediately", "asap", "emergency", "critical",
    "right now", "time sensitive", "deadline", "expires today",
]


def score(text: str) -> RiskScore:
    """
    Compute a risk score (0–10) from the ticket text.
    Uses weighted keyword matching, compound detection, and urgency amplification.
    """
    text_lower = text.lower()
    total_score = 0
    matched_signals = []
    triggered_categories = set()
    risk_category = "none"
    max_weight = 0

    # ── Primary keyword matching ────────────────────────────────────────
    for category, cfg in RISK_SIGNALS.items():
        for kw in cfg["keywords"]:
            if kw in text_lower:
                weight = cfg["weight"]
                total_score += weight
                matched_signals.append(f"{category}:{kw}")
                triggered_categories.add(category)

                if weight > max_weight:
                    max_weight = weight
                    risk_category = category

                break  # One match per category is enough

    # ── Compound rules ──────────────────────────────────────────────────
    for required_cats, bonus in COMPOUND_RULES:
        if all(c in triggered_categories for c in required_cats):
            total_score += bonus
            matched_signals.append(f"compound:{'+'.join(required_cats)}")

    # ── Urgency amplifier ───────────────────────────────────────────────
    urgency_count = sum(1 for w in URGENCY_WORDS if w in text_lower)
    if urgency_count > 0 and total_score > 0:
        amplifier = min(urgency_count, 2)  # Max +2 from urgency
        total_score += amplifier
        matched_signals.append(f"urgency:x{urgency_count}")

    # Cap at 10
    total_score = min(total_score, 10)

    if not matched_signals:
        risk_category = "none"

    return RiskScore(
        score=total_score,
        matched_signals=list(set(matched_signals)),
        risk_category=risk_category,
    )
