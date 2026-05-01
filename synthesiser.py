"""
TriageOS — Citation-Enforced Synthesiser with Chain-of-Thought
Generates grounded, cited responses with structured reasoning.
"""
import json
from models import ParsedIntent, Chunk, RiskScore, OutputRow, ConfidenceResult
from config import settings
from llm_client import call_llm

# ── System Prompt ───────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are TriageOS, a deterministic support triage agent.

STRICT RULES:
1. ONLY use information from the provided [SOURCE] chunks. NEVER fabricate facts.
2. CITE your sources using [1], [2], etc. matching the SOURCE numbers provided.
3. If the corpus DOES contain enough information — even partial — ALWAYS use it to give a helpful answer.
4. Think step-by-step in the "justification" field before choosing status.
5. DEFAULT to status="replied" unless a specific escalation trigger below applies.

Return ONLY valid JSON matching this EXACT schema:
{
  "status": "replied" | "escalated",
  "product_area": "<category>",
  "response": "<user-facing answer with [1] [2] citations referencing the SOURCE numbers above>",
  "justification": "<step-by-step reasoning: what the ticket asks, what the corpus says, why you chose this status>",
  "request_type": "product_issue" | "feature_request" | "bug" | "invalid"
}

CLASSIFICATION GUIDE:
- product_issue: How-to questions, configuration help, feature usage
- feature_request: User wants something that doesn't exist yet
- bug: Something is broken, not working as expected
- invalid: Off-topic, spam, nonsensical, or out-of-scope questions

ESCALATION TRIGGERS — ONLY escalate when one of these is true:
1. Billing disputes, refunds, unexpected charges
2. Account security: hacked, locked, unauthorized access
3. Fraud or suspicious transactions
4. Legal, GDPR, or formal privacy data requests
5. The corpus sources contain ZERO relevant information to the question
6. Safety threats or harassment

IF SOURCES ARE PARTIALLY RELEVANT: Give the best answer you can with what is available,
cite the sources, and add "If this does not fully resolve your issue, our team can assist further."
Do NOT escalate just because information is incomplete.
"""

# ── Fallback (no LLM key) ──────────────────────────────────────────────────

def _deterministic_fallback(
    intent: ParsedIntent,
    chunks: list[Chunk],
    risk: RiskScore,
) -> OutputRow:
    """Generate a grounded response without LLM, using top chunks directly."""
    if not chunks:
        return OutputRow(
            status="escalated",
            product_area=intent.domain,
            response="I don't have enough information to answer this. Escalating to a specialist.",
            justification="No relevant corpus chunks found. Deterministic fallback.",
            request_type="invalid",
        )

    top = chunks[0]
    preview = top.text.strip().replace("\n", " ")
    if len(preview) > 300:
        preview = preview[:297] + "..."

    sources = list(set(c.source_url for c in chunks[:3] if c.source_url))

    return OutputRow(
        status="replied",
        product_area=intent.domain,
        response=(
            f"Based on our support documentation: {preview} "
            f"[Source: {top.source_url}]. "
            "If this does not resolve your issue, please let us know for further assistance."
        ),
        justification=(
            f"Deterministic fallback (no LLM key). "
            f"Grounded on chunk {top.chunk_id} (relevance: {top.relevance_score:.2f})."
        ),
        request_type="product_issue",
        sources=sources,
    )


# ── Main Synthesis ──────────────────────────────────────────────────────────

def synthesise(
    intent: ParsedIntent,
    chunks: list[Chunk],
    risk: RiskScore,
    confidence: ConfidenceResult = None,
) -> OutputRow:
    """
    Generate a grounded, cited response using the LLM.
    Falls back to deterministic mode if no API key is available.
    """

    # ── Force-escalation checks ─────────────────────────────────────────
    if risk.score >= settings.risk_escalation_threshold:
        return OutputRow(
            status="escalated",
            product_area=risk.risk_category or "high_risk",
            response="This ticket involves sensitive risk signals and has been escalated to a human support specialist for safe handling.",
            justification=f"Force-escalated (risk={risk.score}/10). Signals: {', '.join(risk.matched_signals)}",
            request_type="product_issue",
        )

    if not chunks:
        return OutputRow(
            status="escalated",
            product_area=intent.domain if intent.domain != "unknown" else "general",
            response="I don't have enough information in our support documentation to answer this safely. Escalating to a specialist.",
            justification="No relevant corpus chunks retrieved. Cannot generate grounded response.",
            request_type="invalid",
        )

    # ── Confidence-based escalation ─────────────────────────────────────
    if confidence and confidence.decision == "escalate":
        return OutputRow(
            status="escalated",
            product_area=intent.domain,
            response="I'm not confident enough in my answer to provide it directly. Escalating to a specialist who can help more accurately.",
            justification=f"Low confidence ({confidence.score:.0%}). {confidence.reason}",
            request_type="product_issue",
            confidence_score=confidence.score,
            confidence_breakdown=confidence.breakdown,
        )

    # ── Check for LLM availability ──────────────────────────────────────
    if not settings.nim_api_key:
        return _deterministic_fallback(intent, chunks, risk)

    # ── Build prompt with numbered sources ──────────────────────────────
    corpus_text = ""
    for idx, c in enumerate(chunks):
        title_info = f" | Title: {c.title}" if c.title else ""
        section_info = f" | Section: {c.section}" if c.section else ""
        corpus_text += (
            f"\n[SOURCE {idx+1}] (URL: {c.source_url}{title_info}{section_info})\n"
            f"{c.text}\n"
        )

    multi_intent_note = ""
    if intent.is_multi_intent:
        multi_intent_note = (
            f"\nNOTE: This ticket contains {len(intent.sub_intents)} separate requests. "
            "Address EACH one in your response.\n"
            f"Sub-intents: {[si.text for si in intent.sub_intents]}\n"
        )

    confidence_note = ""
    if confidence and confidence.decision == "low_confidence_reply":
        confidence_note = (
            "\nIMPORTANT: Confidence is moderate. Start your response with a disclaimer "
            "like 'Based on the available information...' and suggest escalation if needed.\n"
        )

    user_prompt = f"""Ticket Issue: {intent.original.issue}
Subject: {intent.original.subject}
Domain: {intent.domain} (confidence: {intent.domain_confidence:.0%})
Risk Score: {risk.score}/10
{multi_intent_note}{confidence_note}
Corpus:
{corpus_text}"""

    # ── Call LLM ────────────────────────────────────────────────────────
    resp = call_llm(SYSTEM_PROMPT, user_prompt)
    data = resp.as_json()

    if not data:
        # LLM returned non-JSON — fallback
        return _deterministic_fallback(intent, chunks, risk)

    # ── Extract source URLs from citations ──────────────────────────────
    response_text = data.get("response", "")
    cited_sources = []
    for idx, c in enumerate(chunks):
        marker = f"[{idx+1}]"
        if marker in response_text:
            cited_sources.append(c.source_url)

    # If no citations found in response, add top chunk sources anyway
    if not cited_sources:
        cited_sources = list(set(c.source_url for c in chunks[:3]))

    return OutputRow(
        status=data.get("status", "escalated"),
        product_area=data.get("product_area", intent.domain),
        response=response_text or "Escalated to specialist.",
        justification=data.get("justification", "No reasoning provided"),
        request_type=data.get("request_type", "invalid"),
        sources=list(set(cited_sources)),
        confidence_score=confidence.score if confidence else 0.0,
        confidence_breakdown=confidence.breakdown if confidence else None,
    )
