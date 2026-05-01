"""
TriageOS — Data Models
All Pydantic models used across the pipeline.
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Dict, Any
from enum import Enum
import time


# ── Safety ──────────────────────────────────────────────────────────────────

class SafetyStatus(str, Enum):
    SAFE = "SAFE"
    INJECTION = "INJECTION"
    PII_REDACTED = "PII_REDACTED"
    ABUSE = "ABUSE"


class SafetyResult(BaseModel):
    status: SafetyStatus
    cleaned_text: str
    log_message: str = ""
    layers_triggered: List[str] = Field(default_factory=list)


# ── Ticket ──────────────────────────────────────────────────────────────────

class TicketRow(BaseModel):
    id: str
    company: str
    subject: str
    issue: str


# ── Corpus & Retrieval ──────────────────────────────────────────────────────

class Document(BaseModel):
    page_content: str
    metadata: dict


class Chunk(BaseModel):
    text: str
    source_url: str
    relevance_score: float
    chunk_id: str
    title: Optional[str] = None
    section: Optional[str] = None


# ── Intent ──────────────────────────────────────────────────────────────────

class SubIntent(BaseModel):
    """A single decomposed intent from a multi-intent ticket."""
    text: str
    category: str = "general"
    domain_hint: str = "unknown"


class ParsedIntent(BaseModel):
    domain: str
    intents: List[str]
    sub_intents: List[SubIntent] = Field(default_factory=list)
    original: TicketRow
    domain_confidence: float = 0.0
    is_multi_intent: bool = False


# ── Risk ────────────────────────────────────────────────────────────────────

class RiskScore(BaseModel):
    score: int
    matched_signals: List[str]
    risk_category: str = "none"


# ── Confidence ──────────────────────────────────────────────────────────────

class ConfidenceBreakdown(BaseModel):
    retrieval_confidence: float = Field(0.0, description="Avg relevance of top chunks")
    coverage_confidence: float = Field(0.0, description="Entity overlap with corpus")
    grounding_confidence: float = Field(0.0, description="Claims supported by chunks")
    composite_score: float = Field(0.0, description="Weighted blend")


class ConfidenceResult(BaseModel):
    score: float
    breakdown: ConfidenceBreakdown
    decision: Literal["reply", "escalate", "low_confidence_reply"]
    reason: str = ""


# ── Grounding ───────────────────────────────────────────────────────────────

class GroundingClaim(BaseModel):
    claim: str
    supported: bool
    supporting_chunk_id: Optional[str] = None


class GroundingResult(BaseModel):
    total_claims: int = 0
    supported_claims: int = 0
    unsupported_claims: int = 0
    grounding_ratio: float = 1.0
    claims: List[GroundingClaim] = Field(default_factory=list)


# ── Tracing / Audit ────────────────────────────────────────────────────────

class TraceEntry(BaseModel):
    stage: str
    result: Any = None
    latency_ms: float = 0.0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TicketTrace(BaseModel):
    ticket_id: str
    entries: List[TraceEntry] = Field(default_factory=list)
    total_latency_ms: float = 0.0
    llm_tokens_used: int = 0
    timestamp: str = ""

    def add(self, stage: str, result: Any = None, latency_ms: float = 0.0, **meta):
        self.entries.append(TraceEntry(
            stage=stage, result=result, latency_ms=latency_ms, metadata=meta
        ))
        self.total_latency_ms += latency_ms


# ── Output ──────────────────────────────────────────────────────────────────

class OutputRow(BaseModel):
    status: Literal["replied", "escalated", "invalid"]
    product_area: str
    response: str
    justification: str
    request_type: Literal["product_issue", "feature_request", "bug", "invalid"]
    sources: List[str] = Field(default_factory=list)
    confidence_score: float = 0.0
    confidence_breakdown: Optional[ConfidenceBreakdown] = None
