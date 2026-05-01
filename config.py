"""
TriageOS — Configuration
Central settings for all pipeline components.
"""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── LLM (NVIDIA NIM) ────────────────────────────────────────────────────
    nim_api_key: str = ""
    nim_base_url: str = "https://integrate.api.nvidia.com/v1"
    nim_model: str = "meta/llama-3.1-70b-instruct"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1024
    llm_timeout: float = 60.0

    # ── Embeddings ──────────────────────────────────────────────────────────
    embedding_model: str = "all-MiniLM-L6-v2"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ── Corpus ──────────────────────────────────────────────────────────────
    data_dir: str = "./data"
    crawl_depth: int = 2          # How many link-levels deep to crawl
    crawl_max_pages: int = 60     # Max pages per domain
    crawl_timeout: float = 12.0   # Per-page timeout
    chunk_size: int = 400
    chunk_overlap: int = 60

    # ── Retrieval ───────────────────────────────────────────────────────────
    retrieval_top_k: int = 6
    hyde_enabled: bool = True
    reranker_enabled: bool = True
    mmr_diversity: float = 0.4
    rrf_k: int = 60               # RRF constant

    # ── Confidence ──────────────────────────────────────────────────────────
    confidence_threshold_reply: float = 0.40   # Above → reply
    confidence_threshold_escalate: float = 0.30  # Below → escalate
    # Between the two → low-confidence reply with disclaimer

    # ── Risk ────────────────────────────────────────────────────────────────
    risk_escalation_threshold: int = 7

    # ── Safety ──────────────────────────────────────────────────────────────
    safety_semantic_threshold: float = 0.78  # Cosine sim to known attacks

    # ── Tracing ─────────────────────────────────────────────────────────────
    trace_dir: str = "./traces"
    trace_enabled: bool = True

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
