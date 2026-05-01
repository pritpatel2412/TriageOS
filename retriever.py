"""
TriageOS — Advanced Hybrid Retriever
HyDE (Hypothetical Document Embeddings) + BM25 + FAISS Dense Retrieval +
Reciprocal Rank Fusion (RRF) + Cross-Encoder Reranking + MMR Diversity.
"""
import os
import pickle
import numpy as np
import faiss
from typing import List, Optional
from sentence_transformers import SentenceTransformer, CrossEncoder
from models import Chunk
from config import settings
from llm_client import call_llm

# ── Lazy-loaded singletons ──────────────────────────────────────────────────

_embed_model: Optional[SentenceTransformer] = None
_cross_encoder: Optional[CrossEncoder] = None
_domain_cache: dict = {}


def _get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(settings.embedding_model)
    return _embed_model


def _get_cross_encoder() -> CrossEncoder:
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = CrossEncoder(settings.cross_encoder_model)
    return _cross_encoder


def _load_domain(domain: str):
    """Load BM25 + FAISS + embeddings for a domain. Cached in module-level dict."""
    if domain in _domain_cache:
        return _domain_cache[domain]

    bm25_path = os.path.join(settings.data_dir, f"{domain}_bm25.pkl")
    faiss_path = os.path.join(settings.data_dir, f"{domain}_faiss.index")
    emb_path = os.path.join(settings.data_dir, f"{domain}_embeddings.npy")

    if not os.path.exists(bm25_path) or not os.path.exists(faiss_path):
        _domain_cache[domain] = None
        return None

    with open(bm25_path, "rb") as f:
        bm25, texts, metadatas = pickle.load(f)
    index = faiss.read_index(faiss_path)

    # Load precomputed embeddings for MMR
    doc_embeddings = None
    if os.path.exists(emb_path):
        doc_embeddings = np.load(emb_path)

    payload = {
        "bm25": bm25,
        "texts": texts,
        "metadatas": metadatas,
        "index": index,
        "doc_embeddings": doc_embeddings,
    }
    _domain_cache[domain] = payload
    return payload


def warm_up() -> dict:
    """
    Eagerly load all heavy resources into memory:
      - SentenceTransformer embedding model
      - CrossEncoder reranker model
      - BM25 + FAISS + embedding arrays for every available domain

    Call this ONCE at startup (before processing any tickets) so that the
    ~40 s model-load penalty is paid once, not per-ticket.

    Returns a dict with warm-up stats for logging.
    """
    import glob
    stats = {"embed": False, "reranker": False, "domains": []}

    # 1. Embedding model
    _get_embed_model()
    stats["embed"] = True

    # 2. Cross-encoder reranker
    if settings.reranker_enabled:
        _get_cross_encoder()
        stats["reranker"] = True

    # 3. All domain caches (discover from data_dir)
    domain_pattern = os.path.join(settings.data_dir, "*_bm25.pkl")
    for path in glob.glob(domain_pattern):
        domain_name = os.path.basename(path).replace("_bm25.pkl", "")
        result = _load_domain(domain_name)
        if result is not None:
            stats["domains"].append(domain_name)

    return stats


# ── HyDE: Hypothetical Document Embeddings ──────────────────────────────────

def _generate_hyde(query: str, domain: str) -> str:
    """
    Ask the LLM to write a hypothetical support article that would
    answer the query.  We then embed THIS instead of the raw query,
    which dramatically improves retrieval recall.
    """
    system = (
        "You are a support documentation writer. Write a short, factual "
        "support article paragraph (50-100 words) that would directly answer "
        "the following customer question. Do NOT include greetings or filler. "
        "Write ONLY the article content."
    )
    user = f"Domain: {domain}\nCustomer question: {query}"
    resp = call_llm(system, user, temperature=0.2, max_tokens=200)
    if resp.content.strip():
        return resp.content.strip()
    return query  # Fallback to original query


# ── Reciprocal Rank Fusion ──────────────────────────────────────────────────

def _rrf_fuse(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """
    Fuse multiple ranked lists using RRF.
    Each ranking is a list of doc indices sorted by score (best first).
    Returns list of (doc_idx, fused_score) sorted descending.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_idx in enumerate(ranking):
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank + 1)
    sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_docs


# ── MMR Diversity ───────────────────────────────────────────────────────────

def _mmr(query_emb, doc_embeddings, doc_indices, top_k=5, diversity=0.4):
    """Maximal Marginal Relevance for diversity."""
    if not doc_indices:
        return []

    selected = []
    remaining = list(doc_indices)

    # First: pick highest scoring
    selected.append(remaining.pop(0))

    while len(selected) < top_k and remaining:
        best_score = -float("inf")
        best_idx_pos = -1

        for pos, idx in enumerate(remaining):
            # Relevance (position-based since already scored)
            rel = 1.0 / (len(selected) + pos + 1)

            # Similarity to already selected docs
            if doc_embeddings is not None:
                sims = [
                    float(np.dot(doc_embeddings[idx], doc_embeddings[s]))
                    for s in selected
                ]
                penalty = max(sims) if sims else 0
            else:
                penalty = 0

            mmr_score = (1 - diversity) * rel - diversity * penalty
            if mmr_score > best_score:
                best_score = mmr_score
                best_idx_pos = pos

        if best_idx_pos >= 0:
            selected.append(remaining.pop(best_idx_pos))
        else:
            break

    return selected


# ── Cross-Encoder Reranking ─────────────────────────────────────────────────

def _rerank(query: str, texts: list[str], indices: list[int], top_k: int = 6) -> list[tuple[int, float]]:
    """
    Use a cross-encoder to rerank candidate documents.
    Returns list of (original_index, ce_score) sorted descending.
    """
    ce = _get_cross_encoder()
    pairs = [(query, texts[idx]) for idx in indices]
    scores = ce.predict(pairs)

    scored = list(zip(indices, scores))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


# ── Main Retrieve Function ──────────────────────────────────────────────────

def retrieve(query: str, domain: str, k: int = None) -> list[Chunk]:
    """
    Full retrieval pipeline:
    1. (Optional) HyDE query expansion
    2. BM25 sparse retrieval
    3. FAISS dense retrieval
    4. Reciprocal Rank Fusion
    5. (Optional) Cross-encoder reranking
    6. MMR diversity filter
    """
    k = k or settings.retrieval_top_k
    domains_to_search = [domain] if domain != "unknown" else ["hackerrank", "claude", "visa"]

    model = _get_embed_model()

    # ── Step 1: HyDE ────────────────────────────────────────────────────
    if settings.hyde_enabled:
        hyde_doc = _generate_hyde(query, domain)
        query_emb = model.encode([hyde_doc])[0].astype("float32")
    else:
        query_emb = model.encode([query])[0].astype("float32")

    # Normalize for cosine similarity
    norm = np.linalg.norm(query_emb)
    if norm > 0:
        query_emb = query_emb / norm

    # Also encode the original query for BM25
    original_query_emb = model.encode([query])[0].astype("float32")
    norm2 = np.linalg.norm(original_query_emb)
    if norm2 > 0:
        original_query_emb = original_query_emb / norm2

    all_candidates: list[Chunk] = []

    for d in domains_to_search:
        data = _load_domain(d)
        if data is None:
            continue

        bm25 = data["bm25"]
        texts = data["texts"]
        metadatas = data["metadatas"]
        index = data["index"]
        doc_embeddings = data["doc_embeddings"]
        n_docs = len(texts)

        if n_docs == 0:
            continue

        # ── Step 2: BM25 Ranking ────────────────────────────────────────
        tokenized_query = query.lower().split()
        bm25_scores = bm25.get_scores(tokenized_query)
        bm25_ranking = list(np.argsort(bm25_scores)[::-1])

        # ── Step 3: Dense Ranking ───────────────────────────────────────
        search_k = min(n_docs, 20)
        D, I = index.search(np.array([query_emb]), search_k)
        dense_ranking = [int(i) for i in I[0] if i != -1]

        # ── Step 4: RRF Fusion ──────────────────────────────────────────
        fused = _rrf_fuse([bm25_ranking[:20], dense_ranking], k=settings.rrf_k)
        candidate_indices = [idx for idx, _ in fused[:20]]

        # ── Step 5: Cross-Encoder Reranking ─────────────────────────────
        if settings.reranker_enabled and candidate_indices:
            reranked = _rerank(query, texts, candidate_indices, top_k=k * 2)
            final_indices = [idx for idx, _ in reranked]
        else:
            final_indices = candidate_indices[:k * 2]

        # ── Step 6: MMR Diversity ───────────────────────────────────────
        if doc_embeddings is not None and len(final_indices) > k:
            mmr_selected = _mmr(
                query_emb, doc_embeddings, final_indices,
                top_k=k, diversity=settings.mmr_diversity
            )
        else:
            mmr_selected = final_indices[:k]

        # ── Build Chunk objects ─────────────────────────────────────────
        for idx in mmr_selected:
            # Compute a final relevance score (cross-encoder if available, else hybrid)
            if settings.reranker_enabled:
                # Use position-based score from reranking
                pos = mmr_selected.index(idx)
                rel_score = max(0.0, 1.0 - pos * 0.1)
            else:
                bm25_s = float(bm25_scores[idx]) / (max(bm25_scores) + 1e-9)
                rel_score = bm25_s

            meta = metadatas[idx]
            all_candidates.append(Chunk(
                text=texts[idx],
                source_url=meta.get("source_url", ""),
                relevance_score=round(rel_score, 4),
                chunk_id=meta.get("chunk_id", f"{d}_{idx}"),
                title=meta.get("title", ""),
                section=meta.get("section", ""),
            ))

    # Sort by relevance and take top k
    all_candidates.sort(key=lambda c: c.relevance_score, reverse=True)
    return all_candidates[:k]
