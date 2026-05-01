"""
TriageOS — Deep Multi-Level Web Crawler & Corpus Builder
Crawls support sites 2-3 levels deep, extracts articles, builds hybrid
BM25 + FAISS indices per domain.
"""
import os
import re
import pickle
import asyncio
import hashlib
from urllib.parse import urljoin, urlparse, urldefrag
import httpx
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from models import Document, Chunk
from config import settings

SOURCES = {
    "hackerrank": {
        "root": "https://support.hackerrank.com/",
        "allowed_prefixes": [
            "https://support.hackerrank.com/",
        ],
    },
    "claude": {
        "root": "https://support.claude.com/en/",
        "allowed_prefixes": [
            "https://support.claude.com/",
        ],
    },
    "visa": {
        "root": "https://www.visa.co.in/support.html",
        "allowed_prefixes": [
            "https://www.visa.co.in/",
        ],
    },
}

# ── Helpers ─────────────────────────────────────────────────────────────────

def _normalize_url(url: str) -> str:
    """Strip fragments and trailing slashes for dedup."""
    url, _ = urldefrag(url)
    return url.rstrip("/")


def _is_allowed(url: str, allowed_prefixes: list[str]) -> bool:
    """Check if URL belongs to the allowed support domain."""
    norm = _normalize_url(url)
    return any(norm.startswith(p) for p in allowed_prefixes)


def _is_useful_link(url: str) -> bool:
    """Filter out non-content links (images, JS, CSS, anchors, mailto)."""
    skip_exts = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".css", ".js",
                 ".pdf", ".zip", ".ico", ".woff", ".woff2", ".ttf"}
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    path_lower = parsed.path.lower()
    return not any(path_lower.endswith(ext) for ext in skip_exts)


# ── Fetcher ─────────────────────────────────────────────────────────────────

async def _fetch(client: httpx.AsyncClient, url: str) -> str:
    """Fetch a single page. Returns empty string on failure."""
    try:
        resp = await client.get(
            url,
            timeout=settings.crawl_timeout,
            follow_redirects=True,
            headers={
                "User-Agent": "Mozilla/5.0 (TriageOS-Bot/1.0; support-scraper)",
                "Accept": "text/html,application/xhtml+xml",
            },
        )
        resp.raise_for_status()
        ct = resp.headers.get("content-type", "")
        if "text/html" not in ct and "application/xhtml" not in ct:
            return ""
        return resp.text
    except Exception:
        return ""


# ── Extraction ──────────────────────────────────────────────────────────────

def _extract_links(html: str, base_url: str) -> list[str]:
    """Pull all <a href> links, resolved to absolute URLs."""
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith("#") or href.startswith("javascript"):
            continue
        absolute = urljoin(base_url, href)
        if _is_useful_link(absolute):
            links.append(_normalize_url(absolute))
    return links


def _extract_content(html: str, url: str) -> dict:
    """
    Extract structured content from an HTML page:
    - title, article text, section headings
    """
    soup = BeautifulSoup(html, "html.parser")

    # Remove noise
    for tag in soup(["script", "style", "nav", "footer", "header",
                     "aside", "iframe", "noscript", "svg"]):
        tag.decompose()

    # Title
    title = ""
    title_tag = soup.find("title")
    if title_tag:
        title = title_tag.get_text(strip=True)
    # Fallback to h1
    if not title:
        h1 = soup.find("h1")
        if h1:
            title = h1.get_text(strip=True)

    # Try to find article/main content area
    content_area = (
        soup.find("article") or
        soup.find("main") or
        soup.find("div", class_=re.compile(r"(article|content|body|post|entry)", re.I)) or
        soup.find("div", id=re.compile(r"(article|content|body|post|entry)", re.I)) or
        soup.body or
        soup
    )

    # Extract section-aware text
    sections = []
    current_section = title or "General"
    current_text = []

    for elem in content_area.descendants:
        if elem.name in ("h1", "h2", "h3", "h4"):
            # Save previous section
            if current_text:
                joined = " ".join(current_text).strip()
                if len(joined) > 30:
                    sections.append({"heading": current_section, "text": joined})
            current_section = elem.get_text(strip=True) or current_section
            current_text = []
        elif elem.name in ("p", "li", "td", "span", "div", "dd"):
            txt = elem.get_text(separator=" ", strip=True)
            if txt and len(txt) > 5:
                current_text.append(txt)

    # Don't forget the last section
    if current_text:
        joined = " ".join(current_text).strip()
        if len(joined) > 30:
            sections.append({"heading": current_section, "text": joined})

    # Fallback: if no structured sections, just grab all text
    if not sections:
        full_text = content_area.get_text(separator=" ", strip=True)
        if len(full_text) > 40:
            sections.append({"heading": title or "Page", "text": full_text})

    return {"title": title, "url": url, "sections": sections}


# ── Crawler ─────────────────────────────────────────────────────────────────

async def _crawl_domain(
    client: httpx.AsyncClient,
    domain: str,
    root_url: str,
    allowed_prefixes: list[str],
) -> list[Document]:
    """
    BFS crawl from root_url up to `crawl_depth` levels deep.
    Returns a list of Document objects.
    """
    visited = set()
    queue = [(root_url, 0)]  # (url, depth)
    documents = []
    max_pages = settings.crawl_max_pages

    print(f"  [{domain}] Starting crawl from {root_url} (depth={settings.crawl_depth})")

    while queue and len(visited) < max_pages:
        # Process in batches of 8 for concurrency
        batch = []
        while queue and len(batch) < 8:
            url, depth = queue.pop(0)
            norm = _normalize_url(url)
            if norm in visited:
                continue
            visited.add(norm)
            batch.append((norm, depth))

        if not batch:
            break

        # Fetch all pages in this batch concurrently
        tasks = [_fetch(client, url) for url, _ in batch]
        results = await asyncio.gather(*tasks)

        for (url, depth), html in zip(batch, results):
            if not html:
                continue

            # Extract content
            content = _extract_content(html, url)

            for section in content["sections"]:
                doc = Document(
                    page_content=section["text"],
                    metadata={
                        "source": url,
                        "domain": domain,
                        "title": content["title"],
                        "section": section["heading"],
                    }
                )
                documents.append(doc)

            # Extract links for next depth level
            if depth < settings.crawl_depth:
                links = _extract_links(html, url)
                for link in links:
                    if _normalize_url(link) not in visited and _is_allowed(link, allowed_prefixes):
                        queue.append((link, depth + 1))

        # Rate limiting — don't hammer the servers
        await asyncio.sleep(0.3)

    print(f"  [{domain}] Crawled {len(visited)} pages → {len(documents)} sections")
    return documents


async def scrape_all() -> dict[str, list[Document]]:
    """Crawl all three support domains."""
    print("🔍 Deep-crawling support sources...")
    docs_by_domain = {}

    async with httpx.AsyncClient() as client:
        for domain, cfg in SOURCES.items():
            docs = await _crawl_domain(
                client, domain, cfg["root"], cfg["allowed_prefixes"]
            )
            docs_by_domain[domain] = docs

    return docs_by_domain


# ── Corpus Build ────────────────────────────────────────────────────────────

def build():
    """Main build: scrape → chunk → BM25 + FAISS per domain."""
    os.makedirs(settings.data_dir, exist_ok=True)

    docs_by_domain = asyncio.run(scrape_all())

    # Chunking with sentence-aware splitting
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", ", ", " ", ""],
    )

    print("📦 Loading embedding model...")
    model = SentenceTransformer(settings.embedding_model)

    total_chunks = 0

    for domain, docs in docs_by_domain.items():
        if not docs:
            print(f"  ⚠️  [{domain}] No documents found — skipping")
            continue

        print(f"  ⚙️  [{domain}] Indexing {len(docs)} sections...")
        texts = []
        metadatas = []

        for doc in docs:
            chunks = splitter.split_text(doc.page_content)
            for i, chunk_text in enumerate(chunks):
                # Create a rich chunk ID
                url_hash = hashlib.md5(doc.metadata["source"].encode()).hexdigest()[:8]
                chunk_id = f"{domain}_{url_hash}_{i}"

                texts.append(chunk_text)
                metadatas.append({
                    "chunk_id": chunk_id,
                    "source_url": doc.metadata["source"],
                    "domain": domain,
                    "title": doc.metadata.get("title", ""),
                    "section": doc.metadata.get("section", ""),
                })

        if not texts:
            continue

        # ── BM25 Index ──────────────────────────────────────────────────
        tokenized = [t.lower().split() for t in texts]
        bm25 = BM25Okapi(tokenized)
        with open(os.path.join(settings.data_dir, f"{domain}_bm25.pkl"), "wb") as f:
            pickle.dump((bm25, texts, metadatas), f)

        # ── FAISS Dense Index ───────────────────────────────────────────
        embeddings = model.encode(texts, show_progress_bar=False)
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)  # Inner product (cosine sim on normalized vectors)
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings.astype("float32"))
        index.add(embeddings.astype("float32"))
        faiss.write_index(index, os.path.join(settings.data_dir, f"{domain}_faiss.index"))

        # Save raw embeddings for MMR
        np.save(os.path.join(settings.data_dir, f"{domain}_embeddings.npy"), embeddings)

        total_chunks += len(texts)
        print(f"  ✅ [{domain}] {len(texts)} chunks indexed")

    # Save a manifest for debugging
    manifest = {
        d: {"pages": len(docs), "chunks": sum(1 for m in metadatas if m.get("domain") == d)}
        for d, docs in docs_by_domain.items()
    }
    print(f"\n📊 Corpus built: {total_chunks} total chunks across {len(SOURCES)} domains")


def corpus_exists() -> bool:
    """Check if all domain indices exist."""
    if not os.path.exists(settings.data_dir):
        return False
    for domain in SOURCES:
        if not os.path.exists(os.path.join(settings.data_dir, f"{domain}_faiss.index")):
            return False
        if not os.path.exists(os.path.join(settings.data_dir, f"{domain}_bm25.pkl")):
            return False
    return True


if __name__ == "__main__":
    build()
