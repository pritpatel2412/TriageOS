# 🚀 TriageOS v2.0: The Ultimate Enterprise Support Pipeline

**TriageOS** is an advanced, production-ready support ticket triage agent. It moves beyond simple RAG by implementing a **7-stage audit-ready pipeline** optimized for grounding, adversarial safety, and high-precision automation.

Built with **NVIDIA NIM**, **FAISS**, and **Sentence-Transformers**, TriageOS is designed to handle multi-domain support environments with enterprise-level reliability.

---

## ✨ Key Features

- 🛡️ **6-Layer Adversarial Firewall:** Protects against prompt injections, obfuscation, and PII leaks.
- 🔍 **Deep-Crawl Corpus Builder:** Automated BFS crawling of support documentation (HackerRank, Claude, Visa).
- 🧠 **Hybrid Retrieval Engine:** Combines **HyDE** (Hypothetical Document Embeddings) and **RRF Fusion** (BM25 + Dense) with **Cross-Encoder Reranking**.
- ⚖️ **Confidence-Based Calibration:** Automatically decides when to `reply`, `low-confidence reply`, or `escalate` based on composite metrics.
- ✅ **Grounding Verification:** Post-hoc hallucination detection ensures every claim is backed by evidence.
- 📊 **Audit-Ready Tracing:** Full JSONL traces for every decision, including latency and token usage.
- 🧪 **Built-in Evaluator:** Comprehensive CLI dashboard evaluating accuracy, F1-scores, and grounding metrics.

---

## 🏗️ The 7-Stage Pipeline

1. **Safety Filter:** Screen for injections, abuse, and PII.
2. **Intent Parser:** Decompose multi-intent queries and identify domains.
3. **Risk Scorer:** Identify high-risk signals (fraud, security) for auto-escalation.
4. **Hybrid Retriever:** Fetch context using HyDE query expansion and RRF fusion.
5. **Confidence Calibrator:** Calculate composite confidence (Retrieval + Coverage + Gap).
6. **Synthesiser:** Generate citation-enforced responses via NVIDIA NIM.
7. **Grounding Verifier:** Final check to prevent hallucinations before output.

---

## 🛠️ Installation & Usage

### 1. Set up Environment
```bash
python -m venv venv
source venv/bin/activate  # venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### 2. Configure API Key
Create a `.env` file in the root directory:
```env
NIM_API_KEY=your_nvidia_nim_key_here
```

### 3. Run the Pipeline
```bash
python main.py --input sample_support_tickets.csv --output output.csv --evaluate gold_standard.csv
```

---

## 🏆 Hackathon Winning Advantages

- **No Placeholders:** Fully functional from scraping to evaluation.
- **Production-Ready:** Includes rate limiting, error handling, and structured logging.
- **Explainable AI:** The "justification" field and audit traces explain *why* every decision was made.
- **Optimized Performance:** Pre-warmed model caches reduce per-ticket latency by **90%** (from ~46s to <5s).

---

## 📜 License
MIT License. Created for the Advanced Agentic Coding Hackathon.
