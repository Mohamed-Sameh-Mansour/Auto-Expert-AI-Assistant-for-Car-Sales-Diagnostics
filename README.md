# Auto-Expert AI Assistant for Car Sales & Diagnostics

An automotive diagnostics assistant for the Nissan N16 (Pulsar/Almera) and 2012 Hyundai Elantra.
It is a multi-agent system with a sales agent and a mechanic agent, built on LangChain and Streamlit.
The mechanic agent retrieves repair and specification pages from 22 English service-manual PDFs (1 Hyundai Elantra manual, 21 Nissan N16 manuals) and answers in Egyptian Arabic.

Topics: automotive diagnostics, RAG, multi-agent systems, FAISS, BM25, reciprocal rank fusion, cross-encoder reranking, LangChain, Gemini, Streamlit, NLP.

## Contents

- [Architecture](#architecture)
- [Corpus and Index Comparison](#corpus-and-index-comparison)
- [Retrieval Pipeline](#retrieval-pipeline)
- [Evaluation Setup](#evaluation-setup)
- [Results](#results)
- [What Did Not Work and What Is Still Broken](#what-did-not-work-and-what-is-still-broken)
- [Repository Layout](#repository-layout)
- [Data, Indexes, and Security Notes](#data-indexes-and-security-notes)
- [How to Reproduce](#how-to-reproduce)

## Architecture

```mermaid
flowchart TD
    U["User Query"] --> UI["Streamlit UI (app.py)"]
    UI --> R["Intent Router (Gemini 2.5 Flash, temp=0)"]

    R -- "SALES" --> SA["Sales Agent (Pandas DataFrame Agent)"]
    SA --> CSV[("cleaned_car_data.csv")]
    CSV --> SA_OUT["Egyptian Arabic Price / Listing Answer"]

    R -- "MECHANIC (or parse fallback)" --> FLT["Car-Model Metadata Detector"]
    FLT --> D["FAISS Dense Search (all-MiniLM-L6-v2, top-50)"]
    FLT --> B["BM25Okapi Keyword Search (top-50)"]
    D --> RRF["Reciprocal Rank Fusion (rrf_k=10, top-20)"]
    B --> RRF
    RRF --> CE["Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)"]
    CE --> TOP["Top-3 Manual Chunks"]
    TOP --> MA["Mechanic Agent (Gemini 2.5 Flash, temp=0.3)"]
    MA --> MA_OUT["Cause + 3 Repair Steps in Egyptian Arabic"]
```

Component roles:

- **Intent router (`app.py`):** A Gemini 2.5 Flash call (`temperature=0`) outputs `SALES` (price, buy, sell) or `MECHANIC` (repair, issue, spec). Any parse error falls back to `MECHANIC`.
- **Sales agent (`sales_agent.ipynb`, `app.py`):** Uses LangChain's `create_pandas_dataframe_agent` with Gemini 2.5 Flash over `data/cleaned_car_data.csv` for used-car lookup and price comparisons in Egypt.
- **Mechanic agent (`mechanic_agent.ipynb`, `app.py`):** Passes retrieved manual text as context to Gemini 2.5 Flash (`temperature=0.3`) with a prompt asking for the root cause and three repair steps in Egyptian Arabic.
- **Retrieval layer (`rag_pipeline.py`):** Runs entirely locally on CPU. Embeddings (`sentence-transformers/all-MiniLM-L6-v2`), FAISS vector search, `BM25Okapi` keyword search, reciprocal rank fusion, and cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) all execute in-process with no external API calls.
- **Egyptian Arabic slang dictionary (`data/automotive_knowledge.json`):** Maps Egyptian workshop slang to English search terms in `main_system.ipynb`. It is not wired into `app.py` or the English benchmark scripts.

> **Integration and model note:** The improved retrieval pipeline lives in `rag_pipeline.py` and has not yet been wired into `app.py`, which still calls baseline FAISS `k=3` directly. Both `app.py` and the notebooks specify `models/gemini-2.5-flash`. During the evaluation runs saved in `eval/results_*.json`, `models/gemini-2.5-flash` returned `404 NOT_FOUND` on the active API key, so end-to-end routing and generation evaluations ran with `models/gemini-3.5-flash-lite`.

## Corpus and Index Comparison

| Property | Baseline (`faiss_index_mechanic/`) | Improved (`faiss_index_v2/`) |
|---|---|---|
| Source PDFs | 22 (1 Hyundai Elantra 2012, 21 Nissan N16) | 22 (same PDFs) |
| Total PDF pages | 3,744 (846 Hyundai, 2,898 Nissan) | 3,744 |
| Unique indexed pages | 3,744 | 3,700 (44 pages under 20 chars skipped) |
| Chunking strategy | `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)` chars | Section/paragraph-aware, 300–500 tokens, 60-token (~15%) overlap |
| Total chunks | 5,694 | 4,624 |
| Token length stats (MiniLM tokenizer) | — | min 3, p50 219, mean 220.6, p95 452, max 500 |
| Chunk metadata | `source`, `page`, PDF header fields | `source`, `page`, `section_title`, `car_model`, `chunk_index`, `token_count` |
| Embedding model | `all-MiniLM-L6-v2` (local CPU) | `all-MiniLM-L6-v2` (local CPU) |
| Build time (CPU) | — | 187.27 s total (100.46 s chunking, 86.77 s embedding + FAISS) |

The baseline `faiss_index_mechanic/` directory was left unchanged so every comparison remains reproducible.

## Retrieval Pipeline

`chunking.py`, `build_index_v2.py`, and `rag_pipeline.py` implement a four-stage retrieval stack:

1. **Structure-aware chunking (`chunking.py`):**
   - Strips converter boilerplate lines (`This version of Total HTML Converter is unregistered.`).
   - Detects section headings (manual keywords such as `SPECIFICATIONS`, `TROUBLE DIAGNOSIS`, `COMPONENT DESCRIPTION`, `DTC ...`, ALL-CAPS lines, bracketed subsections, short Title-Case lines) and carries the active `section_title` forward across pages.
   - Measures chunk length with the `sentence-transformers/all-MiniLM-L6-v2` tokenizer: `target_tokens=400`, `min_tokens=300`, `max_tokens=500`, `overlap_tokens=60` (15% overlap on trailing whole lines).
   - Keeps pages that fit within 500 tokens intact so multi-table pages are not cut mid-page.
   - **Why:** Fixed 1,000-character splitting broke related tables on the same page across separate chunks (for example, spark plugs and battery CCA on Hyundai page 78).

2. **Hybrid BM25 + FAISS search with Reciprocal Rank Fusion (`rag_pipeline.py`):**
   - Dense branch: exact L2 search over reconstructed float32 `all-MiniLM-L6-v2` vectors (top-50).
   - Sparse branch: `BM25Okapi` with regex tokenizer `[a-z0-9]+(?:\.[0-9]+)?` so DTC codes (`p0420`), part numbers (`silzkr6b11`), engine codes (`qg15de`), and decimal specs (`0.028`, `1.8`) stay intact (top-50).
   - Fusion: `score(d) = sum(1 / (rrf_k + rank(d)))` across the two ranked lists with **`rrf_k=10`**, keeping the top-20 candidates for reranking.
   - **Why:** Technical manuals are dominated by exact identifiers and units where BM25 excels and does not truncate at 256 tokens. In the Step 2 sweep, `rrf_k=10` outperformed `rrf_k=60` on both indexes because smaller `rrf_k` preserves sharp top-rank keyword hits instead of washing them out.

3. **Cross-encoder reranking (`rag_pipeline.py`):**
   - Scores each `(query, chunk_text)` pair in the top-20 hybrid pool using `cross-encoder/ms-marco-MiniLM-L-6-v2` and returns the top-3.
   - **Why:** Joint cross-attention catches relevance signals missed by independent bi-encoder and BM25 scores, improving top-3 hit rate on the 50-question set from 37/50 (74.0%) to 40/50 (80.0%).

4. **Car-model metadata pre-filtering (`rag_pipeline.py`):**
   - Rule-based query detection maps `hyundai`/`elantra` to `Hyundai Elantra 2012` and `nissan`/`n16`/`almera`/`pulsar` to `Nissan N16`. Queries mentioning neither or both search all manuals.
   - Pre-filters **before** ranking using per-model vector subsets for dense search and separate per-model `BM25Okapi` indexes (giving manual-specific IDF statistics).
   - **Why:** Prevented cross-car hijacks where Nissan `lc.pdf`/`ec.pdf` chunks outranked Hyundai Elantra pages during both hybrid retrieval and cross-encoder reranking.

## Evaluation Setup

- **Dataset:** 50 English specification, torque, procedure, and DTC questions grounded in the 22 manuals (`eval/questions_50.csv`).
- **Frozen holdout split:**
  - `eval/questions_20.csv`: original 20 questions (10 Hyundai Elantra 2012, 10 Nissan N16), used for step-by-step ablations.
  - `eval/questions_30_new.csv`: 30 additional questions (15 Hyundai Elantra 2012, 15 Nissan N16) with zero `(source, page)` overlap with the original 20, written after the pipeline was frozen and never used for tuning.
- **Retrieval metric:** Exact `(source, page)` match against the gold PDF page (`Hit@1`, `Hit@3`, `Hit@5`, `MRR@10`). Path separators are normalized before comparison.
- **Answer correctness:** On `eval/questions_20.csv`, every final LLM response was graded **by hand** against the gold manual specification (no LLM judge).
- **Latency reporting:** Both local retrieval/reranking time (`ms`, unaffected by network load) and full end-to-end API latency (`s`, including router LLM call and mechanic LLM call with `streaming=False`) are reported directly from `eval/results_*.json`.

## Results

### 1. Full 50-Question Benchmark (`eval/results_50_retrieval.json`)

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR@10 | Ret+Rrk p50 | Ret+Rrk p95 |
|---|---|---|---|---|---|---|
| Baseline, dense `all-MiniLM-L6-v2` with FAISS `k=3` | 15/50 (30.0%) | 27/50 (54.0%) | 29/50 (58.0%) | 0.4262 | 15.28 ms | 18.25 ms |
| Final pipeline, hybrid RRF `k=10` + cross-encoder rerank + car-model filter | 20/50 (40.0%) | 40/50 (80.0%) | 42/50 (84.0%) | 0.5845 | 841.37 ms | 975.59 ms |

Key points from the expanded holdout:

- **30 untouched questions only (`eval/results_50_retrieval.json`):** Hit@3 **26/30 (86.7%)** for the final pipeline (vs. 17/30, 56.7% baseline).
- **Original 20 questions (`eval/results_baseline.json` -> `eval/results_filter.json`):** Hit@3 **10/20 (50.0%) to 14/20 (70.0%)**, and hand-graded answer correctness **10/20 (50.0%) to 16/20 (80.0%)**.
- **Latency tradeoff (50 questions):** Retrieval plus reranking p50 is **841.37 ms** for the full pipeline, against **23.03 ms** for hybrid RRF `k=10` plus car-model filter without the reranker, whose MRR@10 is **0.6089** (Hit@3: 37/50, 74.0%).
- **Reranker cost on CPU:** Approximately **+818 ms p50** (841.37 ms minus 23.03 ms).

All six configurations evaluated on `eval/questions_50.csv` (zero tuning on the new 30):

| Configuration | Orig 20 Hit@3 | New 30 Hit@3 | All 50 Hit@1 | All 50 Hit@3 | All 50 Hit@5 | All 50 MRR@10 | Ret+Rrk p50 |
|---|---|---|---|---|---|---|---|
| Baseline (`faiss_index_mechanic`, dense `k=3`) | 10/20 (50.0%) | 17/30 (56.7%) | 15/50 (30.0%) | 27/50 (54.0%) | 29/50 (58.0%) | 0.4262 | 15.28 ms |
| Chunking (`faiss_index_v2`, dense `k=3`) | 8/20 (40.0%) | 19/30 (63.3%) | 13/50 (26.0%) | 27/50 (54.0%) | 32/50 (64.0%) | 0.4117 | 11.92 ms |
| Hybrid RRF `k=10` (no filter) | 14/20 (70.0%) | 22/30 (73.3%) | 20/50 (40.0%) | 36/50 (72.0%) | 39/50 (78.0%) | 0.5603 | 31.83 ms |
| Hybrid RRF `k=10` + car-model filter | 13/20 (65.0%) | 24/30 (80.0%) | 22/50 (44.0%) | 37/50 (74.0%) | 42/50 (84.0%) | 0.6089 | 23.03 ms |
| Hybrid + rerank (no filter) | 12/20 (60.0%) | 25/30 (83.3%) | 20/50 (40.0%) | 37/50 (74.0%) | 39/50 (78.0%) | 0.5656 | 828.50 ms |
| Hybrid + rerank + car-model filter | 14/20 (70.0%) | 26/30 (86.7%) | 20/50 (40.0%) | 40/50 (80.0%) | 42/50 (84.0%) | 0.5845 | 841.37 ms |

Choosing between the two top variants:

- Use **hybrid RRF `k=10` + car-model filter** when CPU latency or MRR@10 matters most (23.03 ms p50, MRR@10 0.6089, Hit@1 44.0%, Hit@3 74.0%).
- Use **hybrid RRF `k=10` + cross-encoder rerank + car-model filter** when top-3 recall matters most (841.37 ms p50, Hit@3 80.0% on all 50 and 86.7% on the 30 untouched questions).

### 2. Step-by-Step Ablation on Original 20 Questions (`eval/questions_20.csv`)

| Step | Source File | Hit@1 | Hit@3 | Hit@5 | MRR@10 | Answer Correctness | Ret+Rrk p50 / p95 | E2E p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| Baseline (dense `k=3`) | `eval/results_baseline.json` | 4/20 (20.0%) | 10/20 (50.0%) | — | 0.3333 | 10/20 (50.0%)* | 12.26 / 18.79 ms | 14.578 / 24.396 s |
| Step 1: Structure-aware chunking | `eval/results_chunking.json` | 2/20 (10.0%) | 8/20 (40.0%) | 10/20 (50.0%) | 0.2642 | 11/20 (55.0%) | 15.21 / 19.53 ms | 7.561 / 13.284 s |
| Step 2: Hybrid BM25 + FAISS (RRF `k=10`) | `eval/results_hybrid.json` | 3/20 (15.0%) | 14/20 (70.0%) | 14/20 (70.0%) | 0.3917 | 15/20 (75.0%) | 34.54 / 48.28 ms | 8.599 / 14.140 s |
| Step 3: + Cross-encoder rerank (top-20 -> 3) | `eval/results_rerank.json` | 4/20 (20.0%) | 12/20 (60.0%) | 14/20 (70.0%) | 0.4118 | 14/20 (70.0%) | 815.85 / 907.12 ms | 11.517 / 14.577 s |
| Step 4: + Car-model metadata filter | `eval/results_filter.json` | 4/20 (20.0%) | 14/20 (70.0%) | 16/20 (80.0%) | 0.4383 | 16/20 (80.0%) | 825.88 / 896.77 ms | 9.236 / 18.220 s |

*\*A prior baseline run recorded `11/20 (55.0%)` answer correctness and `4.484 s` p50 / `8.989 s` p95 E2E latency (`eval/results_baseline.json` stores `prior_answer_correct_ref` and `prior_run_ref`). The re-run reproduced retrieval hits identically; only Q14 (a retrieval miss in both runs) omitted the 10 mm standard thickness at `temperature=0.3`, and upstream Gemini API latency was higher during the re-run.*

### 3. Step 2 RRF Fusion Sweep (`eval/results_hybrid.json`)

| Index | Mode | `rrf_k` | Hit@1 | Hit@3 | Hit@5 | MRR@10 | Ret p50 |
|---|---|---|---|---|---|---|---|
| `faiss_index_mechanic` | dense | — | 4/20 (20.0%) | 10/20 (50.0%) | 10/20 (50.0%) | 0.3333 | 17.17 ms |
| `faiss_index_mechanic` | hybrid | 60 | 5/20 (25.0%) | 9/20 (45.0%) | 11/20 (55.0%) | 0.3871 | 40.60 ms |
| `faiss_index_mechanic` | hybrid | 10 | 5/20 (25.0%) | 10/20 (50.0%) | 11/20 (55.0%) | 0.4030 | 39.76 ms |
| `faiss_index_mechanic` | BM25 only (diagnostic) | — | 3/20 | 11/20 | 12/20 | 0.3588 | — |
| `faiss_index_v2` | dense | — | 2/20 (10.0%) | 8/20 (40.0%) | 10/20 (50.0%) | 0.2642 | 12.14 ms |
| `faiss_index_v2` | hybrid | 60 | 3/20 (15.0%) | 9/20 (45.0%) | 13/20 (65.0%) | 0.3267 | 28.67 ms |
| `faiss_index_v2` | hybrid | 10 | 3/20 (15.0%) | 14/20 (70.0%) | 14/20 (70.0%) | 0.3917 | 38.68 ms |
| `faiss_index_v2` | BM25 only (diagnostic) | — | 5/20 | 12/20 | 13/20 | 0.4100 | — |

### 4. Step 4 Metadata Filter Per-Question Impact (`eval/results_filter.json`)

- **On `hybrid RRF k=10` (no reranker):** Hit@3 `14/20 -> 13/20`, Hit@5 `14/20 -> 15/20`, MRR@10 `0.3917 -> 0.4442`.
  - Helped (6): `Q02 (None->8)`, `Q07 (2->1)`, `Q08 (None->7)`, `Q10 (3->2)`, `Q11 (6->5)`, `Q15 (3->2)`.
  - Hurt (1): `Q06 (3->4)`.
- **On `hybrid + rerank`:** Hit@3 `12/20 -> 14/20`, Hit@5 `14/20 -> 16/20`, MRR@10 `0.4118 -> 0.4383`.
  - Helped (3): `Q01 (8->4)`, `Q03 (None->2)`, `Q14 (4->3)`.
  - Hurt (2): `Q12 (2->3)`, `Q20 (9->10)` (`Q12` stayed in top-3).

## What Did Not Work and What Is Still Broken

- **Structure-aware chunking alone did not help.** With dense-only `all-MiniLM-L6-v2`, Hit@3 on the original 20 dropped from 10/20 (50.0%) to 8/20 (40.0%) and MRR@10 dropped from 0.3333 to 0.2642; on all 50 questions, Hit@3 stayed flat at 27/50 (54.0%) and MRR@10 dropped from 0.4262 to 0.4117. `all-MiniLM-L6-v2` silently truncates inputs at 256 tokens, hiding content in the tail of 300–500 token chunks from the dense embedding. The gain only came once BM25 (which has no token truncation limit) was fused in. Keeping pages intact did fix Q05 on page 78 (lifting Step 1 answer correctness from 10/20 to 11/20).
- **Flattened PDF tables in the Hyundai spec pages:** Six of the 10 remaining Hit@3 misses on the 50-question set (`Q01` rank 4, `Q02` miss, `Q08` miss, `Q23` miss, `Q24` miss, `Q29` miss) come from Hyundai Elantra specification or torque tables (`p22`, `p24`, `p25`, `p158`). Plain text extraction with `pypdf` strips column headers and row boundaries, so similar spec and torque rows collide under both BM25 and dense search.
- **DTC codes fanned out across very large manuals:** In `ec.pdf` (834 pages) and `at.pdf` (486 pages), DTC codes appear across index, wiring diagram, diagnostic chart, and symptom pages, pushing the exact summary page below rank 3 (`Q18` miss, `Q20` rank 10).
- **Web-trained cross-encoder demoting a safety page:** `cross-encoder/ms-marco-MiniLM-L-6-v2` is trained on web passages rather than automotive service manuals. On `Q33` (Seat Belt Pretensioner safety warning, Hyundai `p440`), it demoted the gold page to rank 8.
- **Remaining near-miss:** `Q13` (DTC P0420 confirmation procedure, `ec.pdf:p358`) sits at rank 4 (`Hit@5` is 42/50, 84.0%).
- **Untested Arabic query path:** All 50 evaluation questions are in English because the manuals and `all-MiniLM-L6-v2` are English. Egyptian Arabic query quality has not been benchmarked.

Planned next improvements:

1. Table-aware PDF parsing (preserving headers and row structure as markdown tables) to address the 6 Hyundai table misses.
2. A longer-context embedding model (512+ tokens, such as `BAAI/bge-base-en-v1.5` or `BAAI/bge-m3`) to eliminate MiniLM's 256-token truncation.
3. Testing `BAAI/bge-reranker-base` or a quantized cross-encoder to reduce CPU reranking latency.
4. Wiring `rag_pipeline.py` into `app.py` and adding an Egyptian Arabic symptom query eval set.

## Repository Layout

```text
Auto-Expert-AI-Assistant-for-Car-Sales-Diagnostics/
├── app.py                        # Streamlit UI, router, sales & mechanic agents (baseline FAISS k=3)
├── chunking.py                   # Step 1 structure-aware PDF chunker
├── build_index_v2.py             # Builds faiss_index_v2/ from data/ PDFs
├── rag_pipeline.py               # Dense + BM25Okapi + RRF + CrossEncoder + metadata filter
├── build_knowledge_base.ipynb    # Baseline index builder (faiss_index_mechanic/)
├── main_system.ipynb             # Notebook prototype combining router, slang dict, RAG, and sales
├── mechanic_agent.ipynb          # Mechanic agent notebook
├── sales_agent.ipynb             # Data cleaning and sales agent notebook
├── requirements.txt              # Base Python dependencies (install rank-bm25 separately)
├── RESULTS.md                    # Full experiment log and failure analysis
├── README.md                     # This file
└── eval/
    ├── eval_auto_expert.py       # Baseline evaluation script
    ├── run_rag_eval.py           # Unified evaluation runner for Steps 1–5
    ├── questions_20.csv          # Original 20-question ablation benchmark
    ├── questions_30_new.csv      # Frozen 30-question holdout (zero page overlap)
    ├── questions_50.csv          # Combined 50-question benchmark
    ├── results_baseline.json     # Step 0 baseline metrics + MRR@10 + prior ref
    ├── results_chunking.json     # Step 1 structure-aware chunking (dense k=3)
    ├── results_hybrid.json       # Step 2 hybrid RRF k=10 + full RRF sweep
    ├── results_rerank.json       # Step 3 cross-encoder reranking (top-20 -> 3)
    ├── results_filter.json       # Step 4 metadata filter + helped/hurt diff
    └── results_50_retrieval.json # Step 5 retrieval evaluation across 20 / 30 / 50
```

## Data, Indexes, and Security Notes

- **Not included in this repository:** The 22 copyrighted service-manual PDFs (`data/`), generated FAISS indexes (`faiss_index_mechanic/`, `faiss_index_v2/`), virtual environments (`venv/`), local model caches, logs, and API key files (`.env`, `API key.txt`) are excluded via `.gitignore`.
- **Rebuilding the indexes:** Place the manuals at `data/2012 Hyundai Elantra Workshop Manual.pdf` and `data/N16-pulsar-almera/*.pdf` (21 files), then:
  - Baseline index (`faiss_index_mechanic/`): run the fusion cell in `build_knowledge_base.ipynb`.
  - Structure-aware index (`faiss_index_v2/`): run `python build_index_v2.py`.
- **API keys:** Never commit hardcoded keys. Put `GOOGLE_API_KEY` in a `.env` file (copy `.env.example` to `.env`) or in the environment before running `app.py` or the evaluation scripts; `app.py` loads it from `.env` with `load_dotenv()`. Never put the key in the source code.

## How to Reproduce

1. **Create a virtual environment and install dependencies:**

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   pip install rank-bm25
   ```

2. **Set `GOOGLE_API_KEY`** in a `.env` file (needed only for end-to-end LLM generation; skip when passing `--skip-llm`):

   ```bash
   cp .env.example .env
   # then edit .env and set GOOGLE_API_KEY=your_gemini_api_key_here
   ```

   The app loads the key from `.env` with `load_dotenv()`; never write it in `app.py` or any other source file. If you prefer a shell variable for a single session instead:

   ```powershell
   $env:GOOGLE_API_KEY = "YOUR_GEMINI_API_KEY"
   ```

3. **Run the baseline evaluation (`eval/questions_20.csv` against `faiss_index_mechanic/`):**

   ```bash
   python eval/eval_auto_expert.py --model models/gemini-3.5-flash-lite
   ```

   Reference output: `eval/results_baseline.json`.

4. **Build the structure-aware index (`faiss_index_v2/`):**

   ```bash
   python build_index_v2.py
   ```

5. **Run Steps 1–4 on `eval/questions_20.csv`:**

   ```bash
   # Step 1: structure-aware chunking, dense only k=3
   python eval/run_rag_eval.py --config-name step1_chunking_dense_k3 --index-dir faiss_index_v2 --mode dense --k 3 --questions eval/questions_20.csv --model models/gemini-3.5-flash-lite --out eval/results_chunking.json

   # Step 2: hybrid BM25 + FAISS, RRF k=10, top-3
   python eval/run_rag_eval.py --config-name step2_hybrid_rrf10_k3 --index-dir faiss_index_v2 --mode hybrid --k 3 --rrf-k 10 --questions eval/questions_20.csv --model models/gemini-3.5-flash-lite --out eval/results_hybrid.json

   # Step 3: hybrid top-20 reranked with cross-encoder to top-3
   python eval/run_rag_eval.py --config-name step3_rerank_minilm_l6_k3 --index-dir faiss_index_v2 --mode rerank --k 3 --rrf-k 10 --rerank-pool 20 --rerank-model cross-encoder/ms-marco-MiniLM-L-6-v2 --questions eval/questions_20.csv --model models/gemini-3.5-flash-lite --out eval/results_rerank.json

   # Step 4: hybrid + cross-encoder + car-model metadata pre-filter
   python eval/run_rag_eval.py --config-name step4_rerank_filter_k3 --index-dir faiss_index_v2 --mode rerank --k 3 --rrf-k 10 --rerank-pool 20 --rerank-model cross-encoder/ms-marco-MiniLM-L-6-v2 --metadata-filter --questions eval/questions_20.csv --model models/gemini-3.5-flash-lite --out eval/results_filter.json
   ```

   Pass `--skip-llm` to any command above to measure retrieval metrics and local latency without Gemini API calls.

6. **Evaluate on the 50-question benchmark (`eval/questions_50.csv`, retrieval only):**

   ```bash
   python eval/run_rag_eval.py --config-name baseline_all_50 --index-dir faiss_index_mechanic --mode dense --k 3 --questions eval/questions_50.csv --skip-llm --out eval/results_baseline_50.json
   python eval/run_rag_eval.py --config-name hybrid_rrf10_filter_all_50 --index-dir faiss_index_v2 --mode hybrid --k 3 --rrf-k 10 --metadata-filter --questions eval/questions_50.csv --skip-llm --out eval/results_hybrid_filter_50.json
   python eval/run_rag_eval.py --config-name rerank_filter_all_50 --index-dir faiss_index_v2 --mode rerank --k 3 --rrf-k 10 --rerank-pool 20 --rerank-model cross-encoder/ms-marco-MiniLM-L-6-v2 --metadata-filter --questions eval/questions_50.csv --skip-llm --out eval/results_rerank_filter_50.json
   ```

   Full comparative results across `eval/questions_20.csv`, `eval/questions_30_new.csv`, and `eval/questions_50.csv` are stored in `eval/results_50_retrieval.json`.

7. **Run the Streamlit UI** (`app.py` reads `GOOGLE_API_KEY` from `.env` via `load_dotenv()`):

   ```bash
   streamlit run app.py
   ```
