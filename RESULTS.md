# Auto-Expert RAG — Retrieval Quality Evaluation (`RESULTS.md`)

Rigorous before/after evaluation of retrieval improvements on the Auto-Expert automotive diagnostics assistant (`22` service-manual PDFs: 1 Hyundai Elantra 2012 + 21 Nissan N16 Pulsar/Almera; `3,744` PDF pages, `3,700` non-empty indexed pages). No agent routing, UI, `app.py`, or notebooks were changed. Every final LLM answer on the 20-question benchmark was **hand-graded** against the gold manual specification (no LLM judge).

> **Note on API latency & baseline reproduction:** Re-running the untouched baseline reproduced deterministic retrieval **100% identically** (`Hit@1 4/20`, `Hit@3 10/20`, `MRR@10 0.3333`, local FAISS `p50 12.26 ms` vs. prior `15.91 ms`). Upstream `models/gemini-3.5-flash-lite` latency varied by time of run (`e2e p50 14.578 s` vs. prior `4.484 s`), so both **local retrieval+rerank latency** and **end-to-end latency** are reported below. On Q14 (a retrieval miss in both runs), the baseline re-run omitted the `10 mm` standard thickness at `temperature=0.3`, giving `10/20 (50.0%)` strict correctness vs. prior `11/20 (55.0%)`.

---

## 1. Main Results — Original 20 Questions (`eval/questions_20.csv`)

| Configuration | Hit@1 | Hit@3 | MRR@10 | Answer Correctness | p50 (E2E / Ret+Rrk) | p95 (E2E / Ret+Rrk) |
|---|---|---|---|---|---|---|
| **Baseline** (`faiss_index_mechanic`, 5,694 chars-1000 chunks, dense `k=3`) *(prior ref: `4.484 s` / `8.989 s`, `11/20`)* | 4/20 (20.0%) | 10/20 (50.0%) | 0.3333 | 10/20 (50.0%) | 14.578 s / 12.26 ms | 24.396 s / 18.79 ms |
| **Step 1 — Chunking** (structure-aware 300–500 tok, 15% overlap, 4,624 chunks, dense `k=3`) | 2/20 (10.0%) | 8/20 (40.0%) | 0.2642 | 11/20 (55.0%) | 7.561 s / 15.21 ms | 13.284 s / 19.53 ms |
| **Step 2 — Hybrid** (v2 chunks + BM25 + FAISS RRF `k=10`, top-3) | 3/20 (15.0%) | **14/20 (70.0%)** | 0.3917 | 15/20 (75.0%) | 8.599 s / 34.54 ms | 14.140 s / 48.28 ms |
| **Step 3 — Rerank** (hybrid top-20 → `ms-marco-MiniLM-L-6-v2` → top-3) | 4/20 (20.0%) | 12/20 (60.0%) | 0.4118 | 14/20 (70.0%) | 11.517 s / 815.85 ms | 14.577 s / 907.12 ms |
| **Step 4 — Metadata Filter** (hybrid + rerank + car-model pre-filter, top-3) | **4/20 (20.0%)** | **14/20 (70.0%)** | **0.4383** | **16/20 (80.0%)** | 9.236 s / 825.88 ms | 18.220 s / 896.77 ms |

> *CPU reranker overhead:* `cross-encoder/ms-marco-MiniLM-L-6-v2` on `torch 2.9.1+cpu` adds **`+784–804 ms` p50** (`+866–875 ms` p95). Step 4 also achieved **`Hit@5 = 16/20 (80.0%)`**.

---

## 2. Step 2 Fusion Sweep (`k=3` vs. `k=5`, `rrf_k=60` vs. `rrf_k=10`)

| Index | Mode | `rrf_k` | Hit@1 | Hit@3 | Hit@5 | MRR@10 | Ret p50 |
|---|---|---|---|---|---|---|---|
| `faiss_index_mechanic` (baseline) | dense | — | 4/20 | 10/20 | 10/20 | 0.3333 | 17.17 ms |
| `faiss_index_mechanic` (baseline) | hybrid | 60 | 5/20 | 9/20 | 11/20 | 0.3871 | 40.60 ms |
| `faiss_index_mechanic` (baseline) | hybrid | 10 | 5/20 | 10/20 | 11/20 | 0.4030 | 39.76 ms |
| `faiss_index_mechanic` (baseline) | BM25 only (diag) | — | 3/20 | 11/20 | 12/20 | 0.3588 | — |
| `faiss_index_v2` (structure-aware) | dense | — | 2/20 | 8/20 | 10/20 | 0.2642 | 12.14 ms |
| `faiss_index_v2` (structure-aware) | hybrid | 60 | 3/20 | 9/20 | 13/20 | 0.3267 | 28.67 ms |
| **`faiss_index_v2` (structure-aware)** | **hybrid** | **10** | **3/20** | **14/20 (70%)** | **14/20 (70%)** | **0.3917** | **38.68 ms** |
| `faiss_index_v2` (structure-aware) | BM25 only (diag) | — | 5/20 | 12/20 | 13/20 | 0.4100 | — |

**Winning fusion setting:** `faiss_index_v2` + **`rrf_k=10`**. On technical manuals where exact keywords (DTC codes, part numbers, units) let BM25 put the gold page at ranks 1–3 while MiniLM misses it, smaller `rrf_k=10` sharpens top-rank rewards so exact hits are not washed out by rank-10 noise.

---

## 3. Step 4 Metadata Filtering Impact (Per-Question Helped vs. Hurt)

- **On `hybrid RRF k=10` (no reranker):**
  - `Hit@1`: `3/20 → 4/20`, `Hit@3`: `14/20 → 13/20`, `Hit@5`: `14/20 → 15/20`, **`MRR@10`: `0.3917 → 0.4442`**, latency **`26.3 ms → 21.6 ms`** (faster!).
  - **Helped (6):** `Q02 (None→8)`, `Q07 (2→1)`, `Q08 (None→7)`, `Q10 (3→2)`, `Q11 (6→5)`, `Q15 (3→2)`.
  - **Hurt (1):** `Q06 (3→4)` (minor IDF shift).
- **On `hybrid + rerank`:**
  - `Hit@1`: `4/20 → 4/20`, **`Hit@3`: `12/20 → 14/20`**, **`Hit@5`: `14/20 → 16/20`**, **`MRR@10`: `0.4118 → 0.4383`**, answer correctness **`14/20 → 16/20`**.
  - **Helped (3):** `Q01 (8→4)`, `Q03 (None→2)`, `Q14 (4→3)` — eliminated cross-car hijacks where Nissan `lc.pdf`/`ec.pdf` outranked Hyundai Elantra pages.
  - **Hurt (2):** `Q12 (2→3)`, `Q20 (9→10)` (Q12 remained inside top-3).

---

## 4. Step 5 Unbiased Expanded Evaluation (50 Questions — Zero Tuning on New 30)

`eval/questions_30_new.csv` adds 30 new verified questions (15 Hyundai Elantra 2012 + 15 Nissan N16) with **zero `(source, page)` overlap** with `eval/questions_20.csv`. Combined set saved in `eval/questions_50.csv`. Nothing was tuned on the new 30.

| Configuration | Orig 20 Hit@3 | New 30 Hit@3 | **All 50 Hit@1** | **All 50 Hit@3** | All 50 Hit@5 | **All 50 MRR@10** | Ret+Rrk p50 |
|---|---|---|---|---|---|---|---|
| Baseline (dense `k=3`) | 10/20 (50.0%) | 17/30 (56.7%) | 15/50 (30.0%) | **27/50 (54.0%)** | 29/50 (58.0%) | 0.4262 | 15.28 ms |
| Chunking (dense `k=3`) | 8/20 (40.0%) | 19/30 (63.3%) | 13/50 (26.0%) | 27/50 (54.0%) | 32/50 (64.0%) | 0.4117 | 11.92 ms |
| Hybrid RRF `k=10` | 14/20 (70.0%) | 22/30 (73.3%) | 20/50 (40.0%) | 36/50 (72.0%) | 39/50 (78.0%) | 0.5603 | 31.83 ms |
| Hybrid RRF `k=10` + Filter | 13/20 (65.0%) | 24/30 (80.0%) | **22/50 (44.0%)** | 37/50 (74.0%) | 42/50 (84.0%) | **0.6089** | **23.03 ms** |
| Hybrid + Rerank (no filter) | 12/20 (60.0%) | 25/30 (83.3%) | 20/50 (40.0%) | 37/50 (74.0%) | 39/50 (78.0%) | 0.5656 | 828.50 ms |
| **Hybrid + Rerank + Filter** | **14/20 (70.0%)** | **26/30 (86.7%)** | 20/50 (40.0%) | **40/50 (80.0%)** | **42/50 (84.0%)** | 0.5845 | 841.37 ms |

---

## 5. Key Findings

- **Biggest gain — Step 2: Hybrid BM25 + FAISS (RRF `k=10`) on structure-aware chunks.**
  - Orig 20: `Hit@3` jumped `+30 pp` over Step 1 dense (`8/20 → 14/20`) and `+20 pp` over baseline (`10/20 → 14/20`), lifting hand-graded answer correctness to `15/20 (75%)` at only `+22 ms` retrieval cost.
  - All 50: `Hit@3` jumped `+18 pp` over baseline (`27/50 → 36/50`) and `MRR@10` jumped `+0.1341` (`0.4262 → 0.5603`).
  - Why: technical service manuals are dominated by exact terms (DTCs, part codes, units, torque names) where BM25 excels and never suffers from MiniLM's 256-token truncation limit.
- **Smallest / negative standalone gain — Step 1: Structure-aware chunking with dense-only MiniLM.**
  - Orig 20 dense-only *dropped* (`Hit@3 10/20 → 8/20`, `MRR@10 0.3333 → 0.2642`) and All-50 stayed flat (`27/50 → 27/50`, `MRR@10 0.4262 → 0.4117`) because **`all-MiniLM-L6-v2` silently truncates embeddings at 256 tokens**, hiding tail rows in 300–500 token chunks.
  - *Important caveat:* Keeping pages intact still fixed Q05 (both spark plugs and battery CCA on Hyundai p78 stayed in one chunk, raising answer correctness from `10/20 → 11/20`), and **combining v2 chunks with BM25** dramatically beat baseline chunks (`14/20` vs `10/20` Hit@3).
- **Strong low-cost win — Step 4: Car-model metadata pre-filtering.**
  - Virtually free (even faster search: `23 ms` vs `32 ms` on hybrid!), raised All-50 `MRR@10` from `0.5603 → 0.6089` (best overall on 50 questions) and rescued reranking on Hyundai queries (`Q03 None→2`, `Q01 8→4`), lifting answer correctness to **`16/20 (80%)`**.
- **Pareto tradeoff — Step 3: Cross-encoder reranker.**
  - On the 50-question set with metadata filtering, reranking pushed `Hit@3` from **`37/50 (74%) → 40/50 (80%)`** (`26/30 = 86.7%` on unseen holdout), fixing 7 queries (`Q03, Q06, Q11, Q16, Q44, Q46, Q50`) vs. regressing 4 (`Q01, Q13, Q18, Q33`), at the cost of **`+818 ms` p50 CPU latency**. For ultra-low-latency deployments, `hybrid + filter` (`23 ms`, `MRR@10 = 0.6089`) is a great fast path.

## 6. Remaining Failure Modes (`10/50` Hit@3 misses in `rerank_filter`)

1. **Dense PDF table flattening (6/10 misses: `Q01, Q02, Q08, Q23, Q24, Q29`):** All six are Hyundai Elantra spec/torque tables (`p22, p24, p25, p158`). `pypdf` extracts multi-column tables as bare lines without headers, causing dozens of similar torque/spec rows to collide under both BM25 and MiniLM.
2. **DTC code fan-out in large manuals (2/10 misses: `Q18, Q20`):** `ec.pdf` (834 pages) and `at.pdf` (486 pages) repeat each DTC code across index, wiring, diagnostic-chart, and symptom pages, pushing the exact summary page below rank 3 (`Q20` at rank 10).
3. **Near-misses at rank 4 (2/10 misses: `Q01, Q13`):** Both are already in top-5 (`Hit@5 = 42/50 = 84.0%`).
4. **Domain mismatch in MS-MARCO cross-encoder (`Q33`):** Web-passage reranker demoted a safety warning page (`p440`) from higher hybrid rank to rank 8.

## 7. What to Try Next

1. **Table-aware PDF parsing** (`pdfplumber` / `pymupdf` / layout-preserving markdown tables) so torque/spec rows carry their column headers and units into every chunk.
2. **Long-context embedding model** (`BAAI/bge-base-en-v1.5` or `BAAI/bge-m3`, 512+ tokens) to eliminate `all-MiniLM-L6-v2`'s 256-token truncation on 300–500 token chunks.
3. **Query-level / contextual header enrichment** (prefixing `[Car Model | Module | Section Title]` inside chunk text at index time) plus testing `BAAI/bge-reranker-base` (or quantized ONNX cross-encoder for 3–5× lower CPU latency).
4. **Arabic-query evaluation set:** Measure Egyptian Arabic / Franco-Arabic symptom queries with a multilingual embedder (`intfloat/multilingual-e5-small` / `bge-m3`) or query translation layer.

---

## 8. Three CV Numbers

- **Hit@3 before:** **`50%` (10/20)** — and **`54%` (27/50)** on the expanded 50-question set.
- **Hit@3 after:** **`70%` (14/20)** — and **`80%` (40/50)** on the expanded 50-question set (**`86.7%`, 26/30** on the untouched holdout).
- **Answer correctness after:** **`80%` (16/20)** hand-graded (up from `50%` strict / `55%` prior baseline).
