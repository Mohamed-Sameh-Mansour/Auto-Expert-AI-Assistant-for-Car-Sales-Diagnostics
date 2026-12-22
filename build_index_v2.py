"""
Build the structure-aware FAISS index + BM25 corpus artifact in faiss_index_v2/.
Does NOT touch faiss_index_mechanic/ (the frozen baseline index).
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from chunking import load_and_chunk_all_manuals

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "faiss_index_v2"


def main():
    t0 = time.perf_counter()
    print("=== Step 1: Structure-aware chunking ===")
    docs, stats = load_and_chunk_all_manuals(
        REPO_ROOT,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        target_tokens=400,
        min_tokens=300,
        max_tokens=500,
        overlap_tokens=60,
    )
    t_chunk = time.perf_counter() - t0
    print(f"Chunking finished in {t_chunk:.1f}s")
    print(json.dumps(stats, indent=2))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Save raw docs list before embedding so chunks are cached
    with open(OUT_DIR / "chunks.pkl", "wb") as f:
        pickle.dump(docs, f)

    print("\n=== Embedding chunks with all-MiniLM-L6-v2 ===")
    t_emb0 = time.perf_counter()
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        encode_kwargs={"batch_size": 64},
    )
    vectorstore = FAISS.from_documents(docs, embeddings)
    t_emb = time.perf_counter() - t_emb0
    print(f"Embedding + FAISS build finished in {t_emb:.1f}s")

    vectorstore.save_local(str(OUT_DIR))

    stats["build_times_s"] = {
        "chunking_s": round(t_chunk, 2),
        "embedding_and_faiss_s": round(t_emb, 2),
        "total_s": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"\nSaved v2 index + chunks to {OUT_DIR}")


if __name__ == "__main__":
    main()
