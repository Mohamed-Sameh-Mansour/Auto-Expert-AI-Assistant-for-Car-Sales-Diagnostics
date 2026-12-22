"""
Modular retrieval pipeline for Auto-Expert RAG evaluation (Steps 1-4).
Supports:
  - dense: FAISS similarity search only
  - hybrid: FAISS + BM25Okapi fused with Reciprocal Rank Fusion (configurable rrf_k)
  - rerank: top-20 from hybrid reranked by CrossEncoder down to top-k
  - filter: optional car-model metadata pre-filtering before dense & BM25 ranking
Does not modify app.py, notebooks, or baseline faiss_index_mechanic/.
"""
from __future__ import annotations

import pickle
import re
import time
from pathlib import Path
from typing import Optional

import numpy as np
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize_bm25(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


def detect_query_car_model(query: str) -> Optional[str]:
    q = (query or "").lower()
    has_hyundai = any(w in q for w in ("hyundai", "elantra"))
    has_nissan = any(w in q for w in ("nissan", "n16", "almera", "pulsar"))
    if has_hyundai and not has_nissan:
        return "Hyundai Elantra 2012"
    if has_nissan and not has_hyundai:
        return "Nissan N16"
    return None


def norm_src(s: str) -> str:
    return (s or "").replace("\\", "/").strip().lower()


def reciprocal_rank_fusion(
    ranked_lists: list[list[int]],
    rrf_k: int = 60,
    top_n: int = 20,
) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for lst in ranked_lists:
        for rank, doc_idx in enumerate(lst, start=1):
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_n]


class AutoExpertRetriever:
    def __init__(
        self,
        index_dir: Path,
        embedding_model: str = "all-MiniLM-L6-v2",
        enable_bm25: bool = True,
        reranker_model: Optional[str] = None,
    ):
        self.index_dir = Path(index_dir)
        t0 = time.perf_counter()
        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self.vectorstore = FAISS.load_local(
            str(self.index_dir),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        # Reconstruct aligned doc list and raw float32 matrix for exact pre-filtered search
        faiss_idx = self.vectorstore.index
        self.n_docs = faiss_idx.ntotal
        self.doc_ids = [self.vectorstore.index_to_docstore_id[i] for i in range(self.n_docs)]
        self.docs: list[Document] = [self.vectorstore.docstore.search(did) for did in self.doc_ids]
        self.vectors: np.ndarray = faiss_idx.reconstruct_n(0, self.n_docs).astype(np.float32)

        # Car-model index maps for true metadata pre-filtering before ranking
        self.model_to_indices: dict[str, list[int]] = {}
        for i, d in enumerate(self.docs):
            cm = d.metadata.get("car_model")
            if not cm:
                s = norm_src(d.metadata.get("source", ""))
                if "hyundai" in s or "elantra" in s:
                    cm = "Hyundai Elantra 2012"
                elif "n16" in s or "pulsar" in s or "almera" in s:
                    cm = "Nissan N16"
                else:
                    cm = "Unknown"
            self.model_to_indices.setdefault(cm, []).append(i)
        self.model_to_indices_arr = {
            k: np.array(v, dtype=np.int64) for k, v in self.model_to_indices.items()
        }

        self.bm25_all: Optional[BM25Okapi] = None
        self.bm25_by_model: dict[str, tuple[BM25Okapi, list[int]]] = {}
        if enable_bm25:
            tokenized_all = [tokenize_bm25(d.page_content) for d in self.docs]
            self.bm25_all = BM25Okapi(tokenized_all)
            for cm, idxs in self.model_to_indices.items():
                sub_toks = [tokenized_all[i] for i in idxs]
                self.bm25_by_model[cm] = (BM25Okapi(sub_toks), idxs)

        self.reranker = None
        self.reranker_model = reranker_model
        if reranker_model:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(reranker_model)

        self.load_time_s = round(time.perf_counter() - t0, 2)

    def _dense_search_indices(
        self,
        query: str,
        top_n: int,
        car_model: Optional[str] = None,
    ) -> list[int]:
        q_vec = np.array(self.embeddings.embed_query(query), dtype=np.float32)
        if car_model and car_model in self.model_to_indices_arr:
            cand_idxs = self.model_to_indices_arr[car_model]
            sub_vecs = self.vectors[cand_idxs]
            # Exact squared L2 distance (matches FAISS IndexFlatL2 ranking)
            dists = np.sum((sub_vecs - q_vec) ** 2, axis=1)
            k = min(top_n, len(cand_idxs))
            part = np.argpartition(dists, k - 1)[:k]
            ordered = part[np.argsort(dists[part])]
            return cand_idxs[ordered].tolist()
        else:
            dists = np.sum((self.vectors - q_vec) ** 2, axis=1)
            k = min(top_n, self.n_docs)
            part = np.argpartition(dists, k - 1)[:k]
            ordered = part[np.argsort(dists[part])]
            return ordered.tolist()

    def _bm25_search_indices(
        self,
        query: str,
        top_n: int,
        car_model: Optional[str] = None,
    ) -> list[int]:
        if self.bm25_all is None:
            raise RuntimeError("BM25 is not enabled on this retriever.")
        q_toks = tokenize_bm25(query)
        if car_model and car_model in self.bm25_by_model:
            bm25, cand_idxs = self.bm25_by_model[car_model]
            scores = bm25.get_scores(q_toks)
            k = min(top_n, len(scores))
            part = np.argpartition(-scores, k - 1)[:k]
            ordered = part[np.argsort(-scores[part])]
            return [cand_idxs[int(i)] for i in ordered]
        else:
            scores = self.bm25_all.get_scores(q_toks)
            k = min(top_n, len(scores))
            part = np.argpartition(-scores, k - 1)[:k]
            ordered = part[np.argsort(-scores[part])]
            return [int(i) for i in ordered]

    def retrieve(
        self,
        query: str,
        mode: str = "dense",
        k: int = 3,
        rrf_k: int = 60,
        fusion_pool: int = 50,
        rerank_pool: int = 20,
        use_metadata_filter: bool = False,
        return_mrr_k: int = 10,
    ) -> dict:
        """
        Returns dict with:
          - docs: top-k Document objects
          - doc_indices: top-k indices
          - rank_docs: top-max(k, return_mrr_k) Document objects (for MRR@10)
          - retrieval_s: dense/BM25/fusion time
          - rerank_s: cross-encoder time (0.0 if not reranking)
          - filter_applied: car_model string or None
        """
        car_model = detect_query_car_model(query) if use_metadata_filter else None
        need_n = max(k, return_mrr_k)

        t0 = time.perf_counter()
        if mode == "dense":
            ranked_idxs = self._dense_search_indices(query, top_n=need_n, car_model=car_model)
            t_ret = time.perf_counter() - t0
            t_rerank = 0.0
        elif mode == "hybrid":
            dense_idxs = self._dense_search_indices(query, top_n=fusion_pool, car_model=car_model)
            bm25_idxs = self._bm25_search_indices(query, top_n=fusion_pool, car_model=car_model)
            fused = reciprocal_rank_fusion([dense_idxs, bm25_idxs], rrf_k=rrf_k, top_n=need_n)
            ranked_idxs = [idx for idx, _ in fused]
            t_ret = time.perf_counter() - t0
            t_rerank = 0.0
        elif mode == "rerank":
            if self.reranker is None:
                raise RuntimeError("Reranker model not loaded.")
            dense_idxs = self._dense_search_indices(query, top_n=fusion_pool, car_model=car_model)
            bm25_idxs = self._bm25_search_indices(query, top_n=fusion_pool, car_model=car_model)
            fused = reciprocal_rank_fusion([dense_idxs, bm25_idxs], rrf_k=rrf_k, top_n=max(rerank_pool, need_n))
            cand_idxs = [idx for idx, _ in fused[:rerank_pool]]
            t_ret = time.perf_counter() - t0

            t1 = time.perf_counter()
            pairs = [(query, self.docs[i].page_content) for i in cand_idxs]
            ce_scores = self.reranker.predict(pairs)
            order = np.argsort(-np.asarray(ce_scores))
            ranked_idxs = [cand_idxs[int(j)] for j in order]
            t_rerank = time.perf_counter() - t1
        else:
            raise ValueError(f"Unknown mode: {mode}")

        top_idxs = ranked_idxs[:k]
        mrr_idxs = ranked_idxs[:return_mrr_k]
        return {
            "docs": [self.docs[i] for i in top_idxs],
            "doc_indices": top_idxs,
            "mrr_docs": [self.docs[i] for i in mrr_idxs],
            "retrieval_s": t_ret,
            "rerank_s": t_rerank,
            "filter_applied": car_model,
        }
