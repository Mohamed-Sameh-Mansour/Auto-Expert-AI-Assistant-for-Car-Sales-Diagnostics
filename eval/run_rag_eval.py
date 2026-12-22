"""
Unified evaluation runner for Auto-Expert RAG retrieval improvements (Steps 1-5).
Saves:
  - JSON metrics + per-question trace to --out (e.g. eval/results_chunking.json)
  - Full LLM answers to --answers-out for manual hand-grading (never uses LLM judge)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

from dotenv import dotenv_values

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from rag_pipeline import AutoExpertRetriever, norm_src


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] * (c - k) + s[c] * (k - f)


def load_api_key() -> str:
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
    if key:
        return key.strip()
    sibling_env = REPO_ROOT.parent / "COD-Confirmator" / ".env"
    if sibling_env.exists():
        vals = dotenv_values(sibling_env)
        k = (vals.get("GEMINI_API_KEY") or "").strip().strip('"').strip("'")
        if k:
            return k
    return ""


def extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict) and "text" in b:
                parts.append(b["text"])
            elif isinstance(b, str):
                parts.append(b)
        return "".join(parts)
    return str(content)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--index-dir", default="faiss_index_v2")
    parser.add_argument("--mode", choices=["dense", "hybrid", "rerank"], required=True)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--rerank-pool", type=int, default=20)
    parser.add_argument("--rerank-model", default=None)
    parser.add_argument("--metadata-filter", action="store_true")
    parser.add_argument("--questions", default="eval/questions_20.csv")
    parser.add_argument("--model", default="models/gemini-3.5-flash-lite")
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--out", required=True)
    parser.add_argument("--answers-out", default=None)
    args = parser.parse_args()

    q_path = REPO_ROOT / args.questions
    with open(q_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"[{args.config_name}] Loaded {len(rows)} questions from {q_path}")

    index_path = REPO_ROOT / args.index_dir
    enable_bm25 = args.mode in ("hybrid", "rerank")
    print(f"Loading retriever from {index_path} (bm25={enable_bm25}, reranker={args.rerank_model})...")
    retriever = AutoExpertRetriever(
        index_dir=index_path,
        embedding_model="all-MiniLM-L6-v2",
        enable_bm25=enable_bm25,
        reranker_model=args.rerank_model,
    )
    print(f"Retriever loaded in {retriever.load_time_s:.2f}s ({retriever.n_docs} chunks)")

    router_llm = None
    mech_llm = None
    if not args.skip_llm:
        from langchain_google_genai import ChatGoogleGenerativeAI
        api_key = load_api_key()
        if not api_key:
            raise SystemExit("No GOOGLE_API_KEY/GEMINI_API_KEY found.")
        os.environ["GOOGLE_API_KEY"] = api_key
        router_llm = ChatGoogleGenerativeAI(model=args.model, temperature=0, streaming=False)
        mech_llm = ChatGoogleGenerativeAI(model=args.model, temperature=0.3, streaming=False)
        print(f"LLM initialized: {args.model} (streaming=False)")

    hit1 = 0
    hit3 = 0
    hit5 = 0
    rr_list = []
    router_times, ret_times, rerank_times, total_ret_times, gen_times, e2e_times = [], [], [], [], [], []
    per_q = []
    answer_rows = []

    for r in rows:
        qid = r["id"]
        query = r["question"]
        gold_src = norm_src(r["gold_source"])
        gold_page = int(r["gold_page"])

        # Step 1: Router LLM (same prompt as app.py)
        intent = "N/A"
        t_router = 0.0
        if router_llm is not None:
            router_prompt = f"Classify: SALES (price/buy/sell) or MECHANIC (repair/issue). Query: {query}. Output 1 word."
            t0 = time.perf_counter()
            try:
                intent = extract_text(router_llm.invoke(router_prompt).content).strip().upper()
            except Exception as e:
                intent = f"ERR_FALLBACK_MECHANIC({type(e).__name__})"
            t_router = time.perf_counter() - t0
            router_times.append(t_router)

        # Step 2: Retrieval (+ optional rerank + optional metadata filter)
        res = retriever.retrieve(
            query=query,
            mode=args.mode,
            k=args.k,
            rrf_k=args.rrf_k,
            fusion_pool=50,
            rerank_pool=args.rerank_pool,
            use_metadata_filter=args.metadata_filter,
            return_mrr_k=10,
        )
        t_ret = res["retrieval_s"]
        t_rerank = res["rerank_s"]
        t_ret_total = t_ret + t_rerank
        ret_times.append(t_ret)
        rerank_times.append(t_rerank)
        total_ret_times.append(t_ret_total)

        mrr_pages = [(norm_src(d.metadata.get("source", "")), d.metadata.get("page")) for d in res["mrr_docs"]]
        top_pages_str = [f"{s}:p{p}" for s, p in mrr_pages[:args.k]]

        rank10 = None
        for idx, (s, p) in enumerate(mrr_pages[:10], start=1):
            if s == gold_src and p == gold_page:
                rank10 = idx
                break

        h1 = len(mrr_pages) >= 1 and mrr_pages[0] == (gold_src, gold_page)
        h3 = any(sp == (gold_src, gold_page) for sp in mrr_pages[:3])
        h5 = any(sp == (gold_src, gold_page) for sp in mrr_pages[:5])
        hit1 += int(h1)
        hit3 += int(h3)
        hit5 += int(h5)
        rr_list.append(1.0 / rank10 if rank10 else 0.0)

        # Step 3: Mechanic LLM generation
        answer = ""
        t_gen = 0.0
        if mech_llm is not None:
            context = "\n".join([d.page_content for d in res["docs"]])
            prompt = (
                f"Role: Expert Egyptian Mechanic.\n"
                f"Context: {context}\n"
                f"User Complaint: {query}\n"
                f"Task: Explain cause and give 3 solution steps in Egyptian Arabic."
            )
            t0 = time.perf_counter()
            try:
                resp = mech_llm.invoke(prompt)
                answer = extract_text(resp.content)
            except Exception as e:
                answer = f"ERROR: {type(e).__name__}: {str(e)[:200]}"
            t_gen = time.perf_counter() - t0
            gen_times.append(t_gen)

        t_total = t_router + t_ret_total + t_gen
        e2e_times.append(t_total)

        print(
            f"{qid} | flt={str(res['filter_applied']):<20} | "
            f"h@1={int(h1)} h@3={int(h3)} h@5={int(h5)} rk={str(rank10):<4} | "
            f"ret={t_ret*1000:.1f}ms rrk={t_rerank*1000:.1f}ms rtr={t_router:.2f}s gen={t_gen:.2f}s tot={t_total:.2f}s | "
            f"top={top_pages_str}"
        )

        per_q.append({
            "id": qid,
            "vehicle": r["vehicle"],
            "question": query,
            "gold_source": r["gold_source"],
            "gold_page": gold_page,
            "filter_applied": res["filter_applied"],
            "topk_sources_pages": top_pages_str,
            "hit_at_1": h1,
            "hit_at_3": h3,
            "hit_at_5": h5,
            "rank_at_10": rank10,
            "router_s": round(t_router, 4),
            "retrieval_s": round(t_ret, 4),
            "rerank_s": round(t_rerank, 4),
            "retrieval_total_s": round(t_ret_total, 4),
            "generation_s": round(t_gen, 4),
            "total_e2e_s": round(t_total, 4),
        })

        answer_rows.append({
            "id": qid,
            "vehicle": r["vehicle"],
            "question": query,
            "gold_source": r["gold_source"],
            "gold_page": gold_page,
            "gold_answer": r.get("gold_answer", ""),
            "hit_at_1": h1,
            "hit_at_3": h3,
            "rank_at_10": rank10,
            "topk_sources_pages": " | ".join(top_pages_str),
            "model_answer": answer,
        })

    n = len(rows)
    mrr10 = sum(rr_list) / n if n else 0.0
    summary = {
        "config_name": args.config_name,
        "index_dir": args.index_dir,
        "n_chunks": retriever.n_docs,
        "mode": args.mode,
        "k": args.k,
        "rrf_k": args.rrf_k if args.mode in ("hybrid", "rerank") else None,
        "rerank_pool": args.rerank_pool if args.mode == "rerank" else None,
        "rerank_model": args.rerank_model,
        "metadata_filter": args.metadata_filter,
        "questions_file": args.questions,
        "model": args.model if not args.skip_llm else "retrieval_only",
        "metrics": {
            "n_questions": n,
            "hit_at_1": f"{hit1}/{n}",
            "hit_at_1_pct": round(100.0 * hit1 / n, 1),
            "hit_at_3": f"{hit3}/{n}",
            "hit_at_3_pct": round(100.0 * hit3 / n, 1),
            "hit_at_5": f"{hit5}/{n}",
            "hit_at_5_pct": round(100.0 * hit5 / n, 1),
            "mrr_at_10": round(mrr10, 4),
        },
        "latency": {
            "load_time_s": retriever.load_time_s,
            "retrieval_p50_ms": round(percentile(ret_times, 50) * 1000, 2),
            "retrieval_p95_ms": round(percentile(ret_times, 95) * 1000, 2),
            "rerank_p50_ms": round(percentile(rerank_times, 50) * 1000, 2),
            "rerank_p95_ms": round(percentile(rerank_times, 95) * 1000, 2),
            "retrieval_total_p50_ms": round(percentile(total_ret_times, 50) * 1000, 2),
            "retrieval_total_p95_ms": round(percentile(total_ret_times, 95) * 1000, 2),
        },
        "per_question": per_q,
    }
    if not args.skip_llm:
        summary["latency"].update({
            "router_p50_s": round(percentile(router_times, 50), 3),
            "router_p95_s": round(percentile(router_times, 95), 3),
            "generation_p50_s": round(percentile(gen_times, 50), 3),
            "generation_p95_s": round(percentile(gen_times, 95), 3),
            "e2e_p50_s": round(percentile(e2e_times, 50), 3),
            "e2e_p95_s": round(percentile(e2e_times, 95), 3),
            "e2e_mean_s": round(statistics.mean(e2e_times), 3),
        })

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== SUMMARY ({args.config_name}) ===")
    print(json.dumps(summary["metrics"], indent=2))
    print(json.dumps(summary["latency"], indent=2))
    print(f"Saved {out_path}")

    if args.answers_out:
        ans_path = REPO_ROOT / args.answers_out
        with open(ans_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(answer_rows[0].keys()))
            writer.writeheader()
            writer.writerows(answer_rows)
        print(f"Saved answers to {ans_path}")


if __name__ == "__main__":
    main()
