"""
Evaluation & Latency Benchmark script for Auto-Expert-AI-Assistant-for-Car-Sales-Diagnostics.
Does NOT modify app.py, notebooks, or FAISS index.
Reads GOOGLE_API_KEY from environment variable or sibling COD-Confirmator/.env (never hardcoded or printed).
Measures:
1. Retrieval quality (Hit@1 and Hit@3 by (source, page) match) on 20 real manual questions.
2. End-to-end latency (router LLM + FAISS similarity_search(k=3) + mechanic LLM, streaming=False).
3. Saves full answers to eval/results_20.csv and summary to eval/auto_expert_summary.json for manual correctness grading.
"""
import argparse
import csv
import json
import os
import statistics
import time
from pathlib import Path

from dotenv import dotenv_values
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

REPO_ROOT = Path(__file__).resolve().parent.parent


def percentile(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] * (c - k) + s[c] * (k - f)


def norm_src(s: str) -> str:
    return (s or "").replace("\\", "/").strip().lower()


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/gemini-3.5-flash-lite")
    parser.add_argument("--skip-llm", action="store_true")
    args = parser.parse_args()

    q_path = REPO_ROOT / "eval" / "questions_20.csv"
    with open(q_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"Loaded {len(rows)} questions from {q_path}")
    print("Loading all-MiniLM-L6-v2 embeddings + FAISS index...")
    t_load0 = time.perf_counter()
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local(
        str(REPO_ROOT / "faiss_index_mechanic"),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    print(f"Index loaded in {time.perf_counter() - t_load0:.2f}s")

    router_llm = None
    mech_llm = None
    if not args.skip_llm:
        api_key = load_api_key()
        if not api_key:
            raise SystemExit("No GOOGLE_API_KEY/GEMINI_API_KEY found.")
        os.environ["GOOGLE_API_KEY"] = api_key
        router_llm = ChatGoogleGenerativeAI(model=args.model, temperature=0, streaming=False)
        mech_llm = ChatGoogleGenerativeAI(model=args.model, temperature=0.3, streaming=False)
        print(f"LLM initialized: {args.model} (streaming=False)")

    hit1_count = 0
    hit3_count = 0
    router_hits = 0
    router_times, retrieval_times, gen_times, e2e_times = [], [], [], []
    out_rows = []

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
                intent = router_llm.invoke(router_prompt).content.strip().upper()
            except Exception as e:
                intent = f"ERR_FALLBACK_MECHANIC({type(e).__name__})"
            t_router = time.perf_counter() - t0
            router_times.append(t_router)
            if "MECHANIC" in intent:
                router_hits += 1

        # Step 2: FAISS Retrieval (k=3, exact match to app.py)
        t0 = time.perf_counter()
        docs = vectorstore.similarity_search(query, k=3)
        t_ret = time.perf_counter() - t0
        retrieval_times.append(t_ret)

        top3_info = []
        matched_pages = []
        for d in docs:
            src = norm_src(d.metadata.get("source", ""))
            pg = d.metadata.get("page")
            top3_info.append(f"{src}:p{pg}")
            matched_pages.append((src, pg))

        hit1 = len(matched_pages) >= 1 and matched_pages[0][0] == gold_src and matched_pages[0][1] == gold_page
        hit3 = any(s == gold_src and p == gold_page for s, p in matched_pages[:3])
        hit1_count += int(hit1)
        hit3_count += int(hit3)

        # Step 3: Mechanic LLM generation (same role/task as app.py)
        answer = ""
        t_gen = 0.0
        if mech_llm is not None:
            context = "\n".join([d.page_content for d in docs])
            prompt = (
                f"Role: Expert Egyptian Mechanic.\n"
                f"Context: {context}\n"
                f"User Complaint: {query}\n"
                f"Task: Explain cause and give 3 solution steps in Egyptian Arabic."
            )
            t0 = time.perf_counter()
            try:
                resp = mech_llm.invoke(prompt)
                answer = resp.content if isinstance(resp.content, str) else str(resp.content)
            except Exception as e:
                answer = f"ERROR: {type(e).__name__}: {str(e)[:200]}"
            t_gen = time.perf_counter() - t0
            gen_times.append(t_gen)

        t_total = t_router + t_ret + t_gen
        e2e_times.append(t_total)

        print(
            f"{qid} | intent={intent:<8} | hit@1={str(hit1):<5} hit@3={str(hit3):<5} | "
            f"rtr={t_router:.2f}s ret={t_ret*1000:.0f}ms gen={t_gen:.2f}s tot={t_total:.2f}s | "
            f"gold={gold_src}:p{gold_page} | top3={top3_info}"
        )

        out_rows.append({
            "id": qid,
            "vehicle": r["vehicle"],
            "question": query,
            "gold_source": r["gold_source"],
            "gold_page": r["gold_page"],
            "gold_answer": r["gold_answer"],
            "router_intent": intent,
            "top3_sources_pages": " | ".join(top3_info),
            "hit_at_1": hit1,
            "hit_at_3": hit3,
            "router_s": round(t_router, 4),
            "retrieval_s": round(t_ret, 4),
            "generation_s": round(t_gen, 4),
            "total_e2e_s": round(t_total, 4),
            "model_answer": answer,
            "manual_correct": "",
            "manual_reason": "",
        })

    out_csv = REPO_ROOT / "eval" / "results_20.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    summary = {
        "model": args.model if not args.skip_llm else "retrieval_only",
        "streaming": False,
        "routing_included": not args.skip_llm,
        "n_questions": len(rows),
        "hit_at_1": f"{hit1_count}/{len(rows)}",
        "hit_at_1_pct": round(100.0 * hit1_count / len(rows), 1),
        "hit_at_3": f"{hit3_count}/{len(rows)}",
        "hit_at_3_pct": round(100.0 * hit3_count / len(rows), 1),
        "router_mechanic_accuracy": f"{router_hits}/{len(rows)}" if not args.skip_llm else None,
        "retrieval_p50_ms": round(percentile(retrieval_times, 50) * 1000, 2),
        "retrieval_p95_ms": round(percentile(retrieval_times, 95) * 1000, 2),
    }
    if not args.skip_llm:
        summary.update({
            "router_p50_s": round(percentile(router_times, 50), 3),
            "router_p95_s": round(percentile(router_times, 95), 3),
            "generation_p50_s": round(percentile(gen_times, 50), 3),
            "generation_p95_s": round(percentile(gen_times, 95), 3),
            "e2e_p50_s": round(percentile(e2e_times, 50), 3),
            "e2e_p95_s": round(percentile(e2e_times, 95), 3),
            "e2e_mean_s": round(statistics.mean(e2e_times), 3),
            "e2e_min_s": round(min(e2e_times), 3),
            "e2e_max_s": round(max(e2e_times), 3),
            "under_4s_count": sum(1 for t in e2e_times if t < 4.0),
            "under_8s_count": sum(1 for t in e2e_times if t < 8.0),
        })

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    (REPO_ROOT / "eval" / "auto_expert_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
