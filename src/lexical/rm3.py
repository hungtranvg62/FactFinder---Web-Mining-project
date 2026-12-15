"""BM25 + RM3 pseudo-relevance feedback retrieval with Pyserini on SciFact.

Run from the repo root:
    python -m src.lexical.rm3 --split dev
    python -m src.lexical.rm3 --split dev --tune
    python -m src.lexical.rm3 --split dev --k1 0.9 --b 0.4 --fb-terms 10 --fb-docs 10 --weight 0.5
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Pyserini initializes an OpenAI client on import even when only using local Lucene.
os.environ.setdefault("OPENAI_API_KEY", "unused")
from pyserini.search.lucene import LuceneSearcher  # noqa: E402

from src.common.data import ROOT, SPLITS, load_queries  # noqa: E402
from src.common.evaluate import METRICS, TOP_K, evaluate_run, save_run  # noqa: E402
from src.lexical.bm25 import DEFAULT_B, DEFAULT_K1, dir_size_mb, ensure_index  # noqa: E402

METHOD = "bm25_rm3"

# Tuned on dev (Pyserini defaults are 10, 10, and 0.5)
DEFAULT_FB_TERMS = 20
DEFAULT_FB_DOCS = 10
DEFAULT_ORIG_WEIGHT = 0.7


def search(
    searcher: LuceneSearcher,
    queries: dict[str, str],
    k1: float,
    b: float,
    fb_terms: int,
    fb_docs: int,
    orig_weight: float,
    top_k: int = TOP_K,
) -> tuple[dict[str, dict[str, float]], float]:
    searcher.set_bm25(k1, b)
    searcher.set_rm3(fb_terms, fb_docs, orig_weight)
    results: dict[str, dict[str, float]] = {}

    t0 = time.perf_counter()
    for qid, text in queries.items():
        hits = searcher.search(text, k=top_k)
        results[qid] = {hit.docid: float(hit.score) for hit in hits}
    elapsed = time.perf_counter() - t0

    ms_per_query = (elapsed / len(queries)) * 1000.0
    return results, ms_per_query


def tune_on_dev(
    searcher: LuceneSearcher,
    queries: dict[str, str],
    k1: float,
    b: float,
    top_k: int = TOP_K,
) -> tuple[int, int, float, dict[str, dict[str, float]], float]:
    fb_terms_grid = [5, 10, 20]
    fb_docs_grid = [5, 10, 20]
    weight_grid = [0.3, 0.5, 0.7]

    best_ndcg = -1.0
    best_params = (DEFAULT_FB_TERMS, DEFAULT_FB_DOCS, DEFAULT_ORIG_WEIGHT)
    best_results: dict[str, dict[str, float]] = {}
    best_ms = 0.0

    print(f"\nTuning RM3 on dev (base BM25 k1={k1}, b={b})...")
    print(f"{'terms':>5}  {'docs':>5}  {'weight':>6}  {'ndcg@10':>10}  {'recall@100':>10}  {'mrr@10':>10}")
    for fb_terms in fb_terms_grid:
        for fb_docs in fb_docs_grid:
            for weight in weight_grid:
                res, ms = search(
                    searcher, queries, k1, b, fb_terms, fb_docs, weight, top_k=top_k
                )
                sc = evaluate_run(res, "dev")["mean"]
                print(
                    f"{fb_terms:>5d}  {fb_docs:>5d}  {weight:>6.2f}  "
                    f"{sc['ndcg@10']:>10.4f}  {sc['recall@100']:>10.4f}  {sc['mrr@10']:>10.4f}"
                )
                if sc["ndcg@10"] > best_ndcg:
                    best_ndcg = sc["ndcg@10"]
                    best_params = (fb_terms, fb_docs, weight)
                    best_results = res
                    best_ms = ms

    print(
        f"\nBest RM3 on dev: fb_terms={best_params[0]}, fb_docs={best_params[1]}, "
        f"weight={best_params[2]} (ndcg@10={best_ndcg:.4f})"
    )
    return best_params[0], best_params[1], best_params[2], best_results, best_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="BM25 + RM3 retrieval with Pyserini on SciFact.")
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--k1", type=float, default=DEFAULT_K1)
    parser.add_argument("--b", type=float, default=DEFAULT_B)
    parser.add_argument("--fb-terms", type=int, default=DEFAULT_FB_TERMS)
    parser.add_argument("--fb-docs", type=int, default=DEFAULT_FB_DOCS)
    parser.add_argument("--weight", type=float, default=DEFAULT_ORIG_WEIGHT,
                        help="Original query weight (0.0 to 1.0)")
    parser.add_argument("--tune", action="store_true", help="Grid-search RM3 params on dev only")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()

    if args.tune and args.split != "dev":
        sys.exit("Error: --tune is only allowed on --split dev (never tune on test).")

    index_dir = ensure_index(rebuild=False)
    index_mb = dir_size_mb(index_dir)
    searcher = LuceneSearcher(str(index_dir))
    queries = load_queries(args.split)

    if args.tune:
        fb_terms, fb_docs, weight, results, ms_per_query = tune_on_dev(
            searcher, queries, args.k1, args.b, top_k=args.top_k
        )
    else:
        fb_terms, fb_docs, weight = args.fb_terms, args.fb_docs, args.weight
        results, ms_per_query = search(
            searcher, queries, args.k1, args.b, fb_terms, fb_docs, weight, top_k=args.top_k
        )

    out_path = ROOT / "runs" / args.split / f"{METHOD}.trec"
    save_run(results, out_path, METHOD, k=args.top_k)

    scores = evaluate_run(results, args.split)
    print(
        f"\n[{METHOD}] split={args.split} (k1={args.k1}, b={args.b}, terms={fb_terms}, "
        f"docs={fb_docs}, weight={weight}) | index={index_mb:.2f} MB | query={ms_per_query:.2f} ms/claim"
    )
    print("  " + "  ".join(f"{m}: {scores['mean'][m]:.4f}" for m in METRICS))
    print(f"Saved run to {out_path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
