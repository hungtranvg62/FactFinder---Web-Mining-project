"""BM25 retrieval with Pyserini on raw SciFact text, with optional dev tuning.

Run from the repo root:
    python -m src.lexical.bm25 --split dev
    python -m src.lexical.bm25 --split dev --tune
    python -m src.lexical.bm25 --split dev --k1 0.9 --b 0.4
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

os.environ.setdefault("OPENAI_API_KEY", "dummy")
from pyserini.search.lucene import LuceneSearcher  # noqa: E402

from src.common.data import DATA_DIR, ROOT, SPLITS, doc_text, load_corpus, load_queries  # noqa: E402
from src.common.evaluate import METRICS, TOP_K, evaluate_run, save_run  # noqa: E402

METHOD = "bm25"
INDEX_DIR = DATA_DIR / "indexes" / "bm25"
JSONL_DIR = DATA_DIR / "indexes" / "bm25_jsonl"

DEFAULT_K1 = 0.9
DEFAULT_B = 0.4


def ensure_index(rebuild: bool = False) -> Path:
    """Build Lucene index from raw SciFact corpus if missing (includes docvectors for RM3)."""
    if rebuild and INDEX_DIR.exists():
        shutil.rmtree(INDEX_DIR)

    if INDEX_DIR.exists() and any(INDEX_DIR.iterdir()):
        return INDEX_DIR

    corpus = load_corpus()
    JSONL_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = JSONL_DIR / "corpus.jsonl"
    with open(jsonl_path, "w", encoding="utf-8", newline="\n") as f:
        for doc_id, doc in corpus.items():
            row = {"id": doc_id, "contents": doc_text(doc)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "pyserini.index.lucene",
        "--collection", "JsonCollection",
        "--input", str(JSONL_DIR),
        "--index", str(INDEX_DIR),
        "--generator", "DefaultLuceneDocumentGenerator",
        "--threads", "4",
        "--storePositions",
        "--storeDocvectors",
        "--storeRaw",
    ]
    print("Building Pyserini Lucene index...")
    subprocess.run(cmd, check=True)
    return INDEX_DIR


def dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 ** 2)


def search(
    searcher: LuceneSearcher,
    queries: dict[str, str],
    k1: float,
    b: float,
    top_k: int = TOP_K,
) -> tuple[dict[str, dict[str, float]], float]:
    searcher.set_bm25(k1=k1, b=b)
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
    top_k: int = TOP_K,
) -> tuple[float, float, dict[str, dict[str, float]], float]:
    k1_grid = [0.6, 0.9, 1.2, 1.5, 1.8]
    b_grid = [0.2, 0.4, 0.6, 0.75, 0.9]

    best_ndcg = -1.0
    best_params = (DEFAULT_K1, DEFAULT_B)
    best_results = {}
    best_ms = 0.0

    print("\nTuning BM25 (k1, b) on dev...")
    print(f"{'k1':>5}  {'b':>5}  {'ndcg@10':>10}  {'recall@100':>10}  {'mrr@10':>10}")
    for k1 in k1_grid:
        for b in b_grid:
            res, ms = search(searcher, queries, k1=k1, b=b, top_k=top_k)
            sc = evaluate_run(res, "dev")["mean"]
            print(f"{k1:>5.2f}  {b:>5.2f}  {sc['ndcg@10']:>10.4f}  "
                  f"{sc['recall@100']:>10.4f}  {sc['mrr@10']:>10.4f}")
            if sc["ndcg@10"] > best_ndcg:
                best_ndcg = sc["ndcg@10"]
                best_params = (k1, b)
                best_results = res
                best_ms = ms

    print(f"\nBest on dev: k1={best_params[0]}, b={best_params[1]} (ndcg@10={best_ndcg:.4f})")
    return best_params[0], best_params[1], best_results, best_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="BM25 retrieval with Pyserini on SciFact.")
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--k1", type=float, default=DEFAULT_K1)
    parser.add_argument("--b", type=float, default=DEFAULT_B)
    parser.add_argument("--tune", action="store_true", help="Grid-search k1 and b on dev only")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the Lucene index")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()

    if args.tune and args.split != "dev":
        sys.exit("Error: --tune is only allowed on --split dev (never tune on test).")

    index_dir = ensure_index(rebuild=args.rebuild)
    index_mb = dir_size_mb(index_dir)
    searcher = LuceneSearcher(str(index_dir))
    queries = load_queries(args.split)

    if args.tune:
        k1, b, results, ms_per_query = tune_on_dev(searcher, queries, top_k=args.top_k)
    else:
        k1, b = args.k1, args.b
        results, ms_per_query = search(searcher, queries, k1=k1, b=b, top_k=args.top_k)

    out_path = ROOT / "runs" / args.split / f"{METHOD}.trec"
    save_run(results, out_path, METHOD, k=args.top_k)

    scores = evaluate_run(results, args.split)
    print(f"\n[{METHOD}] split={args.split} (k1={k1}, b={b}) | index={index_mb:.2f} MB | "
          f"query={ms_per_query:.2f} ms/claim")
    print("  " + "  ".join(f"{m}: {scores['mean'][m]:.4f}" for m in METRICS))
    print(f"Saved run to {out_path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()