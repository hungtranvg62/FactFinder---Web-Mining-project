"""Latent Semantic Indexing (LSI / TruncatedSVD on TF-IDF) on preprocessed SciFact tokens.

Run from the repo root:
    python -m src.lexical.lsi --split dev --tune
    python -m src.lexical.lsi --split dev --k 300
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.data import ROOT, SPLITS  # noqa: E402
from src.common.evaluate import METRICS, TOP_K, evaluate_run, save_run  # noqa: E402
from src.common.preprocess import load_processed_corpus, load_processed_queries  # noqa: E402

METHOD = "lsi"
DEFAULT_K = 800
SEED = 42


def _identity(x):
    return x


def build_tfidf_matrix(corpus: dict[str, list[str]]):
    doc_ids = list(corpus.keys())
    doc_tokens = [corpus[d] for d in doc_ids]

    vectorizer = TfidfVectorizer(
        lowercase=False,
        preprocessor=_identity,
        tokenizer=_identity,
        token_pattern=None,
    )
    doc_tfidf = vectorizer.fit_transform(doc_tokens)
    return vectorizer, doc_tfidf, doc_ids


def build_lsi_index(doc_tfidf, n_components: int, seed: int = SEED):
    max_k = min(doc_tfidf.shape) - 1
    if n_components > max_k:
        raise ValueError(f"k={n_components} must be <= {max_k}")

    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    doc_lsi = svd.fit_transform(doc_tfidf)
    normalize(doc_lsi, norm="l2", copy=False)
    return svd, doc_lsi


def search(
    vectorizer: TfidfVectorizer,
    svd: TruncatedSVD,
    doc_lsi: np.ndarray,
    doc_ids: list[str],
    queries: dict[str, list[str]],
    top_k: int = TOP_K,
) -> tuple[dict[str, dict[str, float]], float]:
    qids = list(queries.keys())
    q_tokens = [queries[q] for q in qids]

    t0 = time.perf_counter()
    q_tfidf = vectorizer.transform(q_tokens)
    q_lsi = svd.transform(q_tfidf)
    normalize(q_lsi, norm="l2", copy=False)
    scores_matrix = q_lsi @ doc_lsi.T
    elapsed = time.perf_counter() - t0

    results: dict[str, dict[str, float]] = {}
    for i, qid in enumerate(qids):
        row = scores_matrix[i]
        if len(row) > top_k:
            top_idx = np.argpartition(row, -top_k)[-top_k:]
            top_idx = top_idx[np.argsort(-row[top_idx])]
        else:
            top_idx = np.argsort(-row)

        results[qid] = {doc_ids[idx]: float(row[idx]) for idx in top_idx}

    ms_per_query = (elapsed / len(qids)) * 1000.0
    return results, ms_per_query


def tune_on_dev(
    vectorizer: TfidfVectorizer,
    doc_tfidf,
    doc_ids: list[str],
    queries: dict[str, list[str]],
    top_k: int = TOP_K,
) -> tuple[int, dict[str, dict[str, float]], float, float]:
    k_grid = [50, 100, 200, 300, 500, 800]

    best_ndcg = -1.0
    best_k = DEFAULT_K
    best_results: dict[str, dict[str, float]] = {}
    best_ms = 0.0
    best_mb = 0.0

    print("\nTuning LSI latent dimensions (k) on dev...")
    print(f"{'k':>6}  {'ndcg@10':>10}  {'recall@100':>10}  {'mrr@10':>10}  {'index_mb':>9}  {'ms/q':>7}")
    for k in k_grid:
        svd, doc_lsi = build_lsi_index(doc_tfidf, n_components=k)
        index_mb = (doc_lsi.nbytes + svd.components_.nbytes) / (1024 ** 2)
        res, ms = search(vectorizer, svd, doc_lsi, doc_ids, queries, top_k=top_k)
        sc = evaluate_run(res, "dev")["mean"]
        print(
            f"{k:>6d}  {sc['ndcg@10']:>10.4f}  {sc['recall@100']:>10.4f}  "
            f"{sc['mrr@10']:>10.4f}  {index_mb:>8.2f}  {ms:>7.2f}"
        )
        if sc["ndcg@10"] > best_ndcg:
            best_ndcg = sc["ndcg@10"]
            best_k = k
            best_results = res
            best_ms = ms
            best_mb = index_mb

    print(f"\nBest LSI on dev: k={best_k} (ndcg@10={best_ndcg:.4f})")
    return best_k, best_results, best_ms, best_mb


def main() -> None:
    parser = argparse.ArgumentParser(description="LSI (TruncatedSVD) retrieval on SciFact.")
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="Number of latent dimensions")
    parser.add_argument("--tune", action="store_true", help="Try several k values on dev only")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()

    if args.tune and args.split != "dev":
        sys.exit("Error: --tune is only allowed on --split dev (never tune on test).")

    corpus = load_processed_corpus()
    queries = load_processed_queries(args.split)
    vectorizer, doc_tfidf, doc_ids = build_tfidf_matrix(corpus)

    if args.tune:
        k, results, ms_per_query, index_mb = tune_on_dev(
            vectorizer, doc_tfidf, doc_ids, queries, top_k=args.top_k
        )
    else:
        k = args.k
        svd, doc_lsi = build_lsi_index(doc_tfidf, n_components=k)
        index_mb = (doc_lsi.nbytes + svd.components_.nbytes) / (1024 ** 2)
        results, ms_per_query = search(
            vectorizer, svd, doc_lsi, doc_ids, queries, top_k=args.top_k
        )

    out_path = ROOT / "runs" / args.split / f"{METHOD}.trec"
    save_run(results, out_path, METHOD, k=args.top_k)

    scores = evaluate_run(results, args.split)
    print(
        f"\n[{METHOD}] split={args.split} (k={k}) | index={index_mb:.2f} MB | "
        f"query={ms_per_query:.2f} ms/claim"
    )
    print("  " + "  ".join(f"{m}: {scores['mean'][m]:.4f}" for m in METRICS))
    print(f"Saved run to {out_path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
