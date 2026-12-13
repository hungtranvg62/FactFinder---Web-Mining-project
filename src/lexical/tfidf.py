"""TF-IDF + cosine similarity retrieval on preprocessed SciFact tokens.

Run from the repo root:
    python -m src.lexical.tfidf --split dev
    python -m src.lexical.tfidf --split test
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.data import ROOT, SPLITS  # noqa: E402
from src.common.evaluate import METRICS, TOP_K, evaluate_run, save_run  # noqa: E402
from src.common.preprocess import load_processed_corpus, load_processed_queries  # noqa: E402

METHOD = "tfidf"


def _identity(x):
    return x


def build_index(corpus: dict[str, list[str]], sublinear_tf: bool = False):
    doc_ids = list(corpus.keys())
    doc_tokens = [corpus[d] for d in doc_ids]

    vectorizer = TfidfVectorizer(
        lowercase=False,
        preprocessor=_identity,
        tokenizer=_identity,
        token_pattern=None,
        sublinear_tf=sublinear_tf,
    )
    doc_matrix = vectorizer.fit_transform(doc_tokens)
    return vectorizer, doc_matrix, doc_ids


def search(
    vectorizer: TfidfVectorizer,
    doc_matrix,
    doc_ids: list[str],
    queries: dict[str, list[str]],
    k: int = TOP_K,
) -> tuple[dict[str, dict[str, float]], float]:
    qids = list(queries.keys())
    q_tokens = [queries[q] for q in qids]

    t0 = time.perf_counter()
    q_matrix = vectorizer.transform(q_tokens)
    scores_matrix = (q_matrix @ doc_matrix.T).toarray()
    elapsed = time.perf_counter() - t0

    results: dict[str, dict[str, float]] = {}
    for i, qid in enumerate(qids):
        row = scores_matrix[i]
        if len(row) > k:
            top_idx = np.argpartition(row, -k)[-k:]
            top_idx = top_idx[np.argsort(-row[top_idx])]
        else:
            top_idx = np.argsort(-row)

        results[qid] = {doc_ids[idx]: float(row[idx]) for idx in top_idx if row[idx] > 0.0}

    ms_per_query = (elapsed / len(qids)) * 1000.0
    return results, ms_per_query


def main() -> None:
    parser = argparse.ArgumentParser(description="TF-IDF + cosine retrieval on SciFact.")
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--sublinear-tf", action="store_true", help="Use 1 + log(tf)")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()

    corpus = load_processed_corpus()
    queries = load_processed_queries(args.split)

    t0 = time.perf_counter()
    vectorizer, doc_matrix, doc_ids = build_index(corpus, sublinear_tf=args.sublinear_tf)
    index_time = time.perf_counter() - t0
    index_mb = (doc_matrix.data.nbytes + doc_matrix.indices.nbytes + doc_matrix.indptr.nbytes) / (1024 ** 2)

    results, ms_per_query = search(vectorizer, doc_matrix, doc_ids, queries, k=args.top_k)

    out_path = ROOT / "runs" / args.split / f"{METHOD}.trec"
    save_run(results, out_path, METHOD, k=args.top_k)

    scores = evaluate_run(results, args.split)
    print(f"\n[{METHOD}] split={args.split} | index={index_mb:.2f} MB ({index_time:.2f}s) | "
          f"query={ms_per_query:.2f} ms/claim")
    print("  " + "  ".join(f"{m}: {scores['mean'][m]:.4f}" for m in METRICS))
    print(f"Saved run to {out_path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()