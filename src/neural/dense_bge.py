"""Dense retrieval with bge-base-en-v1.5 and FAISS (method name: dense_bge).

Run from the repo root (a GPU is much faster, for example on Colab):

    python -m src.neural.dense_bge                     # dev only (default)
    python -m src.neural.dense_bge --splits dev test   # test only for the final run

How it works
    1. Each abstract (title + " " + text, from doc_text) becomes one 768-number vector.
       The vectors are normalized, so the inner product is the cosine similarity.
    2. The vectors go into an exact FAISS index (IndexFlatIP). The corpus is small
       (5,183 abstracts), so no approximate index is needed.
    3. Each claim gets bge's query prefix, becomes a vector, and the index returns
       the top 100 abstracts. They are saved to runs/{split}/dense_bge.trec.

The abstract vectors are saved in indexes/dense_bge/ (not pushed), so the corpus
is encoded only once. Pass --rebuild to encode it again.

Check: on dev, compare with the Pyserini run of the same model:

    python -m src.common.evaluate runs/dev/ref_bge.trec runs/dev/dense_bge.trec
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow `python src/neural/dense_bge.py` as well as `python -m`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import faiss  # noqa: E402
import numpy as np  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from src.common.data import ROOT, SPLITS, doc_text, load_corpus, load_queries  # noqa: E402
from src.common.evaluate import TOP_K, save_run  # noqa: E402

METHOD = "dense_bge"
MODEL_NAME = "BAAI/bge-base-en-v1.5"
# From the bge model card: add this to short queries for retrieval, not to the abstracts.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_LENGTH = 512  # longer abstracts are cut to the first 512 tokens
INDEX_DIR = ROOT / "indexes" / METHOD


def load_model(device: str | None = None) -> SentenceTransformer:
    """bge-base-en-v1.5. Its sentence-transformers config uses the [CLS] vector."""
    model = SentenceTransformer(MODEL_NAME, device=device)
    model.max_seq_length = MAX_LENGTH
    return model


def encode(model: SentenceTransformer, texts: list[str], batch_size: int) -> np.ndarray:
    """Texts to normalized float32 vectors, one row per text."""
    vectors = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=True)
    return vectors.astype(np.float32)


def corpus_vectors(model: SentenceTransformer, batch_size: int,
                   rebuild: bool = False) -> tuple[np.ndarray, list[str]]:
    """Vectors of all abstracts and their doc IDs (same order). Saved after the first run."""
    vec_path = INDEX_DIR / "corpus.npy"
    meta_path = INDEX_DIR / "meta.json"
    meta = {"model": MODEL_NAME, "max_length": MAX_LENGTH}

    if not rebuild and vec_path.exists() and meta_path.exists():
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        if {k: saved.get(k) for k in meta} == meta:
            print(f"Loading saved abstract vectors from {vec_path.relative_to(ROOT).as_posix()}")
            return np.load(vec_path), saved["doc_ids"]
        print("Saved vectors were made with other settings; encoding again.")

    corpus = load_corpus()
    doc_ids = list(corpus)
    print(f"Encoding {len(doc_ids)} abstracts...")
    vectors = encode(model, [doc_text(corpus[d]) for d in doc_ids], batch_size)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(vec_path, vectors)
    meta_path.write_text(json.dumps({**meta, "doc_ids": doc_ids}), encoding="utf-8")
    return vectors, doc_ids


def build_index(vectors: np.ndarray) -> faiss.Index:
    """Exact inner-product index. With normalized vectors this is cosine similarity."""
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def search(model: SentenceTransformer, index: faiss.Index, doc_ids: list[str],
           queries: dict[str, str], batch_size: int, k: int = TOP_K) -> dict[str, dict[str, float]]:
    """Top k abstracts per claim: {claim_id: {doc_id: score}}."""
    qids = list(queries)
    q_vectors = encode(model, [QUERY_PREFIX + queries[q] for q in qids], batch_size)
    scores, rows = index.search(q_vectors, k)
    return {qid: {doc_ids[j]: float(s) for s, j in zip(scores[i], rows[i]) if j != -1}
            for i, qid in enumerate(qids)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Dense retrieval with bge-base-en-v1.5 + FAISS.")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=["dev"],
                        help="claim sets to search (default: dev). Run test only for the final run.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default=None,
                        help="cuda or cpu (default: cuda if available)")
    parser.add_argument("--rebuild", action="store_true",
                        help="encode the abstracts again instead of loading the saved vectors")
    args = parser.parse_args()

    model = load_model(args.device)
    print(f"Model: {MODEL_NAME} on {model.device}")
    vectors, doc_ids = corpus_vectors(model, args.batch_size, args.rebuild)
    index = build_index(vectors)

    for split in args.splits:
        results = search(model, index, doc_ids, load_queries(split), args.batch_size)
        out = ROOT / "runs" / split / f"{METHOD}.trec"
        save_run(results, out, METHOD)
        print(f"Saved {out.relative_to(ROOT).as_posix()} ({len(results)} claims)")


if __name__ == "__main__":
    main()
