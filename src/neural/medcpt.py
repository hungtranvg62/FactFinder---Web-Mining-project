"""Biomedical dense retrieval with MedCPT and FAISS (method name: medcpt).

Run from the repo root (a GPU is much faster):

    python -m src.neural.medcpt                     # dev only (default)
    python -m src.neural.medcpt --splits dev test   # test only for the final run

How it works (Jin et al., 2023, and the MedCPT model cards)
    1. MedCPT has two encoders that share one vector space: one for claims
       (ncbi/MedCPT-Query-Encoder) and one for abstracts (ncbi/MedCPT-Article-Encoder).
    2. An abstract is given as a [title, abstract] pair, max 512 tokens. This is how
       MedCPT was trained, so here we do not use doc_text (title + " " + text).
    3. A claim is given as plain text, max 64 tokens, with no prefix.
    4. Both encoders use the [CLS] vector (768 numbers). The vectors are NOT
       normalized: MedCPT scores with the raw dot product, and the paper searches
       with the same FAISS index (IndexFlatIP).
    5. The top 100 abstracts per claim are saved to runs/{split}/medcpt.trec.

We use only the MedCPT retriever. MedCPT also has a cross-encoder re-ranker, but
re-ranking is a separate method in this project (src/fusion_rerank/).

The abstract vectors are saved in indexes/medcpt/ (not pushed), so the corpus is
encoded only once. Pass --rebuild to encode it again.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow `python src/neural/medcpt.py` as well as `python -m`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import faiss  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

from src.common.data import ROOT, SPLITS, load_corpus, load_queries  # noqa: E402
from src.common.evaluate import TOP_K, save_run  # noqa: E402
from src.neural.dense_bge import build_index  # noqa: E402

METHOD = "medcpt"
QUERY_MODEL = "ncbi/MedCPT-Query-Encoder"
ARTICLE_MODEL = "ncbi/MedCPT-Article-Encoder"
QUERY_MAX_LENGTH = 64     # from the query encoder's model card
ARTICLE_MAX_LENGTH = 512  # from the article encoder's model card
INDEX_DIR = ROOT / "indexes" / METHOD


def load_encoder(name: str, device: str) -> tuple[AutoTokenizer, AutoModel]:
    """Tokenizer and model in eval mode on the device."""
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(device).eval()
    return tokenizer, model


@torch.inference_mode()
def encode(tokenizer: AutoTokenizer, model: AutoModel, texts: list, max_length: int,
           batch_size: int, device: str, desc: str) -> np.ndarray:
    """[CLS] vectors (float32, not normalized), one row per text.

    `texts` holds strings (claims) or [title, abstract] pairs (abstracts). Texts are
    encoded from shortest to longest, so each batch needs less padding; the rows
    come back in the original order.
    """
    order = sorted(range(len(texts)), key=lambda i: len("".join(texts[i])))
    vectors = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    for start in tqdm(range(0, len(order), batch_size), desc=desc):
        rows = order[start:start + batch_size]
        batch = tokenizer([texts[i] for i in rows], truncation=True, padding=True,
                          max_length=max_length, return_tensors="pt").to(device)
        cls = model(**batch).last_hidden_state[:, 0, :]
        vectors[rows] = cls.float().cpu().numpy()
    return vectors


def corpus_vectors(device: str, batch_size: int,
                   rebuild: bool = False) -> tuple[np.ndarray, list[str]]:
    """Vectors of all abstracts and their doc IDs (same order). Saved after the first run."""
    vec_path = INDEX_DIR / "corpus.npy"
    meta_path = INDEX_DIR / "meta.json"
    meta = {"model": ARTICLE_MODEL, "max_length": ARTICLE_MAX_LENGTH, "input": "[title, abstract]"}

    if not rebuild and vec_path.exists() and meta_path.exists():
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        if {k: saved.get(k) for k in meta} == meta:
            print(f"Loading saved abstract vectors from {vec_path.relative_to(ROOT).as_posix()}")
            return np.load(vec_path), saved["doc_ids"]
        print("Saved vectors were made with other settings; encoding again.")

    corpus = load_corpus()
    doc_ids = list(corpus)
    tokenizer, model = load_encoder(ARTICLE_MODEL, device)
    pairs = [[corpus[d]["title"], corpus[d]["text"]] for d in doc_ids]
    vectors = encode(tokenizer, model, pairs, ARTICLE_MAX_LENGTH, batch_size, device,
                     desc="Abstracts")
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()  # free GPU memory before loading the query encoder

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(vec_path, vectors)
    meta_path.write_text(json.dumps({**meta, "doc_ids": doc_ids}), encoding="utf-8")
    return vectors, doc_ids


def search(tokenizer: AutoTokenizer, model: AutoModel, index: faiss.Index, doc_ids: list[str],
           queries: dict[str, str], batch_size: int, device: str,
           k: int = TOP_K) -> dict[str, dict[str, float]]:
    """Top k abstracts per claim by dot product: {claim_id: {doc_id: score}}."""
    qids = list(queries)
    q_vectors = encode(tokenizer, model, [queries[q] for q in qids], QUERY_MAX_LENGTH,
                       batch_size, device, desc="Claims")
    scores, rows = index.search(q_vectors, k)
    return {qid: {doc_ids[j]: float(s) for s, j in zip(scores[i], rows[i]) if j != -1}
            for i, qid in enumerate(qids)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Dense retrieval with MedCPT + FAISS.")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=["dev"],
                        help="claim sets to search (default: dev). Run test only for the final run.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="cuda or cpu (default: cuda if available)")
    parser.add_argument("--rebuild", action="store_true",
                        help="encode the abstracts again instead of loading the saved vectors")
    args = parser.parse_args()

    print(f"MedCPT on {args.device}")
    vectors, doc_ids = corpus_vectors(args.device, args.batch_size, args.rebuild)
    index = build_index(vectors)

    tokenizer, model = load_encoder(QUERY_MODEL, args.device)
    for split in args.splits:
        results = search(tokenizer, model, index, doc_ids, load_queries(split),
                         args.batch_size, args.device)
        out = ROOT / "runs" / split / f"{METHOD}.trec"
        save_run(results, out, METHOD)
        print(f"Saved {out.relative_to(ROOT).as_posix()} ({len(results)} claims)")


if __name__ == "__main__":
    main()
