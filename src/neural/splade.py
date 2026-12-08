"""Neural sparse retrieval with SPLADE-v3 (method name: splade).

Run from the repo root (a GPU is much faster):

    python -m src.neural.splade                     # dev only (default)
    python -m src.neural.splade --splits dev test   # test only for the final run

naver/splade-v3 is gated: accept its terms on Hugging Face and log in once
(`hf auth login`) before the first run.

How it works (Lassance et al., 2024)
    1. One model (naver/splade-v3) reads a text and gives a score to every word of
       BERT's vocabulary (30,522 words) at every token position.
    2. The weight of a word is the largest log(1 + ReLU(score)) over all tokens of
       the text (padding ignored). Most weights are 0, so the vector is sparse. Words
       that are not in the text can get a weight too (expansion).
    3. Claims and abstracts use the same model. Abstracts are doc_text
       (title + " " + text), max 512 tokens. Claims are plain text, no prefix.
    4. The score is the dot product of the claim and abstract weights. We keep the
       exact weights; Pyserini rounds them to integers, so its scores differ a little.
    5. The top 100 abstracts per claim are saved to runs/{split}/splade.trec.
       Abstracts that share no weighted word with the claim (score 0) are left out.

The abstract weights are saved in indexes/splade/ (not pushed), so the corpus is
encoded only once. Pass --rebuild to encode it again.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow `python src/neural/splade.py` as well as `python -m`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import sparse  # noqa: E402
from tqdm import tqdm  # noqa: E402
from transformers import AutoModelForMaskedLM, AutoTokenizer  # noqa: E402

from src.common.data import ROOT, SPLITS, doc_text, load_corpus, load_queries  # noqa: E402
from src.common.evaluate import TOP_K, save_run  # noqa: E402

METHOD = "splade"
MODEL_NAME = "naver/splade-v3"
MAX_LENGTH = 512  # BERT's limit; longer abstracts are cut
INDEX_DIR = ROOT / "indexes" / METHOD


def load_model(device: str) -> tuple[AutoTokenizer, AutoModelForMaskedLM]:
    """Tokenizer and masked-language model (it gives the word scores) in eval mode."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForMaskedLM.from_pretrained(MODEL_NAME).to(device).eval()
    return tokenizer, model


@torch.inference_mode()
def encode(tokenizer: AutoTokenizer, model: AutoModelForMaskedLM, texts: list[str],
           batch_size: int, device: str, desc: str) -> sparse.csr_matrix:
    """SPLADE weights, one sparse row of 30,522 words per text.

    Texts are encoded from shortest to longest, so each batch needs less padding;
    the rows come back in the original order.
    """
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    batches = []
    for start in tqdm(range(0, len(order), batch_size), desc=desc):
        rows = order[start:start + batch_size]
        batch = tokenizer([texts[i] for i in rows], truncation=True, padding=True,
                          max_length=MAX_LENGTH, return_tensors="pt").to(device)
        scores = model(**batch).logits                     # (texts, tokens, vocabulary)
        torch.relu_(scores)                                # in place, to save GPU memory
        torch.log1p_(scores)
        scores *= batch["attention_mask"].unsqueeze(-1)    # padding tokens give 0
        weights = scores.max(dim=1).values                 # (texts, vocabulary)
        batches.append(sparse.csr_matrix(weights.float().cpu().numpy()))
    in_sorted_order = sparse.vstack(batches).tocsr()
    return in_sorted_order[np.argsort(order)]


def corpus_weights(tokenizer: AutoTokenizer, model: AutoModelForMaskedLM, device: str,
                   batch_size: int, rebuild: bool = False) -> tuple[sparse.csr_matrix, list[str]]:
    """Weights of all abstracts and their doc IDs (same order). Saved after the first run."""
    mat_path = INDEX_DIR / "corpus.npz"
    meta_path = INDEX_DIR / "meta.json"
    meta = {"model": MODEL_NAME, "max_length": MAX_LENGTH, "input": "doc_text"}

    if not rebuild and mat_path.exists() and meta_path.exists():
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        if {k: saved.get(k) for k in meta} == meta:
            print(f"Loading saved abstract weights from {mat_path.relative_to(ROOT).as_posix()}")
            return sparse.load_npz(mat_path).tocsr(), saved["doc_ids"]
        print("Saved weights were made with other settings; encoding again.")

    corpus = load_corpus()
    doc_ids = list(corpus)
    weights = encode(tokenizer, model, [doc_text(corpus[d]) for d in doc_ids],
                     batch_size, device, desc="Abstracts")

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(mat_path, weights)
    meta_path.write_text(json.dumps({**meta, "doc_ids": doc_ids}), encoding="utf-8")
    return weights, doc_ids


def search(tokenizer: AutoTokenizer, model: AutoModelForMaskedLM, doc_weights: sparse.csr_matrix,
           doc_ids: list[str], queries: dict[str, str], batch_size: int, device: str,
           k: int = TOP_K) -> tuple[dict[str, dict[str, float]], sparse.csr_matrix]:
    """Top k abstracts per claim by dot product, and the claim weights.

    Returns ({claim_id: {doc_id: score}}, claim weight matrix).
    """
    qids = list(queries)
    q_weights = encode(tokenizer, model, [queries[q] for q in qids], batch_size, device,
                       desc="Claims")
    scores = (q_weights @ doc_weights.T).toarray()         # (claims, abstracts), exact
    results = {}
    for i, qid in enumerate(qids):
        top = np.argpartition(-scores[i], k - 1)[:k] if scores.shape[1] > k else np.arange(scores.shape[1])
        results[qid] = {doc_ids[j]: float(scores[i, j]) for j in top if scores[i, j] > 0}
    return results, q_weights


def print_stats(name: str, weights: sparse.csr_matrix) -> None:
    """Average non-zero words per text, and the size of the weights in memory."""
    nonzero = np.diff(weights.indptr)
    size_mb = (weights.data.nbytes + weights.indices.nbytes + weights.indptr.nbytes) / 2**20
    print(f"{name}: {weights.shape[0]} texts, {nonzero.mean():.1f} non-zero words on average "
          f"(min {nonzero.min()}, max {nonzero.max()}), {size_mb:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Neural sparse retrieval with SPLADE-v3.")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=["dev"],
                        help="claim sets to search (default: dev). Run test only for the final run.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="cuda or cpu (default: cuda if available)")
    parser.add_argument("--rebuild", action="store_true",
                        help="encode the abstracts again instead of loading the saved weights")
    args = parser.parse_args()

    print(f"Model: {MODEL_NAME} on {args.device}")
    tokenizer, model = load_model(args.device)
    doc_weights, doc_ids = corpus_weights(tokenizer, model, args.device, args.batch_size,
                                          args.rebuild)
    print_stats("Abstracts", doc_weights)

    for split in args.splits:
        results, q_weights = search(tokenizer, model, doc_weights, doc_ids, load_queries(split),
                                    args.batch_size, args.device)
        print_stats(f"Claims ({split})", q_weights)
        out = ROOT / "runs" / split / f"{METHOD}.trec"
        save_run(results, out, METHOD)
        print(f"Saved {out.relative_to(ROOT).as_posix()} ({len(results)} claims)")


if __name__ == "__main__":
    main()
