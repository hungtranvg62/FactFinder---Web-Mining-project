"""Make the preprocessed (lowercase, no stopwords, stemmed) copy of SciFact.

Run once, after `python src/common/data.py`, from the repo root:

    python -m src.common.preprocess

It writes data/processed/corpus.jsonl, data/processed/queries.jsonl and
data/processed/info.json, and prints a fingerprint that must be the same for all
3 members.

Who uses it
    Only the methods that do their own word counting: TF-IDF and LSI (Tuan).
    Pyserini (BM25, RM3) and the neural models (bge, MedCPT, SPLADE) use the RAW
    text from data.py, because they have their own tokenizers.

In your own code:

    from src.common.preprocess import tokenize, load_processed_corpus, load_processed_queries

    corpus  = load_processed_corpus()          # {doc_id: ["obes", "life", "qualiti", ...]}
    queries = load_processed_queries("dev")    # {claim_id: [tokens]}
    tokens  = tokenize("Obesity decreases life quality.")   # a new claim, e.g. in the app
    # -> ['obes', 'decreas', 'life', 'qualiti']

Steps in tokenize(), in this order
    1. Unicode NFKC normalisation (for example the "ﬁ" ligature becomes "fi").
    2. Lowercase.
    3. Split into words: runs of letters, digits and "_". Everything else splits,
       so "IL-6" -> "il", "6" and "don't" -> "don", "t". Greek letters (α, β) are kept.
    4. Remove stopwords (STOPWORDS below).
    5. Porter stemming, the original 1980 algorithm (as in the lecture).
    Numbers are kept, because they matter in biomedical claims (IL-6, p53, 10%).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

if __package__ in (None, ""):  # allow `python src/common/preprocess.py` as well as `python -m`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nltk.stem import PorterStemmer  # noqa: E402

from src.common.data import DATA_DIR, ROOT, SCIFACT_DIR, _read_jsonl, doc_text, load_ids  # noqa: E402

PROCESSED_DIR = DATA_DIR / "processed"
CORPUS_PATH = PROCESSED_DIR / "corpus.jsonl"
QUERIES_PATH = PROCESSED_DIR / "queries.jsonl"
INFO_PATH = PROCESSED_DIR / "info.json"

# NLTK's English stopword list (nltk 3.10, 198 words), without the 45 forms that contain
# an apostrophe: step 3 splits "don't" into "don" + "t", and both are in this list.
# The list is copied here, not downloaded, because NLTK changes it between versions
# (older versions have 179 words) and all 3 members must get exactly the same output.
STOPWORDS = frozenset("""
a about above after again against ain all am an and any are aren as at be because been
before being below between both but by can couldn d did didn do does doesn doing don down
during each few for from further had hadn has hasn have haven having he her here hers
herself him himself his how i if in into is isn it its itself just ll m ma me mightn more
most mustn my myself needn no nor not now o of off on once only or other our ours
ourselves out over own re s same shan she should shouldn so some such t than that the
their theirs them themselves then there these they this those through to too under until
up ve very was wasn we were weren what when where which while who whom why will with won
wouldn y you your yours yourself yourselves
""".split())

_WORD_RE = re.compile(r"\w+")
_STEMMER = PorterStemmer(mode=PorterStemmer.ORIGINAL_ALGORITHM)


@lru_cache(maxsize=None)
def _stem(word: str) -> str:
    return _STEMMER.stem(word)


def tokenize(text: str) -> list[str]:
    """Normalise, lowercase, split, remove stopwords and stem. Use this for every text."""
    text = unicodedata.normalize("NFKC", text).lower()
    return [_stem(w) for w in _WORD_RE.findall(text) if w not in STOPWORDS]


# ---------------------------------------------------------------- build

def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _fingerprint(*paths: Path) -> str:
    h = hashlib.md5()
    for path in paths:
        h.update(path.read_bytes())
    return h.hexdigest()[:8]


def build() -> dict:
    """Preprocess all 5,183 abstracts (title + abstract) and all 1,109 claims, and save them."""
    raw_corpus = _read_jsonl(SCIFACT_DIR / "corpus.jsonl")
    raw_queries = _read_jsonl(SCIFACT_DIR / "queries.jsonl")

    corpus = [{"_id": d["_id"], "tokens": tokenize(doc_text(d))} for d in raw_corpus]
    queries = [{"_id": q["_id"], "tokens": tokenize(q["text"])} for q in raw_queries]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    _write_jsonl(CORPUS_PATH, corpus)
    _write_jsonl(QUERIES_PATH, queries)

    doc_lens = [len(d["tokens"]) for d in corpus]
    query_lens = [len(q["tokens"]) for q in queries]
    info = {
        "steps": "NFKC, lowercase, \\w+ split, NLTK stopwords (153, no apostrophes), "
                 "Porter (original algorithm)",
        "fingerprint": _fingerprint(CORPUS_PATH, QUERIES_PATH),
        "abstracts": len(corpus),
        "claims": len(queries),
        "vocabulary": len({t for d in corpus for t in d["tokens"]}),
        "avg_abstract_tokens": round(sum(doc_lens) / len(doc_lens), 1),
        "avg_claim_tokens": round(sum(query_lens) / len(query_lens), 1),
        "empty_abstracts": sum(n == 0 for n in doc_lens),
        "empty_claims": sum(n == 0 for n in query_lens),
    }
    INFO_PATH.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


# ---------------------------------------------------------------- public loaders

def _need(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.common.preprocess` first.")
    return path


def load_processed_corpus() -> dict[str, list[str]]:
    """All 5,183 abstracts as tokens: {doc_id: [tokens]}. Title and abstract together."""
    return {d["_id"]: d["tokens"] for d in _read_jsonl(_need(CORPUS_PATH))}


def load_processed_queries(split: str) -> dict[str, list[str]]:
    """Claims of a split as tokens: {claim_id: [tokens]}."""
    tokens = {q["_id"]: q["tokens"] for q in _read_jsonl(_need(QUERIES_PATH))}
    return {qid: tokens[qid] for qid in load_ids(split)}


def main() -> None:
    info = build()
    print(f"Abstracts: {info['abstracts']}   Claims: {info['claims']}   "
          f"Vocabulary: {info['vocabulary']} stems")
    print(f"Average tokens: abstract {info['avg_abstract_tokens']}, "
          f"claim {info['avg_claim_tokens']}")
    if info["empty_abstracts"] or info["empty_claims"]:
        print(f"Warning: {info['empty_abstracts']} abstracts and {info['empty_claims']} claims "
              f"have no tokens left.")
    print(f"\nPreprocess fingerprint: {info['fingerprint']}  (must be the same for all 3 members)")
    print(f"Saved to {PROCESSED_DIR.relative_to(ROOT).as_posix()}/")


if __name__ == "__main__":
    main()
