import os

# Pyserini initializes an OpenAI client on import even when only using local Lucene/BM25.
os.environ.setdefault("OPENAI_API_KEY", "dummy")

from tqdm import tqdm
from pyserini.search.lucene import LuceneFlatDenseSearcher, LuceneSearcher

from src.common.data import SPLITS, load_queries
from src.common.evaluate import save_run


def run_search(searcher, method: str) -> None:
    for split in SPLITS:
        queries = load_queries(split)
        results: dict[str, dict[str, float]] = {}
        for qid, text in tqdm(queries.items(), desc=f"{method} [{split}]"):
            hits = searcher.search(text, k=100)
            results[qid] = {hit.docid: float(hit.score) for hit in hits}
        save_run(results, f"runs/{split}/{method}.trec", method)


def main() -> None:
    print("Loading prebuilt BM25 index...")
    bm25_searcher = LuceneSearcher.from_prebuilt_index("beir-v1.0.0-scifact.flat")
    run_search(bm25_searcher, "ref_bm25")

    print("Loading prebuilt BGE index...")
    bge_searcher = LuceneFlatDenseSearcher.from_prebuilt_index(
        "beir-v1.0.0-scifact.bge-base-en-v1.5.flat",
        "BgeBaseEn15",
    )
    run_search(bge_searcher, "ref_bge")


if __name__ == "__main__":
    main()
