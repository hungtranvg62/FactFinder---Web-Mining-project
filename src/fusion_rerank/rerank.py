
import argparse
import time
from pathlib import Path
from collections import defaultdict

from sentence_transformers import CrossEncoder

from src.common.data import (
    load_corpus,
    load_queries,
    doc_text,
)


DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# --------------------------------------------------
# 1. Load TREC run
# --------------------------------------------------

def load_trec_run(filepath):
    """
    Load BM25 results from a TREC run file.

    Format:
    query_id Q0 doc_id rank score method_name
    """

    runs = defaultdict(list)

    with open(filepath, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split()

            if not parts:
                continue

            if len(parts) != 6:
                raise ValueError(
                    f"Invalid TREC line: {line}"
                )

            qid, _, doc_id, rank, score, _ = parts

            runs[qid].append({
                "doc_id": doc_id,
                "rank": int(rank),
                "score": float(score)
            })

    # Ensure candidates are in their original BM25 order.
    for qid in runs:
        runs[qid].sort(key=lambda x: x["rank"])

        doc_ids = [
            item["doc_id"] for item in runs[qid]
        ]

        if len(doc_ids) != len(set(doc_ids)):
            raise ValueError(
                f"Duplicate documents found for query {qid}"
            )

    return runs


# --------------------------------------------------
# 2. Normalize data
# --------------------------------------------------

def get_query_text(query):
    """Support string or dictionary query objects."""

    if isinstance(query, str):
        return query

    if isinstance(query, dict):
        return query.get("text", "")

    raise TypeError(
        f"Unsupported query type: {type(query)}"
    )


def get_document_text(document):
    """Use the project's shared document text helper."""

    return doc_text(document)


# --------------------------------------------------
# 3. Build Cross-Encoder model
# --------------------------------------------------

def build_model(model_name, device=None):
    print(f"Loading Cross-Encoder: {model_name}")

    kwargs = {}

    if device:
        kwargs["device"] = device

    model = CrossEncoder(
        model_name,
        **kwargs
    )

    return model


# --------------------------------------------------
# 4. Rerank documents
# --------------------------------------------------

def rerank_documents(
    model,
    queries,
    corpus,
    bm25_runs,
    batch_size=16,
    top_k=100
):
    """
    Rerank BM25 candidates using Cross-Encoder.

    Each candidate receives a relevance score
    based on its claim-abstract pair.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    results = {}

    total_time = 0.0

    for qid, candidates in bm25_runs.items():

        if qid not in queries:
            raise KeyError(
                f"Query {qid} not found in dataset"
            )

        query_text = get_query_text(
            queries[qid]
        )
        if not query_text.strip():
            raise ValueError(f"Query {qid} has empty text")

        pairs = []
        valid_candidates = []

        for candidate in candidates:

            doc_id = candidate["doc_id"]

            if doc_id not in corpus:
                raise KeyError(
                    f"Document {doc_id} not found"
                )

            abstract_text = get_document_text(
                corpus[doc_id]
            )

            if not abstract_text.strip():
                raise ValueError(
                    f"Document {doc_id} has empty text"
                )

            pairs.append((
                query_text,
                abstract_text
            ))

            valid_candidates.append(candidate)

        if not pairs:
            results[qid] = []
            print(f"Query {qid}: 0 documents processed")
            continue

        start_time = time.perf_counter()

        scores = model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False
        )
        if hasattr(scores, "tolist"):
            scores = scores.tolist()
        if not isinstance(scores, (list, tuple)):
            scores = [scores]

        if scores and isinstance(scores[0], (list, tuple)):
            scores = [
                item[0] if len(item) == 1 else item
                for item in scores
            ]

        if len(scores) != len(valid_candidates):
            raise ValueError(
                f"Cross-Encoder returned {len(scores)} scores "
                f"for {len(valid_candidates)} candidates"
            )

        elapsed = time.perf_counter() - start_time

        total_time += elapsed

        ranked_documents = []

        for candidate, score in zip(
            valid_candidates,
            scores
        ):
            ranked_documents.append((
                candidate["doc_id"],
                float(score)
            ))

        ranked_documents.sort(
            key=lambda item: (-item[1], item[0])
        )

        results[qid] = ranked_documents[:top_k]

        print(
            f"Query {qid}: "
            f"{len(ranked_documents)} documents "
            f"processed in {elapsed:.3f}s"
        )

    return results, total_time


# --------------------------------------------------
# 5. Save TREC run
# --------------------------------------------------

def save_trec_run(results, output_path):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for qid in sorted(
            results,
            key=lambda x: (0, int(x))
            if x.isdigit()
            else (1, x)
        ):

            documents = results[qid]

            for rank, (doc_id, score) in enumerate(
                documents,
                start=1
            ):

                file.write(
                    f"{qid} Q0 {doc_id} "
                    f"{rank} {score:.8f} rerank\n"
                )

    print(f"\nSaved results: {output_path}")


# --------------------------------------------------
# 6. Main
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="FactFinder Cross-Encoder Reranker"
    )

    parser.add_argument(
        "split",
        choices=["dev", "test", "train"]
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL
    )

    parser.add_argument(
        "--run-file",
        default=None
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=100
    )

    parser.add_argument(
        "--device",
        default=None
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to output TREC run file",
)

    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]

    run_dir = root / "runs" / args.split

    input_file = (
        Path(args.run_file)
        if args.run_file
        else run_dir / "ref_bm25.trec"
    )

    if args.output:
        output_file = Path(args.output)

        if not output_file.is_absolute():
            output_file = root / output_file
    else:
        output_file = run_dir / "rerank.trec"

    output_file.parent.mkdir(parents=True, exist_ok=True)

    if not input_file.exists():
        raise FileNotFoundError(
            f"Input run not found: {input_file}"
        )

    print("=" * 60)
    print("FACTFINDER - CROSS-ENCODER RERANKER")
    print("=" * 60)

    # Load dataset
    print("\n[1/5] Loading dataset...")

    corpus = load_corpus()
    queries = load_queries(args.split)

    print(f"Corpus size: {len(corpus)}")
    print(f"Query count: {len(queries)}")

    # Load BM25 candidates
    print("\n[2/5] Loading BM25 run...")

    bm25_runs = load_trec_run(input_file)

    print(f"Queries in run: {len(bm25_runs)}")

    # Load model
    print("\n[3/5] Loading model...")

    model = build_model(
        args.model,
        args.device
    )

    # Reranking
    print("\n[4/5] Reranking documents...")

    results, total_time = rerank_documents(
        model=model,
        queries=queries,
        corpus=corpus,
        bm25_runs=bm25_runs,
        batch_size=args.batch_size,
        top_k=args.top_k
    )

    # Save
    print("\n[5/5] Saving results...")

    save_trec_run(
        results,
        output_file
    )

    query_count = len(results)

    average_time = (
        total_time / query_count
        if query_count else 0
    )

    print("\n" + "=" * 60)
    print("RERANKING COMPLETED")
    print("=" * 60)

    print(f"Queries processed: {query_count}")
    print(f"Total reranking time: {total_time:.2f}s")
    print(f"Average time/query: {average_time:.4f}s")
    print(f"Output: {output_file}")


if __name__ == "__main__":
    main()
