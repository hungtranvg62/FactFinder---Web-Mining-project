import math
from pathlib import Path
from collections import defaultdict
import argparse


def load_trec_run(filepath):
    """Read a TREC run file."""
    runs = defaultdict(list)

    with open(filepath, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            parts = line.strip().split()

            if not parts:
                continue
            if len(parts) != 6:
                raise ValueError(
                    f"{filepath}:{line_number}: expected 6 columns, got {len(parts)}"
                )

            qid, _, doc_id, rank, score, method = parts
            rank_value = int(rank)
            score_value = float(score)
            if rank_value <= 0:
                raise ValueError(
                    f"{filepath}:{line_number}: rank must be positive"
                )
            if not math.isfinite(score_value):
                raise ValueError(
                    f"{filepath}:{line_number}: score must be finite"
                )

            runs[qid].append({
                "doc_id": doc_id,
                "rank": rank_value,
                "score": score_value
            })

    for qid, documents in runs.items():
        documents.sort(key=lambda item: item["rank"])
        doc_ids = [item["doc_id"] for item in documents]
        if len(doc_ids) != len(set(doc_ids)):
            raise ValueError(f"Duplicate documents found for query {qid}")

    return runs


def reciprocal_rank_fusion(
    runs,
    k=60,
    top_k=100
):
    """Fuse multiple ranked retrieval runs."""
    if k < 0:
        raise ValueError("k must be non-negative")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    fused = {}

    query_ids = set()
    for run in runs.values():
        query_ids.update(run.keys())

    for qid in query_ids:
        scores = defaultdict(float)

        for run in runs.values():
            documents = run.get(qid, [])

            for item in documents:
                doc_id = item["doc_id"]
                rank = item["rank"]

                scores[doc_id] += 1 / (k + rank)

        ranked = sorted(
            scores.items(),
            key=lambda x: (-x[1], x[0])
        )

        fused[qid] = ranked[:top_k]

    return fused


def save_trec_run(results, output_path, method_name="rrf"):
    """Save fused results in TREC format."""
    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w", encoding="utf-8") as f:
        for qid in sorted(
            results,
            key=lambda value: (0, int(value)) if value.isdigit() else (1, value),
        ):
            for rank, (doc_id, score) in enumerate(
                results[qid], start=1
            ):
                f.write(
                    f"{qid} Q0 {doc_id} {rank} "
                    f"{score:.8f} {method_name}\n"
                )



def main():
    parser = argparse.ArgumentParser(
        description="Reciprocal Rank Fusion for FactFinder"
    )

    parser.add_argument(
        "--split",
        choices=["dev", "test", "train"],
        default="dev"
    )

    parser.add_argument(
        "--k",
        type=int,
        default=60
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=100
    )

    parser.add_argument(
        "--runs",
        nargs="+",
        default=["ref_bm25", "ref_bge"],
        help="Input run names without .trec"
    )

    parser.add_argument(
        "--name",
        default="rrf",
        help="Output run name"
    )

    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    run_dir = root / "runs" / args.split

    input_runs = {}

    for run_name in args.runs:
        run_path = run_dir / f"{run_name}.trec"

        if not run_path.exists():
            raise FileNotFoundError(
                f"Run file not found: {run_path}"
            )

        input_runs[run_name] = load_trec_run(run_path)

    results = reciprocal_rank_fusion(
        input_runs,
        k=args.k,
        top_k=args.top_k
    )

    output_path = run_dir / f"{args.name}.trec"

    save_trec_run(results, output_path, args.name)

    print(f"RRF completed: {output_path}")
    print(f"Queries processed: {len(results)}")
    print(f"Input runs: {args.runs}")
    print(f"RRF k: {args.k}")

if __name__ == "__main__":
    main()
