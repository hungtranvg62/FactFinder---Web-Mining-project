
from collections import defaultdict
import argparse
from pathlib import Path


def load_trec_run(filepath, top_k=3):
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    results = defaultdict(list)

    with open(filepath, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            parts = line.strip().split()

            if len(parts) != 6:
                raise ValueError(
                    f"{filepath}:{line_number}: expected 6 columns, got {len(parts)}"
                )

            qid = parts[0]
            doc_id = parts[2]
            rank = int(parts[3])

            results[qid].append({
                "doc_id": doc_id,
                "rank": rank
            })

    for qid in results:

        results[qid].sort(
            key=lambda x: x["rank"]
        )

        results[qid] = results[qid][:top_k]

    return results
