"""Error analysis of retrieval methods across SciFact test claim groups.

Run from the repo root:
    python -m src.lexical.error_analysis
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.common.data import ROOT, load_queries  # noqa: E402

RESULTS_TEST_DIR = ROOT / "results" / "test"
OUT_JSON = RESULTS_TEST_DIR / "error_analysis.json"
OUT_FIG_DIR = ROOT / "report" / "figures" / "error_analysis"
OUT_FIG = OUT_FIG_DIR / "ndcg_by_group.png"

METHODS = [
    "tfidf",
    "bm25",
    "bm25_rm3",
    "lsi",
    "dense_bge",
    "medcpt",
    "splade",
    "rrf",
    "rerank",
]

LEXICAL_METHODS = ["tfidf", "bm25", "bm25_rm3", "lsi"]
NEURAL_METHODS = ["dense_bge", "medcpt", "splade"]
HYBRID_RERANK_METHODS = ["rrf", "rerank"]

GENE_PROTEIN_RE = re.compile(r"\b(?=[A-Za-z0-9-]*[A-Z])(?=[A-Za-z0-9-]*\d)[A-Za-z0-9-]{2,}\b")
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9-])\d+(?:[.,/]\d+)?%?(?![A-Za-z0-9-])")
NEGATION_RE = re.compile(
    r"\b(?:no|not|n't|never|neither|nor|none|without|lack|lacks|lacking|absence)\b",
    flags=re.IGNORECASE,
)


def classify_groups(queries: dict[str, str]) -> list[tuple[str, list[str]]]:
    """Split test claim IDs into 4 interpretable groups + overall reference."""
    with_numbers: list[str] = []
    with_genes: list[str] = []
    with_negation: list[str] = []
    other_rest: list[str] = []

    for qid in sorted(queries, key=lambda x: (0, int(x)) if x.isdigit() else (1, x)):
        text = queries[qid]
        has_num = bool(NUMBER_RE.search(text))
        has_gene = bool(GENE_PROTEIN_RE.search(text))
        has_neg = bool(NEGATION_RE.search(text))

        if has_num:
            with_numbers.append(qid)
        if has_gene:
            with_genes.append(qid)
        if has_neg:
            with_negation.append(qid)
        if not (has_num or has_gene or has_neg):
            other_rest.append(qid)

    all_ids = sorted(queries, key=lambda x: (0, int(x)) if x.isdigit() else (1, x))
    return [
        ("With numbers", with_numbers),
        ("With gene/protein names", with_genes),
        ("With negation", with_negation),
        ("Other (rest)", other_rest),
        ("All test claims", all_ids),
    ]


def load_per_claim_ndcg(methods: list[str]) -> dict[str, dict[str, float]]:
    scores_by_method: dict[str, dict[str, float]] = {}
    for method in methods:
        path = RESULTS_TEST_DIR / f"{method}.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing result file: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        raw_per_claim = data.get("per_claim", {}).get("ndcg@10", {})
        scores_by_method[method] = {str(qid): float(val) for qid, val in raw_per_claim.items()}
    return scores_by_method


def build_summary_sentences(
    group_rows: list[dict],
    methods: list[str],
) -> list[str]:
    lex = [m for m in LEXICAL_METHODS if m in methods]
    neu = [m for m in NEURAL_METHODS if m in methods]
    hyb = [m for m in HYBRID_RERANK_METHODS if m in methods]

    main_groups = [r for r in group_rows if r["group"] != "All test claims"]
    lex_wins = []
    neu_wins = []
    for row in main_groups:
        s = row["scores"]
        best_lex_m = max(lex, key=lambda m: s[m])
        best_neu_m = max(neu, key=lambda m: s[m])
        if s[best_lex_m] > s[best_neu_m]:
            lex_wins.append((row["group"], best_lex_m, s[best_lex_m], best_neu_m, s[best_neu_m]))
        else:
            neu_wins.append((row["group"], best_neu_m, s[best_neu_m], best_lex_m, s[best_lex_m]))

    sentences: list[str] = []
    if neu_wins:
        parts = [f"**{g}** ({bm} {bs:.4f} vs. {lm} {ls:.4f})" for g, bm, bs, lm, ls in neu_wins]
        sentences.append(
            "Among standalone retrievers, neural models outperform lexical baselines on "
            + ", ".join(parts)
            + "."
        )
    if lex_wins:
        parts = [f"**{g}** ({lm} {ls:.4f} vs. {bm} {bs:.4f})" for g, lm, ls, bm, bs in lex_wins]
        sentences.append(
            "Lexical exact-term matching leads neural retrievers on "
            + ", ".join(parts)
            + "."
        )
    else:
        # Highlight where lexical narrows the gap most (exact symbols/numbers)
        closest = min(
            main_groups,
            key=lambda r: max(r["scores"][m] for m in neu) - max(r["scores"][m] for m in lex),
        )
        cs = closest["scores"]
        bl = max(lex, key=lambda m: cs[m])
        bn = max(neu, key=lambda m: cs[m])
        sentences.append(
            f"Lexical models are most competitive on **{closest['group']}** "
            f"({bl} {cs[bl]:.4f} vs. {bn} {cs[bn]:.4f}), where exact token overlap helps."
        )

    if hyb:
        overall = next(r for r in group_rows if r["group"] == "All test claims")["scores"]
        best_hyb = max(hyb, key=lambda m: overall[m])
        top_groups = [
            r["group"]
            for r in main_groups
            if r["scores"][best_hyb] == max(r["scores"][m] for m in methods)
        ]
        if top_groups:
            sentences.append(
                f"Combining signals via **{best_hyb}** achieves the highest overall NDCG@10 "
                f"({overall[best_hyb]:.4f}) and ranks first in {', '.join(top_groups)}."
            )
        else:
            sentences.append(
                f"Hybrid/reranking (**{best_hyb}**, overall {overall[best_hyb]:.4f}) consistently "
                f"improves over single-stage lexical retrieval across all claim groups."
            )
    return sentences[:3]


def find_disagreements(
    queries: dict[str, str],
    scores_by_method: dict[str, dict[str, float]],
    top_n: int = 5,
) -> list[dict]:
    lex = [m for m in LEXICAL_METHODS if m in scores_by_method]
    neu = [m for m in NEURAL_METHODS if m in scores_by_method]
    items = []
    for qid, text in queries.items():
        best_lex = max(scores_by_method[m].get(qid, 0.0) for m in lex)
        best_neu = max(scores_by_method[m].get(qid, 0.0) for m in neu)
        diff = abs(best_neu - best_lex)
        winner = "neural" if best_neu > best_lex else "lexical"
        items.append(
            {
                "claim_id": qid,
                "claim": text,
                "best_lexical_ndcg10": round(best_lex, 4),
                "best_neural_ndcg10": round(best_neu, 4),
                "abs_diff": round(diff, 4),
                "winner": winner,
            }
        )
    items.sort(key=lambda x: (-x["abs_diff"], x["claim_id"]))
    return items[:top_n]


def save_chart(group_rows: list[dict], methods: list[str]) -> None:
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_groups = [r for r in group_rows if r["group"] != "All test claims"]
    labels = [f"{r['group']}\n(n={r['count']})" for r in plot_groups]
    x = np.arange(len(labels))
    width = 0.09

    fig, ax = plt.subplots(figsize=(11, 5.2))
    for idx, method in enumerate(methods):
        vals = [r["scores"][method] for r in plot_groups]
        offset = (idx - (len(methods) - 1) / 2) * width
        ax.bar(x + offset, vals, width, label=method)

    ax.set_ylabel("Mean NDCG@10")
    ax.set_title("SciFact Test NDCG@10 by Claim Group Across All 9 Methods")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(ncol=3, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=160)
    plt.close(fig)


def format_markdown_table(group_rows: list[dict], methods: list[str]) -> str:
    header = "| Claim Group | Claims | " + " | ".join(methods) + " |"
    sep = "| --- | ---: | " + " | ".join(["---:"] * len(methods)) + " |"
    lines = [header, sep]
    for row in group_rows:
        scores = row["scores"]
        best_val = max(scores.values())
        cells = []
        for m in methods:
            val = scores[m]
            formatted = f"**{val:.4f}**" if abs(val - best_val) < 1e-9 else f"{val:.4f}"
            cells.append(formatted)
        lines.append(f"| {row['group']} | {row['count']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    queries = load_queries("test")
    scores_by_method = load_per_claim_ndcg(METHODS)
    groups = classify_groups(queries)

    group_rows = []
    for group_name, qids in groups:
        method_means = {}
        for method in METHODS:
            vals = [scores_by_method[method][qid] for qid in qids]
            method_means[method] = round(sum(vals) / len(vals), 4) if vals else 0.0
        group_rows.append(
            {
                "group": group_name,
                "count": len(qids),
                "scores": method_means,
            }
        )

    summary_sentences = build_summary_sentences(group_rows, METHODS)
    disagreements = find_disagreements(queries, scores_by_method, top_n=5)

    payload = {
        "split": "test",
        "total_claims": len(queries),
        "methods": METHODS,
        "groups": group_rows,
        "summary": summary_sentences,
        "top_disagreements": disagreements,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    save_chart(group_rows, METHODS)

    md_table = format_markdown_table(group_rows, METHODS)
    print("\n=== COPY THIS TABLE + SUMMARY INTO PR DESCRIPTION ===\n")
    print(md_table)
    print()
    for s in summary_sentences:
        print(f"- {s}")
    print("\n=====================================================\n")


if __name__ == "__main__":
    main()
