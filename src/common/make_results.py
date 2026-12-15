"""Make the final results tables and charts from the saved result files.

Run from the repo root, after every final run was scored with `evaluate.py --save`:

    python -m src.common.make_results               # test split (the final results)
    python -m src.common.make_results --split dev   # dev, only to check settings

Reads
    results/{split}/{method}.json      scores of each method (from src.common.evaluate --save)
    results/{split}/rag/{input}.json   RAG scores (from src.rag.evaluate_rag)
    results/{split}/cost.json          optional: the cost of each method (format below)

Writes
    results/{split}/summary.csv                          all methods and metrics, for slides
    results/{split}/rag/summary.csv                      RAG scores of the 4 inputs
    report/final_report/tables/retrieval_{split}.tex     table rows for the report
    report/final_report/tables/rag_{split}.tex
    report/final_report/tables/cost_{split}.tex
    report/figures/results/ndcg_{split}.png              NDCG@10 bar chart
    report/figures/results/rag_{split}.png               RAG accuracy chart

The t-tests are done again here, all against our own `bm25` run, from the per-claim
scores in the result files. So every p-value has the same baseline.

Cost file (results/{split}/cost.json), filled in by hand after timing each method:

    {
      "hardware": "<CPU model>, <RAM>, <GPU or no GPU>",
      "methods": {
        "bm25":   {"ms_per_claim": 4.1,   "index_mb": 25.3},
        "rerank": {"ms_per_claim": 950.0, "index_mb": null}
      }
    }

    ms_per_claim  search time for one claim in milliseconds, averaged over all claims
                  of the split, without loading the model or the index. For a
                  second-stage method, include the time of its first stage.
    index_mb      size of the index on disk in MB (1 MB = 1,000,000 bytes), or null
                  if the method has no index of its own.
A value missing from the file is "not measured" in the cost table; a null index_mb is "n/a".
The tables never use double dashes (team rule for the report and slides).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow `python src/common/make_results.py` as well as `python -m`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # no window: only write image files
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.common.data import ROOT, SPLITS  # noqa: E402
from src.common.evaluate import ALPHA, METRICS, RESULTS_DIR, paired_t_test  # noqa: E402

BASELINE = "bm25"

# (run name, name in the report, family), in the order of the report.
METHODS = [
    ("tfidf", "TF-IDF", "Lexical"),
    ("bm25", "BM25", "Lexical"),
    ("bm25_rm3", "BM25 + RM3", "Lexical"),
    ("lsi", "LSI", "Lexical"),
    ("dense_bge", "bge-base", "Neural"),
    ("medcpt", "MedCPT", "Neural"),
    ("splade", "SPLADE-v3", "Neural"),
    ("rrf", "RRF (BM25 + bge)", "Second stage"),
    ("rerank", "Cross-encoder reranker", "Second stage"),
]

# (input name, name in the report), from the weakest to the strongest input.
RAG_INPUTS = [
    ("none", "No retrieval (claim only)"),
    ("ref_bm25", "BM25 top 3"),
    ("dense_bge", "bge top 3"),
    ("gold", "Correct abstracts"),
]
RAG_LABELS = ["SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"]

METRIC_HEADERS = {"ndcg@10": "NDCG@10", "recall@100": "R@100", "mrr@10": "MRR@10",
                  "map": "MAP", "precision@10": "P@10"}

TABLES_DIR = ROOT / "report" / "final_report" / "tables"
FIGURES_DIR = ROOT / "report" / "figures" / "results"

# Chart style: the same as the EDA notebook (notebooks/02_eda.ipynb).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e3e3e3"
FAMILY_COLORS = {"Lexical": BLUE, "Neural": ORANGE, "Second stage": AQUA}
BOUND_LOW, BOUND_HIGH = "#bdbdbd", "#7a7a7a"  # the two RAG reference inputs (no retrieval, gold)

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False, "text.color": TEXT, "legend.frameon": False,
})


# ---------------------------------------------------------------- reading

def _show(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def load_retrieval(split: str) -> list[dict]:
    """One row per method that has a result file: names, mean scores and p-values vs. BM25."""
    folder = RESULTS_DIR / split
    base_path = folder / f"{BASELINE}.json"
    if not base_path.exists():
        sys.exit(f"Error: {_show(base_path)} does not exist. Score the BM25 run first.")
    base = json.loads(base_path.read_text(encoding="utf-8"))

    rows = []
    for method, name, family in METHODS:
        path = folder / f"{method}.json"
        if not path.exists():
            print(f"Warning: {_show(path)} does not exist, so {name} is left out.")
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        p_values = {}
        if method != BASELINE:
            for metric in METRICS:
                _, p_values[metric] = paired_t_test(base["per_claim"][metric],
                                                    result["per_claim"][metric])
        rows.append({"method": method, "name": name, "family": family,
                     "mean": result["mean"], "p": p_values})
    return rows


def load_rag(split: str) -> list[dict]:
    """One row per RAG input that has a result file."""
    rows = []
    for name, label in RAG_INPUTS:
        path = RESULTS_DIR / split / "rag" / f"{name}.json"
        if path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
            rows.append({"input": name, "name": label, "accuracy": result["accuracy"],
                         "macro_f1": result["macro_f1"], "f1": result["f1_per_label"]})
    return rows


def load_cost(split: str) -> dict:
    path = RESULTS_DIR / split / "cost.json"
    if not path.exists():
        print(f"Note: {_show(path)} does not exist yet, so the cost table is empty.")
        return {"hardware": None, "methods": {}}
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- formatting

def fmt_p(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def fmt_cost(entry: dict, key: str, digits: int) -> str:
    """A cost cell: the number, "n/a" for a null value, "not measured" if it is missing."""
    if key not in entry:
        return "not measured"
    return "n/a" if entry[key] is None else f"{entry[key]:,.{digits}f}"


def _header_comment(split: str) -> str:
    return (f"% Made by `python -m src.common.make_results --split {split}`. Do not edit by hand:\n"
            f"% change the result files and run the script again.\n")


# ---------------------------------------------------------------- tables

def write_csv(rows: list[dict], cost: dict, split: str) -> Path:
    path = RESULTS_DIR / split / "summary.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "name", "family", *METRICS, "p_ndcg@10_vs_bm25",
                         "ms_per_claim", "index_mb"])
        for r in rows:
            c = cost["methods"].get(r["method"], {})
            writer.writerow([r["method"], r["name"], r["family"],
                             *(f"{r['mean'][m]:.4f}" for m in METRICS),
                             f"{r['p']['ndcg@10']:.2e}" if r["p"] else "",
                             c.get("ms_per_claim", ""), c.get("index_mb", "")])
    return path


def write_rag_csv(rows: list[dict], split: str) -> Path:
    path = RESULTS_DIR / split / "rag" / "summary.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["input", "name", "accuracy", "macro_f1", *(f"f1_{l}" for l in RAG_LABELS)])
        for r in rows:
            writer.writerow([r["input"], r["name"], f"{r['accuracy']:.4f}", f"{r['macro_f1']:.4f}",
                             *(f"{r['f1'][l]:.4f}" for l in RAG_LABELS)])
    return path


def retrieval_table(rows: list[dict], split: str) -> str:
    """The table body (tabular only). The caption and label are in sections/09_results.tex."""
    best = {m: max(r["mean"][m] for r in rows) for m in METRICS}
    lines = [_header_comment(split),
             "\\setlength{\\tabcolsep}{4pt}  % narrower columns, so the table fits the page",
             "\\begin{tabular}{@{}ll" + "r" * len(METRICS) + "r@{}}",
             "\\toprule",
             "Family & Method & " + " & ".join(METRIC_HEADERS[m] for m in METRICS)
             + " & $p$ (NDCG@10) \\\\",
             "\\midrule"]
    previous = None
    for r in rows:
        if previous and r["family"] != previous:
            lines.append("\\addlinespace")
        family = r["family"] if r["family"] != previous else ""
        previous = r["family"]
        cells = []
        for m in METRICS:
            value = f"{r['mean'][m]:.3f}"
            cells.append(f"\\textbf{{{value}}}" if r["mean"][m] == best[m] else value)
        name = r["name"] + (" (baseline)" if r["method"] == BASELINE else "")
        p = fmt_p(r["p"]["ndcg@10"]) if r["p"] else "n/a"
        lines.append(f"{family} & {name} & " + " & ".join(cells) + f" & {p} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def rag_table(rows: list[dict], split: str) -> str:
    best_acc = max(r["accuracy"] for r in rows)
    best_f1 = max(r["macro_f1"] for r in rows)

    def cell(value, best):
        text = f"{value:.3f}"
        return f"\\textbf{{{text}}}" if value == best else text

    lines = [_header_comment(split),
             "\\setlength{\\tabcolsep}{4pt}  % narrower columns, so the table fits the page",
             "\\begin{tabular}{@{}lrrrrr@{}}",
             "\\toprule",
             " & & & \\multicolumn{3}{c}{F1 per label} \\\\",
             "\\cmidrule(l){4-6}",
             "Input & Accuracy & Macro-F1 & SUPPORT & CONTRADICT & NOT ENOUGH INFO \\\\",
             "\\midrule"]
    for r in rows:
        lines.append(f"{r['name']} & {cell(r['accuracy'], best_acc)} & {cell(r['macro_f1'], best_f1)} & "
                     + " & ".join(f"{r['f1'][l]:.3f}" for l in RAG_LABELS) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def cost_table(rows: list[dict], cost: dict, split: str) -> str:
    lines = [_header_comment(split),
             "\\begin{tabular}{@{}llrr@{}}",
             "\\toprule",
             "Family & Method & Time per claim (ms) & Index size (MB) \\\\",
             "\\midrule"]
    previous = None
    for r in rows:
        if previous and r["family"] != previous:
            lines.append("\\addlinespace")
        family = r["family"] if r["family"] != previous else ""
        previous = r["family"]
        c = cost["methods"].get(r["method"], {})
        lines.append(f"{family} & {r['name']} & {fmt_cost(c, 'ms_per_claim', 1)} & "
                     f"{fmt_cost(c, 'index_mb', 1)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    if cost.get("hardware"):
        lines.insert(1, f"% Hardware: {cost['hardware']}")
    return "\n".join(lines)


# ---------------------------------------------------------------- charts

def ndcg_chart(rows: list[dict], split: str) -> Path:
    """Horizontal bars, grouped by family, with a line at the BM25 baseline.

    Only the best method of each family gets a value label (the table has every value);
    methods that are not significantly different from BM25 get "n.s.".
    """
    gap = 0.6  # extra space between families
    y, positions, previous = 0.0, [], None
    for r in rows:
        if previous and r["family"] != previous:
            y += gap
        positions.append(y)
        previous = r["family"]
        y += 1
    scores = [r["mean"]["ndcg@10"] for r in rows]
    best_in_family = {}
    for r in rows:
        f = r["family"]
        if f not in best_in_family or r["mean"]["ndcg@10"] > best_in_family[f]["mean"]["ndcg@10"]:
            best_in_family[f] = r
    base = next(r for r in rows if r["method"] == BASELINE)["mean"]["ndcg@10"]

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.barh(positions, scores, height=0.72, color=[FAMILY_COLORS[r["family"]] for r in rows])
    ax.set_yticks(positions, [r["name"] for r in rows])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 0.92)
    ax.set_xlabel("NDCG@10")

    ax.axvline(base, color=TEXT, linewidth=1)
    ax.text(base, positions[0] - 0.75, f"BM25 baseline {base:.3f}", ha="center", va="bottom",
            fontsize=9, color=TEXT)
    for r, pos, score in zip(rows, positions, scores):
        if r is best_in_family[r["family"]] and r["method"] != BASELINE:
            ax.text(score + 0.008, pos, f"{score:.3f}", va="center", fontsize=9, color=TEXT,
                    fontweight="bold" if score == max(scores) else "normal")
        elif r["p"] and r["p"]["ndcg@10"] >= ALPHA:
            ax.text(score + 0.008, pos, "n.s.", va="center", fontsize=9, color=TEXT_2)
    ax.set_ylim(positions[-1] + 0.6, positions[0] - 1.0)

    best = max(rows, key=lambda r: r["mean"]["ndcg@10"])
    neural = [r for r in rows if r["family"] == "Neural"]
    title = f"{best['name']} is best"
    if neural and all(r["mean"]["ndcg@10"] > base and r["p"]["ndcg@10"] < ALPHA for r in neural):
        title += ", and every neural method beats BM25"
    ax.set_title(title, pad=22)
    ax.text(0, 1.02, f"NDCG@10 on the {split} claims. n.s. = not significantly different from "
            f"BM25 (paired t-test, p ≥ {ALPHA}).", transform=ax.transAxes, fontsize=9,
            color=TEXT_2, va="bottom")
    # The legend goes under the axis, in one row, so it never covers a bar or a label.
    families = [f for f in FAMILY_COLORS if any(r["family"] == f for r in rows)]
    ax.legend(handles=[Patch(color=FAMILY_COLORS[f], label=f) for f in families],
              loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=len(families), fontsize=9)
    return save(fig, f"ndcg_{split}")


def rag_chart(rows: list[dict], split: str) -> Path:
    colors = {"none": BOUND_LOW, "ref_bm25": BLUE, "dense_bge": ORANGE, "gold": BOUND_HIGH}
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    xs = range(len(rows))
    acc = [r["accuracy"] for r in rows]
    ax.bar(xs, acc, width=0.62, color=[colors.get(r["input"], BLUE) for r in rows])
    for x, value in zip(xs, acc):
        ax.text(x, value + 0.015, f"{value:.3f}", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(list(xs), [r["name"].replace(" (", "\n(") for r in rows])
    ax.tick_params(axis="x", length=0, labelcolor=TEXT)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")

    by_input = {r["input"]: r for r in rows}
    title = "RAG accuracy"
    if "none" in by_input and "dense_bge" in by_input:
        title = (f"Retrieved abstracts raise accuracy from {by_input['none']['accuracy']:.2f} "
                 f"to {by_input['dense_bge']['accuracy']:.2f}")
    ax.set_title(title, pad=22)
    ax.text(0, 1.02, f"LLM claim check on the {split} claims, 3 labels. Macro-F1 follows the "
            f"same pattern (see the table).", transform=ax.transAxes, fontsize=9, color=TEXT_2,
            va="bottom")
    return save(fig, f"rag_{split}")


def save(fig, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- command line

def main() -> None:
    parser = argparse.ArgumentParser(description="Make the results tables and charts.")
    parser.add_argument("--split", default="test", choices=[s for s in SPLITS if s != "train"])
    args = parser.parse_args()

    rows = load_retrieval(args.split)
    rag = load_rag(args.split)
    cost = load_cost(args.split)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    written = [write_csv(rows, cost, args.split), ndcg_chart(rows, args.split)]
    for name, text in [("retrieval", retrieval_table(rows, args.split)),
                       ("cost", cost_table(rows, cost, args.split))]:
        path = TABLES_DIR / f"{name}_{args.split}.tex"
        path.write_text(text, encoding="utf-8")
        written.append(path)
    if rag:
        path = TABLES_DIR / f"rag_{args.split}.tex"
        path.write_text(rag_table(rag, args.split), encoding="utf-8")
        written += [write_rag_csv(rag, args.split), path, rag_chart(rag, args.split)]

    print(f"{args.split}: {len(rows)} methods, {len(rag)} RAG inputs. Wrote:")
    for path in written:
        print("  " + _show(path))


if __name__ == "__main__":
    main()
