"""Score run files against the qrels, and compare methods with a paired t-test.

Run from the repo root:

    python -m src.common.evaluate runs/test/ref_bm25.trec
    python -m src.common.evaluate runs/test/ref_bm25.trec runs/test/ref_bge.trec runs/test/rrf.trec
    python -m src.common.evaluate runs/dev/bm25.trec --save     # also writes results/dev/bm25.json

The split (train, dev or test) comes from the folder of the run file, or from
--split. The FIRST run file is the baseline: every other run is compared to it
with a paired t-test on each metric.

In your own code:

    from src.common.evaluate import save_run, load_run, evaluate_run, paired_t_test

    save_run(results, "runs/dev/bm25.trec", "bm25")   # results = {claim_id: {doc_id: score}}
    scores = evaluate_run(load_run("runs/dev/bm25.trec"), "dev")
    scores["mean"]["ndcg@10"]          # one number for the whole split
    scores["per_claim"]["ndcg@10"]     # {claim_id: score}, for t-tests and error analysis

Metrics (computed with ranx; a claim's correct abstracts are its qrels)
    ndcg@10       main metric: how high the correct abstracts are in the top 10
    recall@100    share of the correct abstracts that are in the top 100
    mrr@10        1 / rank of the first correct abstract, 0 if none is in the top 10
    map           mean average precision over the whole run (the top 100)
    precision@10  share of the top 10 that are correct

Rules
    - The ranking comes from the score column (highest first), not the rank column.
    - A claim of the split that is missing from the run gets 0 on every metric.
    - A claim that is not in the split, or an abstract that is not in the corpus,
      stops the script, because it means the run was made on the wrong data.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path

if __package__ in (None, ""):  # allow `python src/common/evaluate.py` as well as `python -m`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ranx import Qrels, Run, evaluate  # noqa: E402
from scipy import stats  # noqa: E402

from src.common.data import ROOT, SPLITS, load_corpus, load_qrels  # noqa: E402

METRICS = ["ndcg@10", "recall@100", "mrr@10", "map", "precision@10"]
TOP_K = 100
ALPHA = 0.05
RESULTS_DIR = ROOT / "results"

# ranx (through numba) prints a harmless type warning on every call.
warnings.filterwarnings("ignore", module=r"ranx")


# ---------------------------------------------------------------- run files

def save_run(results: dict[str, dict[str, float]], path: str | Path, method: str,
             k: int = TOP_K) -> None:
    """Write {claim_id: {doc_id: score}} as a TREC run file: top k per claim, highest score first.

    Line format: `claim_id Q0 doc_id rank score method`. Ties are broken by doc_id,
    so the same scores always give the same file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for qid in sorted(results, key=int):
            ranked = sorted(results[qid].items(), key=lambda x: (-x[1], x[0]))[:k]
            for rank, (doc_id, score) in enumerate(ranked, 1):
                f.write(f"{qid} Q0 {doc_id} {rank} {float(score):.10g} {method}\n")


def load_run(path: str | Path) -> dict[str, dict[str, float]]:
    """Read a TREC run file into {claim_id: {doc_id: score}}. Stops on a badly formed line."""
    run: dict[str, dict[str, float]] = {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 6:
                raise ValueError(f"{path}:{n}: expected 6 columns "
                                 f"'claim_id Q0 doc_id rank score method', got {len(parts)}")
            qid, _, doc_id, _, score, _ = parts
            docs = run.setdefault(qid, {})
            if doc_id in docs:
                raise ValueError(f"{path}:{n}: abstract {doc_id} appears twice for claim {qid}")
            docs[doc_id] = float(score)
    return run


def check_run(run: dict[str, dict[str, float]], split: str) -> list[str]:
    """Stop if the run does not belong to this split. Return warnings for smaller problems."""
    qrels = load_qrels(split)
    extra = set(run) - set(qrels)
    if extra:
        raise ValueError(f"{len(extra)} claims in the run are not in the {split} split "
                         f"(for example {sorted(extra, key=int)[:3]}). Is this the right split?")

    corpus = load_corpus()
    unknown = {d for docs in run.values() for d in docs if d not in corpus}
    if unknown:
        raise ValueError(f"{len(unknown)} abstracts in the run are not in the corpus "
                         f"(for example {sorted(unknown)[:3]}).")

    notes = []
    missing = set(qrels) - set(run)
    if missing:
        notes.append(f"{len(missing)} of {len(qrels)} {split} claims are missing from the run; "
                     f"they score 0.")
    too_long = sum(len(docs) > TOP_K for docs in run.values())
    if too_long:
        notes.append(f"{too_long} claims have more than {TOP_K} abstracts. Keep the top {TOP_K} "
                     f"so MAP is comparable with the other methods.")
    return notes


# ---------------------------------------------------------------- metrics

def evaluate_run(run: dict[str, dict[str, float]], split: str,
                 metrics: list[str] = METRICS) -> dict:
    """Score a run on a split.

    Returns {"split", "claims", "warnings": [...], "mean": {metric: value},
    "per_claim": {metric: {claim_id: value}}}.
    """
    qrels = load_qrels(split)
    notes = check_run(run, split)

    # ranx cannot hold a claim with no abstracts; make_comparable adds those back with score 0.
    ranx_run = Run.from_dict({qid: docs for qid, docs in run.items() if docs})
    mean = evaluate(Qrels.from_dict(qrels), ranx_run, metrics, make_comparable=True)
    per_claim = {m: {qid: float(ranx_run.scores[m][qid]) for qid in qrels} for m in metrics}
    return {
        "split": split,
        "claims": len(qrels),
        "warnings": notes,
        "mean": {m: float(mean[m]) for m in metrics},
        "per_claim": per_claim,
    }


def paired_t_test(baseline: dict[str, float], other: dict[str, float]) -> tuple[float, float]:
    """Two-sided paired t-test on per-claim scores of the same claims.

    Returns (t, p). t > 0 means `other` is better than `baseline`. If every claim has
    the same score in both runs, there is no difference to test, and it returns (0.0, 1.0).
    """
    if set(baseline) != set(other):
        raise ValueError("The two runs were scored on different claims.")
    qids = sorted(baseline, key=int)
    a = [baseline[q] for q in qids]
    b = [other[q] for q in qids]
    if a == b:
        return 0.0, 1.0
    result = stats.ttest_rel(b, a)
    return float(result.statistic), float(result.pvalue)


# ---------------------------------------------------------------- command line

def _split_of(path: Path, forced: str | None) -> str:
    if forced:
        return forced
    if path.parent.name in SPLITS:
        return path.parent.name
    sys.exit(f"{path}: cannot tell the split. Put the file in runs/{{train,dev,test}}/ "
             f"or pass --split.")


def _save(scores: dict, method: str, path: Path, baseline: str | None, tests: dict) -> Path:
    out = RESULTS_DIR / scores["split"] / f"{method}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"method": method, "run_file": path.as_posix(), **scores}
    if baseline:
        data["t_test"] = {"baseline": baseline, **tests}
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score TREC run files on SciFact. The first file is the baseline for the t-tests.")
    parser.add_argument("runs", nargs="+", type=Path, help="run files, baseline first")
    parser.add_argument("--split", choices=SPLITS, help="default: the folder name of the run files")
    parser.add_argument("--save", action="store_true",
                        help="also write results/{split}/{method}.json for each run")
    args = parser.parse_args()

    splits = {_split_of(p, args.split) for p in args.runs}
    if len(splits) > 1:
        sys.exit(f"All run files must be from one split, got {sorted(splits)}.")
    split = splits.pop()

    names = [p.stem for p in args.runs]
    if len(set(names)) != len(names):
        sys.exit("Two run files have the same name.")

    all_scores = {}
    for path, name in zip(args.runs, names):
        try:
            all_scores[name] = evaluate_run(load_run(path), split)
        except (ValueError, OSError) as e:
            sys.exit(f"{name}: {e}")
        for note in all_scores[name]["warnings"]:
            print(f"Warning ({name}): {note}", file=sys.stderr)

    base = names[0]
    tests = {name: {m: dict(zip(("t", "p"), paired_t_test(all_scores[base]["per_claim"][m],
                                                           all_scores[name]["per_claim"][m])))
                    for m in METRICS}
             for name in names[1:]}

    # Table of mean scores. * marks p < ALPHA against the baseline.
    width = max(len(n) for n in names + ["method"])
    print(f"\nSplit: {split} ({all_scores[base]['claims']} claims)   Baseline: {base}\n")
    print(f"{'method':<{width}}  " + "  ".join(f"{m:>12}" for m in METRICS))
    for name in names:
        cells = []
        for m in METRICS:
            mark = "*" if name in tests and tests[name][m]["p"] < ALPHA else " "
            cells.append(f"{all_scores[name]['mean'][m]:>11.4f}{mark}")
        print(f"{name:<{width}}  " + "  ".join(cells))

    if tests:
        print(f"\n* p < {ALPHA} in a two-sided paired t-test against {base}.")
        print(f"\np-values against {base}:")
        print(f"{'method':<{width}}  " + "  ".join(f"{m:>12}" for m in METRICS))
        for name, by_metric in tests.items():
            cells = []
            for m in METRICS:
                p = by_metric[m]["p"]
                cells.append(f"{'nan' if math.isnan(p) else f'{p:.4f}':>12}")
            print(f"{name:<{width}}  " + "  ".join(cells))

    if args.save:
        print()
        for path, name in zip(args.runs, names):
            out = _save(all_scores[name], name, path,
                        base if name != base else None, tests.get(name, {}))
            print(f"Saved {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
