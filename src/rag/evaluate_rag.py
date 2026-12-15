"""RAG claim checking on SciFact (RQ5): does better retrieval give better answers?

For each claim, an LLM reads the abstracts of one input and answers SUPPORT, CONTRADICT or
NOT_ENOUGH_INFO. We compare its answers with the gold labels (accuracy and macro-F1).

Inputs:
    none     no abstracts: the LLM uses only what it knows (lower bound)
    gold     the abstracts the claim cites, from the qrels (upper bound)
    <run>    the top 3 abstracts of runs/{split}/<run>.trec, for example ref_bm25 or dense_bge

Run from the repo root:
    python -m src.rag.evaluate_rag dev --input ref_bm25 --dry-run      # no API calls, shows a prompt
    python -m src.rag.evaluate_rag dev --input ref_bm25 --limit 3      # 3 claims only
    python -m src.rag.evaluate_rag dev --input none gold ref_bm25 dense_bge

Each answer is saved to results/{split}/rag/{input}.jsonl as soon as it arrives, so a stopped
run continues where it stopped. The scores are saved to results/{split}/rag/{input}.json once
every claim has an answer. Run test only once, at the end.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.data import ROOT, SPLITS, load_corpus, load_labels, load_qrels, load_queries  # noqa: E402
from src.common.evaluate import RESULTS_DIR, check_run, load_run  # noqa: E402
from src.rag.prompt import LABELS, build_prompt  # noqa: E402
from src.rag.verifier import ClaimVerifier  # noqa: E402

TOP_K = 3


def _show(path: Path) -> str:
    """The path relative to the repo root when it is inside the repo."""
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def build_inputs(split: str, name: str, top_k: int = TOP_K) -> dict[str, list[dict]]:
    """The abstracts the LLM reads for each claim: {claim_id: [{"doc_id", "title", "text"}]}."""
    claims = load_queries(split)
    if name == "none":
        return {qid: [] for qid in claims}

    if name == "gold":
        qrels = load_qrels(split)
        doc_ids = {qid: sorted(d for d, rel in qrels[qid].items() if rel > 0) for qid in claims}
    else:
        path = ROOT / "runs" / split / f"{name}.trec"
        if not path.exists():
            sys.exit(f"Error: {_show(path)} does not exist.")
        run = load_run(path)
        for warning in check_run(run, split):
            print(f"Warning ({name}): {warning}")
        # Same order as save_run: highest score first, ties broken by doc_id.
        doc_ids = {qid: [d for d, _ in sorted(run.get(qid, {}).items(),
                                               key=lambda x: (-x[1], x[0]))[:top_k]]
                   for qid in claims}

    corpus = load_corpus()
    return {qid: [{"doc_id": d, "title": corpus[d]["title"], "text": corpus[d]["text"]}
                  for d in doc_ids[qid]]
            for qid in claims}


def load_answers(path: Path) -> dict[str, dict]:
    """Answers saved so far. A later line for the same claim replaces an earlier one."""
    answers: dict[str, dict] = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    answers[record["claim_id"]] = record
    return answers


def score(answers: dict[str, dict], gold: dict[str, dict]) -> dict:
    """Accuracy, macro-F1, F1 per label, confusion matrix, and evidence and token counts."""
    qids = sorted(gold, key=int)
    y_true = [gold[q]["label"] for q in qids]
    y_pred = [answers[q]["label"] for q in qids]
    f1s = f1_score(y_true, y_pred, labels=list(LABELS), average=None, zero_division=0)
    n_valid = sum(len(answers[q]["evidence"]) for q in qids)
    n_invalid = sum(len(answers[q]["invalid_evidence"]) for q in qids)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=list(LABELS), average="macro", zero_division=0),
        "f1_per_label": dict(zip(LABELS, map(float, f1s))),
        "confusion_matrix": {
            "labels": list(LABELS),
            "rows_gold_cols_predicted": confusion_matrix(y_true, y_pred, labels=list(LABELS)).tolist(),
        },
        "invalid_labels": sum(answers[q]["invalid_label"] is not None for q in qids),
        "evidence": {
            "valid": n_valid,
            "invalid": n_invalid,
            "invalid_rate": n_invalid / (n_valid + n_invalid) if n_valid + n_invalid else 0.0,
        },
        "models": sorted({answers[q]["model"] for q in qids}),
        "tokens": {
            "prompt": sum(answers[q]["prompt_tokens"] or 0 for q in qids),
            "completion": sum(answers[q]["completion_tokens"] or 0 for q in qids),
            "reasoning": sum(answers[q].get("reasoning_tokens") or 0 for q in qids),
        },
        "answers_with_thinking": sum((answers[q].get("reasoning_tokens") or 0) > 0 for q in qids),
    }


def dry_run(split: str, name: str, inputs: dict[str, list[dict]], claims: dict[str, str]) -> None:
    """Show the first prompt and the prompt size, without calling the LLM."""
    prompts = [build_prompt(claims[q], inputs[q]) for q in claims]
    print(f"--- first prompt ({name}, {split}) ---\n{prompts[0]}\n---")
    chars = sum(map(len, prompts))
    print(f"{len(prompts)} prompts, about {chars / 4 / len(prompts):,.0f} tokens each, "
          f"about {chars / 4:,.0f} tokens in all (4 characters per token).")


def run_input(split: str, name: str, verifier: ClaimVerifier | None, limit: int | None,
              workers: int, top_k: int) -> dict | None:
    """Ask the LLM about every claim not answered yet, then score the input if it is complete."""
    claims = load_queries(split)
    gold = load_labels(split)
    inputs = build_inputs(split, name, top_k)
    if verifier is None:
        dry_run(split, name, inputs, claims)
        return None

    out_dir = RESULTS_DIR / split / "rag"
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{name}.jsonl"
    answers = {q: r for q, r in load_answers(jsonl_path).items() if "error" not in r}
    todo = [q for q in sorted(claims, key=int) if q not in answers]
    if limit is not None:
        todo = todo[:limit]
    print(f"\n[{name}] {split}: {len(answers)} of {len(claims)} claims already done, asking {len(todo)}.")

    def ask(qid: str) -> dict:
        record = {"claim_id": qid, "gold": gold[qid]["label"],
                  "doc_ids": [a["doc_id"] for a in inputs[qid]]}
        t0 = time.perf_counter()
        try:
            record.update(verifier.verify(claims[qid], inputs[qid]))
        except Exception as exc:  # noqa: BLE001 - a bad answer must not stop 300 claims
            from src.rag.llm_client import is_fatal_error
            if is_fatal_error(exc):
                raise
            record["error"] = f"{type(exc).__name__}: {exc}"
        record["seconds"] = round(time.perf_counter() - t0, 2)
        return record

    lock = threading.Lock()
    errors = 0
    with open(jsonl_path, "a", encoding="utf-8", newline="\n") as f, \
            ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(ask, q) for q in todo]
        for n, future in enumerate(as_completed(futures), 1):
            try:
                record = future.result()
            except Exception as exc:  # a wrong key, no credit, a wrong model name
                pool.shutdown(wait=False, cancel_futures=True)
                sys.exit(f"Stopped: {type(exc).__name__}: {exc}\nAnswers so far are saved; run again to continue.")
            with lock:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
            if "error" in record:
                errors += 1
                print(f"  claim {record['claim_id']}: {record['error']}")
            else:
                answers[record["claim_id"]] = record
            if n % 20 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} answered")

    if errors:
        print(f"{errors} claims failed. Run the same command again to retry only those.")
    if len(answers) < len(claims):
        print(f"[{name}] {len(answers)} of {len(claims)} claims done, so no scores are saved yet.")
        return None

    result = {"input": name, "split": split, "claims": len(claims),
              "top_k": top_k if name not in ("none", "gold") else None,
              **score(answers, gold),
              "answers_file": _show(jsonl_path)}
    json_path = out_dir / f"{name}.json"
    with open(json_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(f"Saved {_show(json_path)}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG claim checking on SciFact.")
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--input", nargs="+", required=True,
                        help="none, gold, or run names such as ref_bm25 dense_bge")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="abstracts per claim from a run")
    parser.add_argument("--limit", type=int, help="ask at most this many new claims (for a quick check)")
    parser.add_argument("--workers", type=int, default=4, help="LLM calls at the same time")
    parser.add_argument("--dry-run", action="store_true", help="show a prompt, call no LLM")
    args = parser.parse_args()

    verifier = None if args.dry_run else ClaimVerifier()
    results = [r for name in args.input
               if (r := run_input(args.split, name, verifier, args.limit, args.workers, args.top_k))]

    if results:
        print(f"\nSplit: {args.split}   Model: {', '.join(results[0]['models'])}")
        print(f"{'input':<12}{'accuracy':>10}{'macro_f1':>10}{'bad evidence':>14}")
        for r in results:
            print(f"{r['input']:<12}{r['accuracy']:>10.4f}{r['macro_f1']:>10.4f}"
                  f"{r['evidence']['invalid_rate']:>14.1%}")


if __name__ == "__main__":
    main()
