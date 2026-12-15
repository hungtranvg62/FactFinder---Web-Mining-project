"""FactFinder Gradio demo app: side-by-side retrieval, RAG claim verification, and results.

Run from the repo root:
    python app/app.py
    python -m app.app
"""

from __future__ import annotations

import html
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr  # noqa: E402

from src.common.data import ROOT, load_corpus, load_labels, load_qrels, load_queries  # noqa: E402
from src.common.evaluate import load_run  # noqa: E402

RUNS_TEST_DIR = ROOT / "runs" / "test"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "report" / "figures"

TOP_K_DISPLAY = 5
TOP_K_RAG = 3

# Preferred display order for methods in the picker and results table.
METHOD_ORDER = [
    "tfidf",
    "bm25",
    "bm25_rm3",
    "lsi",
    "dense_bge",
    "medcpt",
    "splade",
    "rrf",
    "rerank",
    "rerank_ft",
    "linear",
]

METHOD_LABELS = {
    "tfidf": "TF-IDF",
    "bm25": "BM25",
    "bm25_rm3": "BM25 + RM3",
    "lsi": "LSI",
    "dense_bge": "Dense (BGE-base)",
    "medcpt": "MedCPT",
    "splade": "SPLADE",
    "rrf": "RRF (Hybrid)",
    "rerank": "Cross-Encoder Rerank",
    "rerank_ft": "Fine-tuned Rerank",
    "linear": "Linear Fusion",
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


# ---------------------------------------------------------------- environment & data caches

def _load_dotenv() -> None:
    """Load key=value pairs from .env into os.environ without external dependencies."""
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value:
            os.environ.setdefault(key, value)


def _method_sort_key(method: str) -> tuple[int, str]:
    idx = METHOD_ORDER.index(method) if method in METHOD_ORDER else len(METHOD_ORDER)
    return (idx, method)


def discover_test_methods() -> list[str]:
    """List every non-reference method that has a saved run file in runs/test/."""
    if not RUNS_TEST_DIR.exists():
        return []
    methods = [
        p.stem for p in RUNS_TEST_DIR.glob("*.trec") if not p.stem.startswith("ref_")
    ]
    return sorted(methods, key=_method_sort_key)


@lru_cache(maxsize=1)
def get_dataset() -> tuple[dict, dict, dict, dict, dict]:
    corpus = load_corpus()
    test_queries = load_queries("test")
    test_qrels = load_qrels("test")
    test_labels = load_labels("test")
    text_to_qid = {text.strip().lower(): qid for qid, text in test_queries.items()}
    return corpus, test_queries, test_qrels, test_labels, text_to_qid


@lru_cache(maxsize=32)
def get_test_run(method: str) -> dict[str, dict[str, float]]:
    return load_run(RUNS_TEST_DIR / f"{method}.trec")


@lru_cache(maxsize=1)
def get_live_bge():
    """Load BGE model and FAISS index using src/neural/dense_bge.py (no Java needed)."""
    from src.neural.dense_bge import build_index, corpus_vectors, load_model

    model = load_model()
    vectors, doc_ids = corpus_vectors(model, batch_size=32)
    index = build_index(vectors)
    return model, index, doc_ids


@lru_cache(maxsize=1)
def get_live_tfidf():
    """Optional pure-Python live TF-IDF index (no Java needed) if processed corpus exists."""
    from src.common.preprocess import load_processed_corpus
    from src.lexical.tfidf import build_index

    return build_index(load_processed_corpus())


# ---------------------------------------------------------------- claim resolution & retrieval

def resolve_claim(raw_input: str) -> tuple[str, str | None]:
    """Return (claim_text, test_qid_or_None) from raw input or dropdown text."""
    text = (raw_input or "").strip()
    if not text:
        return "", None

    _, test_queries, _, _, text_to_qid = get_dataset()

    # Exact claim ID, e.g. "539"
    if text in test_queries:
        return test_queries[text], text

    # Dropdown format: "[539] Hypoglycemia increases the risk of dementia."
    if text.startswith("[") and "]" in text:
        maybe_id = text[1:text.index("]")].strip()
        if maybe_id in test_queries:
            return test_queries[maybe_id], maybe_id

    # Exact match against a test claim text
    qid = text_to_qid.get(text.lower())
    if qid is not None:
        return test_queries[qid], qid

    return text, None


def top_docs_from_scores(scores: dict[str, float], k: int) -> list[tuple[str, float]]:
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]


def retrieve_live(method: str, claim_text: str, k: int) -> list[tuple[str, float]]:
    if method == "dense_bge":
        from src.neural.dense_bge import search as bge_search

        model, index, doc_ids = get_live_bge()
        hits = bge_search(model, index, doc_ids, {"live": claim_text}, batch_size=1, k=k)["live"]
        return top_docs_from_scores(hits, k)

    if method == "tfidf":
        from src.common.preprocess import tokenize
        from src.lexical.tfidf import search as tfidf_search

        vectorizer, doc_matrix, doc_ids = get_live_tfidf()
        hits, _ = tfidf_search(vectorizer, doc_matrix, doc_ids, {"live": tokenize(claim_text)}, k=k)
        return top_docs_from_scores(hits["live"], k)

    raise NotImplementedError(f"Live search is not enabled for {method}.")


def retrieve_for_method(
    method: str, claim_text: str, qid: str | None, k: int
) -> tuple[list[tuple[str, float]], str | None]:
    """Return ([(doc_id, score), ...], plain_text_note_or_None)."""
    if qid is not None:
        run_path = RUNS_TEST_DIR / f"{method}.trec"
        if not run_path.exists():
            return [], f"Run file not found: {run_path.relative_to(ROOT).as_posix()}"
        run = get_test_run(method)
        return top_docs_from_scores(run.get(qid, {}), k), None

    if method in ("dense_bge", "tfidf"):
        try:
            return retrieve_live(method, claim_text, k), None
        except Exception as exc:
            return [], f"Live search failed for {method}: {exc}"

    return [], (
        "Live search for new claims supports dense_bge (and tfidf) without Java. "
        "Select a SciFact test claim to compare precomputed runs for this method."
    )


# ---------------------------------------------------------------- HTML rendering

def _label_badge(label: str) -> str:
    colors = {
        "SUPPORT": ("#166534", "#dcfce7", "#86efac"),
        "CONTRADICT": ("#991b1b", "#fee2e2", "#fca5a5"),
        "NOT_ENOUGH_INFO": ("#374151", "#f3f4f6", "#d1d5db"),
    }
    fg, bg, border = colors.get(label, ("#374151", "#f3f4f6", "#d1d5db"))
    return (
        f'<span style="display:inline-block;padding:2px 10px;border-radius:999px;'
        f'font-size:12px;font-weight:700;color:{fg};background:{bg};border:1px solid {border};">'
        f"{html.escape(label)}</span>"
    )


def render_abstract_card(
    rank: int, doc_id: str, score: float, doc: dict[str, str], is_relevant: bool
) -> str:
    title = html.escape(doc.get("title") or "(No title)")
    body = html.escape(doc.get("text") or "")
    snippet = body[:360] + ("..." if len(body) > 360 else "")

    border = "2px solid #16a34a" if is_relevant else "1px solid #d1d5db"
    bg = "#f0fdf4" if is_relevant else "#ffffff"
    rel_badge = (
        '<span style="margin-left:auto;padding:2px 8px;border-radius:999px;font-size:11px;'
        'font-weight:700;background:#16a34a;color:#ffffff;">Gold Relevant</span>'
        if is_relevant
        else ""
    )

    body_html = (
        f'<details style="margin-top:6px;font-size:13px;color:#374151;line-height:1.45;">'
        f'<summary style="cursor:pointer;color:#1f2937;">{snippet}</summary>'
        f'<p style="margin-top:8px;color:#111827;">{body}</p></details>'
        if len(body) > 360
        else f'<p style="margin:6px 0 0 0;font-size:13px;color:#374151;line-height:1.45;">{body}</p>'
    )

    return (
        f'<div style="border:{border};background:{bg};border-radius:10px;padding:12px;'
        f'margin-bottom:10px;color:#111827;">'
        f'  <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px;">'
        f'    <span style="font-weight:700;font-size:13px;color:#1d4ed8;">#{rank}</span>'
        f'    <span style="font-size:12px;color:#6b7280;">Doc {html.escape(doc_id)}</span>'
        f'    <span style="font-size:12px;color:#6b7280;">Score: {score:.4f}</span>'
        f"    {rel_badge}"
        f"  </div>"
        f'  <div style="font-weight:600;font-size:14px;color:#111827;line-height:1.35;">{title}</div>'
        f"  {body_html}"
        f"</div>"
    )


def run_search(claim_input: str, selected_methods: list[str]) -> tuple[str, str]:
    claim_text, qid = resolve_claim(claim_input)
    if not claim_text:
        return (
            '<div style="padding:10px;border-radius:8px;background:#fef3c7;color:#92400e;">'
            "Please enter a biomedical claim or choose one from the SciFact test set.</div>",
            "",
        )

    corpus, _, test_qrels, test_labels, _ = get_dataset()
    methods = list(selected_methods or [])
    if not methods:
        methods = ["dense_bge"]

    if qid is not None:
        gold_docs = set(test_qrels.get(qid, {}))
        gold_label = test_labels[qid]["label"]
        status_html = (
            f'<div style="padding:12px 14px;border-radius:10px;background:#eff6ff;'
            f'border:1px solid #bfdbfe;color:#1e3a8a;font-size:14px;">'
            f"<b>SciFact Test Claim #{html.escape(qid)}</b> &nbsp;·&nbsp; "
            f"Gold label: {_label_badge(gold_label)} &nbsp;·&nbsp; "
            f"Gold relevant abstracts: <b>{len(gold_docs)}</b> "
            f"({html.escape(', '.join(sorted(gold_docs)))})<br>"
            f'<span style="color:#1f2937;">"{html.escape(claim_text)}"</span>'
            f"</div>"
        )
    else:
        gold_docs = set()
        if not any(m in ("dense_bge", "tfidf") for m in methods):
            methods = ["dense_bge"] + methods
        status_html = (
            f'<div style="padding:12px 14px;border-radius:10px;background:#f5f3ff;'
            f'border:1px solid #ddd6fe;color:#4c1d95;font-size:14px;">'
            f"<b>Live Search Mode</b> (custom claim — not in SciFact test set). "
            f"Showing live retrieval with <b>dense_bge</b> (and <b>tfidf</b> if selected).<br>"
            f'<span style="color:#1f2937;">"{html.escape(claim_text)}"</span>'
            f"</div>"
        )

    columns_html = []
    for method in methods:
        docs, note = retrieve_for_method(method, claim_text, qid, k=TOP_K_DISPLAY)
        label = METHOD_LABELS.get(method, method)
        hits_in_top5 = sum(1 for doc_id, _ in docs if doc_id in gold_docs)
        hit_summary = (
            f'<span style="font-size:12px;color:#166534;font-weight:600;">'
            f"{hits_in_top5}/{len(gold_docs)} gold in top {TOP_K_DISPLAY}</span>"
            if qid is not None and gold_docs
            else ""
        )

        if note:
            inner = (
                f'<div style="padding:12px;border-radius:8px;background:#f9fafb;'
                f'border:1px dashed #d1d5db;font-size:13px;color:#4b5563;">'
                f"{html.escape(note)}</div>"
            )
        elif not docs:
            inner = '<div style="padding:12px;color:#6b7280;font-size:13px;">No abstracts returned.</div>'
        else:
            inner = "".join(
                render_abstract_card(rank, doc_id, score, corpus[doc_id], doc_id in gold_docs)
                for rank, (doc_id, score) in enumerate(docs, 1)
                if doc_id in corpus
            )

        columns_html.append(
            f'<div style="min-width:0;background:#f8fafc;border:1px solid #e2e8f0;'
            f'border-radius:12px;padding:12px;">'
            f'  <div style="display:flex;justify-content:space-between;align-items:center;'
            f'  margin-bottom:10px;padding-bottom:8px;border-bottom:1px solid #e2e8f0;">'
            f'    <span style="font-weight:700;font-size:15px;color:#0f172a;">'
            f"      {html.escape(label)} <code style='font-size:12px;color:#64748b;'>({html.escape(method)})</code>"
            f"    </span>"
            f"    {hit_summary}"
            f"  </div>"
            f"  {inner}"
            f"</div>"
        )

    grid_html = (
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));'
        'gap:14px;align-items:start;">'
        + "".join(columns_html)
        + "</div>"
    )
    return status_html, grid_html


def run_rag_check(claim_input: str, rag_method: str) -> str:
    claim_text, qid = resolve_claim(claim_input)
    if not claim_text:
        return (
            '<div style="padding:12px;border-radius:10px;background:#fef3c7;color:#92400e;">'
            "Please enter or select a claim before running RAG verification.</div>"
        )

    _load_dotenv()

    try:
        from src.rag.verifier import ClaimVerifier
    except ImportError:
        return (
            '<div style="padding:14px;border-radius:10px;background:#fef3c7;'
            'border:1px solid #fcd34d;color:#92400e;font-size:14px;">'
            "<b>RAG module not available yet:</b> <code>src/rag/verifier.py</code> has not been "
            "merged into this branch yet. Once <code>feature/hung-rag</code> is merged and "
            "<code>DEEPSEEK_API_KEY</code> is set in <code>.env</code>, this button will run "
            "<code>ClaimVerifier().verify(claim, top_3_abstracts)</code> automatically.</div>"
        )

    if not os.environ.get("DEEPSEEK_API_KEY"):
        return (
            '<div style="padding:14px;border-radius:10px;background:#fee2e2;'
            'border:1px solid #fca5a5;color:#991b1b;font-size:14px;">'
            "<b>Missing API key:</b> Please set <code>DEEPSEEK_API_KEY</code> in your local "
            "<code>.env</code> file to run claim verification.</div>"
        )

    method = rag_method or "dense_bge"
    if qid is None and method not in ("dense_bge", "tfidf"):
        method = "dense_bge"

    docs, note = retrieve_for_method(method, claim_text, qid, k=TOP_K_RAG)
    if note or not docs:
        msg = note or "No abstracts were retrieved for this claim."
        return (
            f'<div style="padding:12px;border-radius:10px;background:#fee2e2;color:#991b1b;">'
            f"Could not retrieve top-{TOP_K_RAG} abstracts using <b>{html.escape(method)}</b>: "
            f"{html.escape(msg)}</div>"
        )

    corpus, _, _, test_labels, _ = get_dataset()
    abstracts = [
        {"doc_id": doc_id, "title": corpus[doc_id]["title"], "text": corpus[doc_id]["text"]}
        for doc_id, _ in docs
        if doc_id in corpus
    ]

    try:
        result = ClaimVerifier().verify(claim_text, abstracts)
    except Exception as exc:
        return (
            f'<div style="padding:12px;border-radius:10px;background:#fee2e2;color:#991b1b;">'
            f"<b>RAG verification error:</b> {html.escape(str(exc))}</div>"
        )

    pred_label = str(result.get("label", "NOT_ENOUGH_INFO"))
    explanation = html.escape(str(result.get("explanation", "")))
    evidence = result.get("evidence") or []

    gold_html = ""
    if qid is not None:
        gold_label = test_labels[qid]["label"]
        match_text = "Matches gold" if pred_label == gold_label else "Differs from gold"
        gold_html = f"&nbsp;&nbsp;·&nbsp;&nbsp;Gold: {_label_badge(gold_label)} ({match_text})"

    if evidence:
        ev_items = "".join(
            f'<li style="margin-bottom:6px;"><b>Doc {html.escape(str(item.get("document_id", "")))}:</b> '
            f'"{html.escape(str(item.get("sentence", "")))}"</li>'
            for item in evidence
        )
        ev_html = f'<ul style="margin:6px 0 0 18px;padding:0;font-size:13px;">{ev_items}</ul>'
    else:
        ev_html = '<p style="margin:6px 0 0 0;font-size:13px;color:#6b7280;">No supporting or refuting sentences cited.</p>'

    used_docs = ", ".join(f"{a['doc_id']}" for a in abstracts)
    return (
        f'<div style="padding:14px 16px;border-radius:12px;background:#ffffff;'
        f'border:2px solid #2563eb;color:#111827;">'
        f'  <div style="display:flex;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">'
        f'    <span style="font-weight:700;font-size:15px;">RAG Verdict:</span>'
        f"    {_label_badge(pred_label)}"
        f"    {gold_html}"
        f'    <span style="margin-left:auto;font-size:12px;color:#6b7280;">'
        f"      Retriever: <code>{html.escape(method)}</code> (top {len(abstracts)}: {html.escape(used_docs)})"
        f"    </span>"
        f"  </div>"
        f'  <div style="font-size:14px;line-height:1.5;margin-bottom:10px;">'
        f"    <b>Explanation:</b> {explanation}"
        f"  </div>"
        f'  <div style="font-size:14px;"><b>Evidence sentences:</b>{ev_html}</div>'
        f"</div>"
    )


# ---------------------------------------------------------------- Results & Charts tab

def load_results_data(split: str) -> tuple[list[list], str, list[tuple[str, str]], str]:
    split_dir = RESULTS_DIR / split
    rows = []
    if split_dir.exists():
        for path in sorted(split_dir.glob("*.json")):
            if path.stem.startswith("ref_"):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            method = data.get("method", path.stem)
            if method.startswith("ref_"):
                continue
            mean = data.get("mean", {})
            t_test = data.get("t_test", {})
            p_ndcg = t_test.get("ndcg@10", {}).get("p") if isinstance(t_test, dict) else None
            p_str = f"{p_ndcg:.4f}" if isinstance(p_ndcg, (int, float)) else "baseline / —"
            rows.append(
                [
                    method,
                    round(float(mean.get("ndcg@10", 0.0)), 4),
                    round(float(mean.get("recall@100", 0.0)), 4),
                    round(float(mean.get("mrr@10", 0.0)), 4),
                    round(float(mean.get("map", 0.0)), 4),
                    round(float(mean.get("precision@10", 0.0)), 4),
                    p_str,
                ]
            )

    rows.sort(key=lambda r: r[1], reverse=True)

    # Inline horizontal bar chart (works with zero extra dependencies)
    if rows:
        bar_rows = []
        for r in rows:
            method, ndcg, rec = r[0], r[1], r[2]
            label = METHOD_LABELS.get(method, method)
            bar_rows.append(
                f'<div style="display:grid;grid-template-columns:180px 1fr 1fr;gap:12px;'
                f'align-items:center;margin-bottom:8px;font-size:13px;">'
                f'  <div style="font-weight:600;color:#111827;">{html.escape(label)} '
                f'    <span style="color:#6b7280;font-weight:400;">({html.escape(method)})</span></div>'
                f'  <div style="background:#e5e7eb;border-radius:6px;overflow:hidden;height:22px;position:relative;">'
                f'    <div style="width:{min(ndcg * 100, 100):.1f}%;background:#2563eb;height:100%;"></div>'
                f'    <span style="position:absolute;left:8px;top:2px;font-size:12px;font-weight:600;color:#111827;">'
                f"      NDCG@10: {ndcg:.4f}</span></div>"
                f'  <div style="background:#e5e7eb;border-radius:6px;overflow:hidden;height:22px;position:relative;">'
                f'    <div style="width:{min(rec * 100, 100):.1f}%;background:#16a34a;height:100%;"></div>'
                f'    <span style="position:absolute;left:8px;top:2px;font-size:12px;font-weight:600;color:#111827;">'
                f"      Recall@100: {rec:.4f}</span></div>"
                f"</div>"
            )
        chart_html = (
            f'<div style="padding:14px;border:1px solid #e2e8f0;border-radius:10px;background:#ffffff;">'
            f'<div style="font-weight:700;margin-bottom:10px;color:#0f172a;">'
            f"Retrieval Comparison ({html.escape(split)} split, sorted by NDCG@10)</div>"
            + "".join(bar_rows)
            + "</div>"
        )
    else:
        chart_html = f"<p>No JSON result files found in <code>results/{html.escape(split)}/</code>.</p>"

    # Scan report/figures/ recursively so any pushed EDA or result charts appear automatically
    figures: list[tuple[str, str]] = []
    if FIGURES_DIR.exists():
        for img_path in sorted(FIGURES_DIR.rglob("*")):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                rel = img_path.relative_to(FIGURES_DIR).as_posix()
                figures.append((str(img_path), rel))

    fig_note = (
        f"Showing {len(figures)} figure(s) from `report/figures/`."
        if figures
        else "No image files found in `report/figures/` yet. Any `.png`/`.jpg` charts added there will appear here automatically."
    )
    return rows, chart_html, figures, fig_note


# ---------------------------------------------------------------- Gradio UI

def build_app() -> gr.Blocks:
    methods = discover_test_methods()
    if "dense_bge" not in methods:
        methods.append("dense_bge")

    default_methods = [m for m in ("bm25", "dense_bge") if m in methods] or methods[:2]
    default_rag = "dense_bge" if "dense_bge" in methods else methods[0]

    _, test_queries, _, _, _ = get_dataset()
    test_choices = [
        f"[{qid}] {test_queries[qid]}" for qid in sorted(test_queries, key=int)
    ]

    # Example claims from docs/report-notes.md + 1 live biomedical example
    featured_ids = ["539", "5", "51", "1", "69"]
    examples = [[f"[{qid}] {test_queries[qid]}"] for qid in featured_ids if qid in test_queries]
    examples.append(["Vitamin D supplementation reduces the risk of acute respiratory tract infections."])

    init_rows, init_chart, init_figs, init_fig_note = load_results_data("test")

    with gr.Blocks(title="FactFinder — Scientific Claim Verification") as demo:
        gr.Markdown(
            "# FactFinder: Scientific Claim Verification\n"
            "Compare lexical, neural, fusion, and reranking retrievers on **BEIR SciFact** "
            "(5,183 biomedical abstracts), inspect gold relevant abstracts on the test set, "
            "and verify claims with RAG."
        )

        with gr.Tabs():
            with gr.Tab("Search & Verify Claim"):
                with gr.Row():
                    preset_dropdown = gr.Dropdown(
                        choices=test_choices,
                        value=None,
                        label="Pick a SciFact test claim (300 claims)",
                        filterable=True,
                        scale=3,
                    )

                claim_box = gr.Textbox(
                    label="Claim (full biomedical sentence, or test claim ID)",
                    placeholder="e.g., Hypoglycemia increases the risk of dementia.",
                    lines=2,
                )

                gr.Examples(
                    examples=examples,
                    inputs=[claim_box],
                    label="Quick Demo Examples (5 SciFact test claims + 1 live claim)",
                )

                method_picker = gr.CheckboxGroup(
                    choices=[(f"{METHOD_LABELS.get(m, m)} ({m})", m) for m in methods],
                    value=default_methods,
                    label="Retrieval Methods (shown side by side, top 5 abstracts each)",
                )

                with gr.Row():
                    search_btn = gr.Button("Search Abstracts", variant="primary", scale=2)
                    rag_method_picker = gr.Dropdown(
                        choices=methods,
                        value=default_rag,
                        label="Retriever for RAG (top 3 abstracts)",
                        scale=2,
                    )
                    check_btn = gr.Button("Check Claim (RAG)", variant="secondary", scale=2)

                status_output = gr.HTML()
                rag_output = gr.HTML()
                results_output = gr.HTML()

                preset_dropdown.change(
                    fn=lambda choice: choice or "",
                    inputs=[preset_dropdown],
                    outputs=[claim_box],
                )
                search_btn.click(
                    fn=run_search,
                    inputs=[claim_box, method_picker],
                    outputs=[status_output, results_output],
                )
                claim_box.submit(
                    fn=run_search,
                    inputs=[claim_box, method_picker],
                    outputs=[status_output, results_output],
                )
                check_btn.click(
                    fn=run_rag_check,
                    inputs=[claim_box, rag_method_picker],
                    outputs=[rag_output],
                )

            with gr.Tab("Results & Charts"):
                with gr.Row():
                    split_radio = gr.Radio(
                        choices=["test", "dev"],
                        value="test",
                        label="Evaluation Split",
                        scale=2,
                    )
                    refresh_btn = gr.Button("Refresh Results & Figures", scale=1)

                results_table = gr.Dataframe(
                    headers=[
                        "Method",
                        "NDCG@10",
                        "Recall@100",
                        "MRR@10",
                        "MAP",
                        "Precision@10",
                        "p-value (NDCG@10)",
                    ],
                    value=init_rows,
                    interactive=False,
                    label="Retrieval Metrics (from results/{split}/*.json)",
                )
                bar_chart_html = gr.HTML(value=init_chart)
                figures_note = gr.Markdown(value=init_fig_note)
                figures_gallery = gr.Gallery(
                    value=init_figs,
                    label="Project Figures (report/figures/)",
                    columns=2,
                    height="auto",
                )

                split_radio.change(
                    fn=load_results_data,
                    inputs=[split_radio],
                    outputs=[results_table, bar_chart_html, figures_gallery, figures_note],
                )
                refresh_btn.click(
                    fn=load_results_data,
                    inputs=[split_radio],
                    outputs=[results_table, bar_chart_html, figures_gallery, figures_note],
                )

    return demo


def main() -> None:
    _load_dotenv()
    print("Preloading BGE model and FAISS index for live search...")
    get_live_bge()
    demo = build_app()
    demo.launch()


if __name__ == "__main__":
    main()
