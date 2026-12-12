
import gradio as gr
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.data import doc_text, load_corpus, load_queries

METHODS = [
    "ref_bm25",
    "ref_bge",
    "rrf",
    "rerank",
]

RUN_DIR = ROOT / "runs"


def load_trec_results(qid, method, split="dev", top_k=10):
    run_file = RUN_DIR / split / f"{method}.trec"
    if not run_file.exists():
        return []

    ranked = []
    seen = set()
    with run_file.open("r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split()
            if len(parts) != 6 or parts[0] != qid:
                continue
            doc_id = parts[2]
            if doc_id not in seen:
                seen.add(doc_id)
                ranked.append({
                    "doc_id": doc_id,
                    "score": float(parts[4]),
                })
    return ranked[:top_k]


def get_claim_id(claim, split="dev"):
    queries = load_queries(split)
    normalized = claim.strip().lower()
    for qid, text in queries.items():
        if str(text).strip().lower() == normalized:
            return qid
    return None


def verify_claim(claim, method):
    if not claim or not claim.strip():
        return "Please enter a scientific claim.", "", []

    qid = get_claim_id(claim)
    if qid is None:
        return "Claim was not found in the dev split.", "", []

    ranked = load_trec_results(qid, method, top_k=3)
    if not ranked:
        return f"No {method}.trec results found for claim {qid}.", "", []

    corpus = load_corpus()
    abstracts = []
    for item in ranked:
        doc_id = item["doc_id"]
        if doc_id in corpus:
            document = corpus[doc_id]
            abstracts.append({
                "doc_id": doc_id,
                "title": document["title"],
                "text": document["text"],
            })

    try:
        from src.rag.verifier import ClaimVerifier
        result = ClaimVerifier().verify(claim, abstracts)
    except Exception as exc:
        return "Verification failed.", str(exc), []

    return (
        result["label"],
        result["explanation"],
        result["evidence"],
    )


def search_claim(claim, method):
    """
    Retrieve abstracts for a claim already present in the dev split.
    """

    if not claim or not claim.strip():
        return "Please enter a scientific claim.", []

    qid = get_claim_id(claim)
    if qid is None:
        return (
            "Claim was not found in the dev split. "
            "Enter one of the 100 dev claims exactly as stored.",
            [],
        )

    ranked = load_trec_results(qid, method, top_k = 5)
    if not ranked:
        return (
            f"No {method}.trec results found for claim {qid}. "
            "Build the method run first.",
            [],
        )

    corpus = load_corpus()
    rows = []
    for rank, item in enumerate(ranked, start=1):
        doc_id = item["doc_id"]
        if doc_id not in corpus:
            continue
        document = corpus[doc_id]
        abstract_text = doc_text(document)
        rows.append([
            rank,
            doc_id,
            item["score"],
            abstract_text,
        ])

    status = f"Retrieved {len(rows)} abstracts for dev claim {qid} using {method}."
    return status, rows


with gr.Blocks(title="FactFinder") as demo:

    gr.Markdown(
        """
        # FactFinder
        ### Scientific Claim Verification

        Enter a scientific claim and select a retrieval method.
        """
    )

    with gr.Row():
        claim_input = gr.Textbox(
            label="Scientific Claim",
            placeholder="Enter your scientific claim here...",
            lines=3,
            scale=4,
        )

        method_picker = gr.Dropdown(
            choices=METHODS,
            value="ref_bm25",
            label="Retrieval Method",
            scale=1,
        )

    search_button = gr.Button(
        "Search",
        variant="primary",
    )

    gr.Markdown("### Search Results")

    status_output = gr.Textbox(
        label="Status",
        interactive=False,
    )

    results_output = gr.Dataframe(
        headers=[
            "Rank",
            "Document ID",
            "Score",
            "Abstract",
        ],
        datatype=[
            "number",
            "str",
            "number",
            "str",
        ],
        value=[],
        interactive=False,
        label="Retrieved Abstracts",
    )

    search_button.click(
        fn=search_claim,
        inputs=[
            claim_input,
            method_picker,
        ],
        outputs=[
            status_output,
            results_output,
        ],
    )

    gr.Markdown("### RAG Claim Verification")
    verify_button = gr.Button(
        "Verify Claim",
        variant="secondary",
    )
    verification_label = gr.Textbox(
        label="Label",
        interactive=False,
    )
    verification_explanation = gr.Textbox(
        label="Explanation",
        interactive=False,
    )
    verification_evidence = gr.JSON(
        label="Evidence",
    )
    verify_button.click(
        fn=verify_claim,
        inputs=[
            claim_input,
            method_picker,
        ],
        outputs=[
            verification_label,
            verification_explanation,
            verification_evidence,
        ],
    )

if __name__ == "__main__":
    demo.launch()
