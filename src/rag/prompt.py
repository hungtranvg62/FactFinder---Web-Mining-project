"""Prompts and labels for RAG claim checking.

The labels have the same names as load_labels() in src/common/data.py, so predictions and
gold labels can be compared directly. LABEL_ALIASES is the only label mapping in src/rag/.
"""
from __future__ import annotations

import re

LABELS = ("SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO")

# Other names an LLM may use for the same label (after upper case and spaces -> "_").
LABEL_ALIASES = {
    "SUPPORT": "SUPPORT",
    "SUPPORTS": "SUPPORT",
    "SUPPORTED": "SUPPORT",
    "CONTRADICT": "CONTRADICT",
    "CONTRADICTS": "CONTRADICT",
    "CONTRADICTED": "CONTRADICT",
    "REFUTE": "CONTRADICT",
    "REFUTES": "CONTRADICT",
    "REFUTED": "CONTRADICT",
    "NOT_ENOUGH_INFO": "NOT_ENOUGH_INFO",
    "NOT_ENOUGH_INFORMATION": "NOT_ENOUGH_INFO",
    "NEI": "NOT_ENOUGH_INFO",
}


def normalize_label(raw) -> str | None:
    """Map an LLM label to SUPPORT, CONTRADICT or NOT_ENOUGH_INFO. None if it is unknown."""
    key = re.sub(r"[\s\-]+", "_", str(raw).strip().upper())
    return LABEL_ALIASES.get(key)


_ANSWER_FORMAT = """Answer with one json object and nothing else, in this form:
{"label": "SUPPORT", "explanation": "One or two sentences.", "evidence": [{"document_id": "123", "sentence": "An exact sentence."}]}"""


def build_prompt(claim: str, abstracts: list[dict]) -> str:
    """The prompt for one claim. abstracts: [{"doc_id", "title", "text"}]; empty means no retrieval."""
    if not abstracts:
        return f"""You check scientific claims.

CLAIM:
{claim}

No abstracts are given. Use your own scientific knowledge.

Choose one label:
- SUPPORT: you know of scientific evidence that the claim is true.
- CONTRADICT: you know of scientific evidence that the claim is false.
- NOT_ENOUGH_INFO: you do not know enough to decide.

Return an empty evidence list.

{_ANSWER_FORMAT}
"""

    blocks = "\n\n".join(
        f"[{i}] Document ID: {a['doc_id']}\nTitle: {a['title']}\nAbstract: {a['text']}"
        for i, a in enumerate(abstracts, 1)
    )
    return f"""You check scientific claims against research abstracts.

CLAIM:
{claim}

ABSTRACTS:
{blocks}

Choose one label:
- SUPPORT: the abstracts give evidence that the claim is true.
- CONTRADICT: the abstracts give evidence that the claim is false.
- NOT_ENOUGH_INFO: the abstracts do not give enough evidence either way.

Rules:
1. Use only the abstracts above, not your own knowledge.
2. An abstract on the same topic is not enough. It must say something about the claim itself.
3. Copy each evidence sentence word for word from one abstract, and give that abstract's document ID.
4. For NOT_ENOUGH_INFO, return an empty evidence list.

{_ANSWER_FORMAT}
"""
