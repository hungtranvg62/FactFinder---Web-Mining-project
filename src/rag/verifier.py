"""Check one claim with an LLM, and keep only evidence sentences that really are in the abstracts."""
from __future__ import annotations

from src.rag.prompt import build_prompt, normalize_label


def _squash(text) -> str:
    """Collapse all runs of white space to one space, so line breaks do not break the match."""
    return " ".join(str(text).split())


def check_evidence(evidence, abstracts: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split the LLM's evidence into (valid, invalid).

    An item is valid when its sentence is a substring of the abstract it names (title + text).
    This keeps sentences with decimal numbers such as "P = 0.01" intact. Invalid items are kept
    with a reason, so we can report how often the LLM makes up evidence.
    """
    texts = {str(a["doc_id"]): _squash(f"{a.get('title', '')} {a.get('text', '')}") for a in abstracts}
    valid, invalid = [], []
    if not isinstance(evidence, list):
        return [], [{"item": evidence, "reason": "evidence is not a list"}]
    for item in evidence:
        if not isinstance(item, dict):
            invalid.append({"item": item, "reason": "not an object"})
            continue
        doc_id = str(item.get("document_id", "")).strip()
        sentence = _squash(item.get("sentence", ""))
        if not sentence:
            reason = "empty sentence"
        elif doc_id not in texts:
            reason = "unknown document"
        elif sentence not in texts[doc_id]:
            reason = "sentence not in the abstract"
        else:
            valid.append({"document_id": doc_id, "sentence": sentence})
            continue
        invalid.append({"item": item, "reason": reason})
    return valid, invalid


class ClaimVerifier:
    """Ask the LLM about one claim. `client` needs generate_json(prompt) -> (answer, info)."""

    def __init__(self, client=None):
        if client is None:
            from src.rag.llm_client import DeepSeekClient
            client = DeepSeekClient()
        self.client = client

    def verify(self, claim: str, abstracts: list[dict]) -> dict:
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("The claim is empty")
        answer, info = self.client.generate_json(build_prompt(claim, abstracts))

        raw_label = answer.get("label", "")
        label = normalize_label(raw_label)
        valid, invalid = check_evidence(answer.get("evidence", []), abstracts)
        explanation = answer.get("explanation", "")
        return {
            # An unknown label counts as NOT_ENOUGH_INFO, and is reported in invalid_label.
            "label": label or "NOT_ENOUGH_INFO",
            "invalid_label": None if label else str(raw_label),
            "explanation": explanation if isinstance(explanation, str) else str(explanation),
            "evidence": valid,
            "invalid_evidence": invalid,
            **info,
        }
