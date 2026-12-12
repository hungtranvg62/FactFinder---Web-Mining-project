
from src.rag.prompt import (
    build_verification_prompt,
    LABELS
)

from src.rag.llm_client import GeminiClient
import re


class ClaimVerifier:

    def __init__(self, client=None):

        self.client = client or GeminiClient()

    def verify(
        self,
        claim,
        abstracts
    ):
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("Claim cannot be empty")
        if not isinstance(abstracts, list):
            raise ValueError("Abstracts must be a list")

        prompt = build_verification_prompt(
            claim,
            abstracts
        )

        response = self.client.generate_json(
            prompt
        )

        label = str(response.get("label", "")).strip().upper()
        if label == "SUPPORT":
            label = "SUPPORTS"
        elif label == "REFUTE" or label == "REFUTES":
            label = "REFUTES"
        elif label == "NOT_ENOUGH_INFO":
            label = "NOT ENOUGH INFO"

        if label not in LABELS:
            raise ValueError(
                f"Invalid prediction label: {label}"
            )

        explanation = response.get(
            "explanation", ""
        )
        if not isinstance(explanation, str):
            raise ValueError("LLM explanation must be a string")

        evidence = response.get(
            "evidence", []
        )
        if not isinstance(evidence, list):
            raise ValueError("LLM evidence must be a list")

        valid_doc_ids = set()
        valid_sentences = set()
        for item in abstracts:
            if not isinstance(item, dict) or "doc_id" not in item:
                raise ValueError("Each abstract must be an object with a doc_id")
            valid_doc_ids.add(str(item["doc_id"]))

            abstract_text = str(item.get("text", "")).strip()
            if abstract_text:
                valid_sentences.add(abstract_text)
                valid_sentences.update(
                    sentence.strip()
                    for sentence in re.findall(
                        r"[^.!?]+[.!?]?", abstract_text
                    )
                    if sentence.strip()
                )

        # Validate evidence references.
        for item in evidence:
            if not isinstance(item, dict):
                raise ValueError("Evidence item must be an object")

            document_id = str(item.get("document_id", ""))
            if document_id not in valid_doc_ids:
                raise ValueError(
                    "Evidence references an unknown document"
                )

            sentence = str(item.get("sentence", "")).strip()
            if not sentence:
                raise ValueError("Evidence sentence cannot be empty")
            if sentence not in valid_sentences:
                raise ValueError(
                    "Evidence sentence must appear in one of the supplied abstracts"
                )

        return {
            "label": label,
            "explanation": explanation,
            "evidence": evidence
        }