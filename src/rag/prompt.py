
import json


LABELS = [
    "SUPPORTS",
    "REFUTES",
    "NOT ENOUGH INFO"
]


def build_verification_prompt(
    claim,
    abstracts
):

    evidence_text = ""

    for index, abstract in enumerate(
        abstracts,
        start=1
    ):

        evidence_text += (
            f"\nDOCUMENT {index}\n"
            f"Document ID: {abstract['doc_id']}\n"
            f"Title: {abstract['title']}\n"
            f"Abstract: {abstract['text']}\n"
        )

    if not abstracts:
        evidence_text = (
            "No scientific abstracts were provided."
        )

    prompt = f"""
You are a scientific claim verification assistant.

TASK:
Determine whether the scientific evidence supports,
refutes, or is insufficient to verify the claim.

CLAIM:
{claim}

SCIENTIFIC EVIDENCE:
{evidence_text}

RULES:

1. Use only the provided evidence.
2. Do not invent scientific facts.
3. Distinguish direct evidence from assumptions.
4. SUPPORTS means the evidence supports the claim.
5. REFUTES means the evidence contradicts the claim.
6. NOT ENOUGH INFO means the evidence is insufficient.
7. If no evidence is provided, return NOT ENOUGH INFO.
8. Return only sentences that actually appear in
   the supplied abstracts as evidence.
9. Do not treat absence of evidence as proof
   that the claim is false.

OUTPUT:
Return valid JSON with this structure:

{{
    "label": "SUPPORTS",
    "explanation": "Brief explanation.",
    "evidence": [
        {{
            "document_id": "document ID",
            "sentence": "Exact evidence sentence."
        }}
    ]
}}

Allowed labels:
{json.dumps(LABELS)}
"""

    return prompt
