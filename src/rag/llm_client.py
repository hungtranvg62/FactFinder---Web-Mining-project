
import os
import json

from dotenv import load_dotenv
from google import genai


load_dotenv()


class GeminiClient:

    def __init__(self, model=None):

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing from .env"
            )

        self.model = (
            model
            or os.getenv("GEMINI_MODEL")
        )

        if not self.model:
            raise ValueError(
                "GEMINI_MODEL is missing from .env"
            )

        self.client = genai.Client(
            api_key=api_key
        )

    def generate_json(self, prompt):

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config={
                "response_mime_type": "application/json"
            }
        )

        if not response.text:
            raise ValueError(
                "LLM returned an empty response"
            )

        try:
            return json.loads(response.text)

        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON response: {response.text}"
            ) from exc
