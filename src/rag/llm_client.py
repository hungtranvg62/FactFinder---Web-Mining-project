"""LLM client for RAG claim checking: DeepSeek, through its OpenAI-compatible API.

Settings come from .env in the repo root (see .env.example):
    DEEPSEEK_API_KEY    required
    DEEPSEEK_MODEL      default: deepseek-flash (DeepSeek Flash with thinking, used for our results;
                        deepseek-chat is the same model without thinking)
    DEEPSEEK_BASE_URL   default: https://api.deepseek.com
"""
from __future__ import annotations

import json
import os

import openai
from dotenv import load_dotenv
from openai import OpenAI

from src.common.data import ROOT

DEFAULT_MODEL = "deepseek-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com"


def is_fatal_error(exc: Exception) -> bool:
    """True for errors that a retry cannot fix: a wrong key, no credit left, a wrong model name.

    Rate limits (429) and server errors are retried by the openai library itself.
    """
    return isinstance(exc, openai.APIStatusError) and 400 <= exc.status_code < 500 and exc.status_code != 429


class DeepSeekClient:
    """Sends one prompt and returns the answer as a dict. Temperature 0, so runs can be repeated."""

    def __init__(self, model: str | None = None, max_retries: int = 5, timeout: float = 120.0):
        load_dotenv(ROOT / ".env")
        api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY is empty. Paste your key into .env in the repo root.")
        self.model = model or os.getenv("DEEPSEEK_MODEL", "").strip() or DEFAULT_MODEL
        base_url = os.getenv("DEEPSEEK_BASE_URL", "").strip() or DEFAULT_BASE_URL
        # The openai library retries rate limits, server errors and timeouts, waiting longer each time.
        self.client = OpenAI(api_key=api_key, base_url=base_url,
                             max_retries=max_retries, timeout=timeout)

    def generate_json(self, prompt: str, attempts: int = 3) -> tuple[dict, dict]:
        """Return (answer, info). info has the exact model name and the token counts.

        An empty or badly formed answer is asked again, up to `attempts` times.
        """
        error = ValueError("The LLM gave no answer")
        for _ in range(attempts):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                response_format={"type": "json_object"},
            )
            text = (response.choices[0].message.content or "").strip()
            try:
                answer = json.loads(text)
            except json.JSONDecodeError:
                error = ValueError(f"The LLM did not return JSON: {text[:200]!r}")
                continue
            if not isinstance(answer, dict):
                error = ValueError(f"The LLM returned JSON that is not an object: {text[:200]!r}")
                continue
            usage = response.usage
            details = getattr(usage, "completion_tokens_details", None) if usage else None
            info = {
                "model": response.model,
                "prompt_tokens": usage.prompt_tokens if usage else None,
                "completion_tokens": usage.completion_tokens if usage else None,
                # Hidden thinking tokens (part of completion_tokens). 0 or None: thinking was off.
                # The model name decides it: deepseek-flash thinks, deepseek-chat does not.
                "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details else None,
            }
            return answer, info
        raise error
