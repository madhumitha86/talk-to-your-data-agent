"""Pick the model provider from settings: LLM_PROVIDER=anthropic (default) or gemini."""

from __future__ import annotations

import os

from .db import Database

PROVIDERS = ("anthropic", "gemini")
API_KEY_VARS = {"anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY"}


def get_provider() -> str:
    provider = os.getenv("LLM_PROVIDER", "anthropic").strip().lower()
    if provider in ("claude",):
        provider = "anthropic"
    if provider in ("google",):
        provider = "gemini"
    if provider not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER must be one of {PROVIDERS}, got {provider!r}")
    return provider


def model_name(provider: str | None = None) -> str:
    """The model the agent will use, for display and eval reports."""
    provider = provider or get_provider()
    if provider == "gemini":
        from .gemini_agent import DEFAULT_GEMINI_MODEL

        return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    from .agent import DEFAULT_MODEL

    return os.getenv("CLAUDE_MODEL", DEFAULT_MODEL)


def has_api_key(provider: str | None = None) -> bool:
    provider = provider or get_provider()
    if provider == "gemini":
        return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def create_agent(db: Database, provider: str | None = None, model: str | None = None, **kwargs):
    """Build the agent for the chosen provider. Both agents have the same ask() and reset()."""
    provider = provider or get_provider()
    if provider == "gemini":
        from .gemini_agent import GeminiDataAgent  # imported here so Claude-only setups don't need it

        return GeminiDataAgent(db, model=model, **kwargs)
    from .agent import DataAgent

    return DataAgent(db, model=model, **kwargs)


def friendly_error(exc: Exception) -> str:
    """A plain-English explanation of an API error, for the app to show instead of a stack trace."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    text = str(exc).lower()
    if code in (503, 529) or "overloaded" in text or "high demand" in text or "unavailable" in text:
        return ("The AI model is getting a lot of requests right now, and it was still busy after a few "
                "retries. Please wait a minute and ask again.")
    if code == 429 or "rate limit" in text or "resource_exhausted" in text or "quota" in text:
        return ("The API usage limit was reached (on Gemini's free tier this resets every minute and every day). "
                "Please wait a minute and try again.")
    if code in (401, 403) or "api key" in text or "api_key" in text or "authentication" in text:
        return "The API key was not accepted. Check that the key in the app's settings is correct and active."
    if code in (500, 502, 504):
        return "The AI service had a temporary problem. Please try again in a moment."
    return "Something went wrong while answering. Please try again, or rephrase the question."
