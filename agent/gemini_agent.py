"""The same agent loop as agent.py, but with Google Gemini as the model.

It reuses the tools, the system prompt and AgentResult, so the app, the CLI and the eval
work the same whichever provider you pick. Set LLM_PROVIDER=gemini to use it.
"""

from __future__ import annotations

import copy
import os
import random
import time
from typing import Callable

from google import genai
from google.genai import errors, types

from .agent import AgentResult
from .db import Database
from .prompts import SYSTEM_PROMPT
from .tools import TOOLS, ToolExecutor

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
# Lighter model to try when the main one stays busy. Set GEMINI_FALLBACK_MODEL=none to turn it off.
DEFAULT_FALLBACK_MODEL = "gemini-3.5-flash-lite"
# Errors worth retrying: rate limit (429) and temporary server trouble (500, 503 "high demand", 504).
RETRYABLE_CODES = {429, 500, 502, 503, 504}
# CLAUDE_EFFORT / GEMINI_EFFORT values mapped to Gemini's thinking levels.
THINKING_LEVELS = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH"}
# Finish reasons that mean Gemini stopped without a usable answer.
BLOCKED = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"}


def gemini_tools() -> list[types.Tool]:
    """Turn the Anthropic-style tool definitions in tools.py into Gemini function declarations."""
    declarations = []
    for tool in TOOLS:
        schema = copy.deepcopy(tool["input_schema"])
        schema.pop("additionalProperties", None)
        declarations.append(
            types.FunctionDeclaration(
                name=tool["name"], description=tool["description"], parameters_json_schema=schema
            )
        )
    return [types.Tool(function_declarations=declarations)]


class GeminiDataAgent:
    def __init__(
        self,
        db: Database,
        client: genai.Client | None = None,
        model: str | None = None,
        effort: str | None = None,
        max_turns: int = 12,
        fallback_model: str | None = None,
        max_attempts: int | None = None,
        base_delay: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.db = db
        self.client = client or genai.Client()  # reads GEMINI_API_KEY (or GOOGLE_API_KEY)
        self.model = model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        fallback = fallback_model if fallback_model is not None else os.getenv("GEMINI_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL)
        self.fallback_model = None if fallback.strip().lower() in ("", "none", self.model) else fallback.strip()
        self.max_attempts = max_attempts or int(os.getenv("GEMINI_MAX_ATTEMPTS", "3"))
        self.base_delay = base_delay
        self.sleep = sleep
        self.effort = (effort or os.getenv("GEMINI_EFFORT") or os.getenv("CLAUDE_EFFORT") or "medium").lower()
        self.max_turns = max_turns
        self.config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT.format(
                dialect=db.dialect, db_name=db.name, schema=db.schema_summary()
            ),
            tools=gemini_tools(),
            # We run the tools ourselves, so the loop matches the Claude version step for step.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            thinking_config=types.ThinkingConfig(thinking_level=THINKING_LEVELS.get(self.effort, "MEDIUM")),
            max_output_tokens=16000,
        )
        self.contents: list[types.Content] = []  # conversation so far, so follow-up questions work

    def reset(self) -> None:
        self.contents = []

    def ask(self, question: str, on_step: Callable[[str, dict], None] | None = None) -> AgentResult:
        """Answer one question. `on_step(kind, data)` is called as the agent works, for live UI updates."""
        executor = ToolExecutor(self.db)
        result = AgentResult(answer="", model=self.model)
        self.contents.append(types.Content(role="user", parts=[types.Part.from_text(text=question)]))

        for turn in range(1, self.max_turns + 1):
            try:
                response = self._generate(result, on_step)
            except Exception:
                # Drop this unanswered question so the next one starts from a valid conversation.
                self._rewind_to_last_answer()
                raise
            result.turns = turn
            usage = response.usage_metadata
            if usage:
                result.input_tokens += usage.prompt_token_count or 0
                result.output_tokens += (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)

            candidate = response.candidates[0] if response.candidates else None
            finish = _finish_name(candidate)
            result.stop_reason = finish
            if candidate is None or candidate.content is None or finish in BLOCKED:
                result.answer = "Sorry, I can't help with that request."
                break
            # Keep the model's turn exactly as returned: it carries the thought signatures
            # that Gemini needs to continue a function-calling conversation.
            self.contents.append(candidate.content)

            calls = response.function_calls or []
            if not calls:
                parts = candidate.content.parts or []
                result.answer = "\n".join(p.text for p in parts if p.text and not p.thought).strip()
                if finish == "MAX_TOKENS":
                    result.answer += "\n\n(The answer was cut off because it hit the length limit.)"
                break

            response_parts = []
            for call in calls:
                args = dict(call.args or {})
                if on_step:
                    on_step("tool_call", {"name": call.name, "input": args})
                output, is_error = executor.run(call.name, args)
                if on_step:
                    on_step("tool_result", {"name": call.name, "output": output, "is_error": is_error})
                response_parts.append(
                    types.Part.from_function_response(
                        name=call.name, id=call.id, response={"error" if is_error else "output": output}
                    )
                )
            # All results for one turn go back in a single user message.
            self.contents.append(types.Content(role="user", parts=response_parts))
        else:
            result.answer = "I couldn't finish within the step limit. Try asking a narrower question."
            if self.contents and self.contents[-1].role == "user":
                self.contents.append(
                    types.Content(role="model", parts=[types.Part.from_text(text=result.answer)])
                )

        result.queries = executor.queries
        result.charts = executor.charts
        return result

    def _generate(self, result: AgentResult, on_step: Callable[[str, dict], None] | None):
        """Call Gemini, retrying busy and rate-limit errors with exponential backoff.

        If the main model is still busy after max_attempts, try the fallback model, and keep
        using it for the rest of this question so one answer comes from one model.
        """
        models = [result.model]
        if self.fallback_model and self.fallback_model != result.model:
            models.append(self.fallback_model)
        last_error: Exception | None = None
        for model in models:
            if model != result.model:
                if on_step:
                    on_step("fallback", {"from": result.model, "to": model, "error": str(last_error)})
                result.model = model
            for attempt in range(self.max_attempts):
                try:
                    return self.client.models.generate_content(model=model, contents=self.contents, config=self.config)
                except errors.APIError as exc:
                    if exc.code not in RETRYABLE_CODES:
                        raise
                    last_error = exc
                    if attempt < self.max_attempts - 1:
                        delay = self.base_delay * 2**attempt + random.uniform(0, self.base_delay / 2)
                        if on_step:
                            on_step("retry", {"model": model, "attempt": attempt + 1, "delay": delay, "code": exc.code})
                        self.sleep(delay)
        raise last_error  # every attempt on every model failed

    def _rewind_to_last_answer(self) -> None:
        while self.contents:
            last = self.contents[-1]
            self.contents.pop()
            if last.role == "user" and last.parts and last.parts[0].text is not None:
                break  # removed the question itself


def _finish_name(candidate) -> str:
    reason = getattr(candidate, "finish_reason", None)
    if reason is None:
        return ""
    return getattr(reason, "name", None) or str(reason)
