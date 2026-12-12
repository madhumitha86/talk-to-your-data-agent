"""The agent loop: Claude decides which tool to call, we run it, and repeat until it answers."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable

import anthropic

from .db import Database
from .prompts import SYSTEM_PROMPT
from .tools import TOOLS, ChartSpec, QueryRecord, ToolExecutor

DEFAULT_MODEL = "claude-opus-5-5"
# If a request is declined by the model's safety checks, the API retries it on a
# fallback model inside the same call. "default" lets the API choose that model.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class AgentResult:
    answer: str
    queries: list[QueryRecord] = field(default_factory=list)
    charts: list[ChartSpec] = field(default_factory=list)
    stop_reason: str = ""
    model: str = ""  # the model that produced the answer (can differ if a fallback was used)
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def final_query(self) -> QueryRecord | None:
        """The last query that ran successfully: the one that answers the question."""
        ok = [q for q in self.queries if q.df is not None]
        return ok[-1] if ok else None


class DataAgent:
    def __init__(
        self,
        db: Database,
        client: anthropic.Anthropic | None = None,
        model: str | None = None,
        effort: str | None = None,
        max_turns: int = 12,
    ):
        self.db = db
        self.client = client or anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model or os.getenv("CLAUDE_MODEL", DEFAULT_MODEL)
        self.effort = effort or os.getenv("CLAUDE_EFFORT", "medium")
        self.max_turns = max_turns
        self.system = SYSTEM_PROMPT.format(dialect=db.dialect, db_name=db.name, schema=db.schema_summary())
        self.messages: list[dict] = []  # conversation so far, so follow-up questions work

    def reset(self) -> None:
        self.messages = []

    def ask(self, question: str, on_step: Callable[[str, dict], None] | None = None) -> AgentResult:
        """Answer one question. `on_step(kind, data)` is called as the agent works, for live UI updates."""
        executor = ToolExecutor(self.db)
        result = AgentResult(answer="", model=self.model)
        self.messages.append({"role": "user", "content": question})

        for turn in range(1, self.max_turns + 1):
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=self.system,
                tools=TOOLS,
                messages=self.messages,
                thinking={"type": "adaptive"},
                output_config={"effort": self.effort},
                cache_control={"type": "ephemeral"},  # caches the schema-heavy prefix between turns
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
            result.turns = turn
            result.input_tokens += response.usage.input_tokens
            result.output_tokens += response.usage.output_tokens
            result.stop_reason = response.stop_reason or ""
            # Keep the full content (thinking and tool calls included) so the next turn has context.
            self.messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "pause_turn":
                continue
            if response.stop_reason == "refusal":
                result.answer = "Sorry, I can't help with that request."
                break

            tool_calls = [b for b in response.content if b.type == "tool_use"]
            if not tool_calls:
                result.answer = "\n".join(b.text for b in response.content if b.type == "text").strip()
                if response.stop_reason == "max_tokens":
                    result.answer += "\n\n(The answer was cut off because it hit the length limit.)"
                break

            tool_results = []
            for call in tool_calls:
                if on_step:
                    on_step("tool_call", {"name": call.name, "input": call.input})
                output, is_error = executor.run(call.name, call.input)
                if on_step:
                    on_step("tool_result", {"name": call.name, "output": output, "is_error": is_error})
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": call.id, "content": output, "is_error": is_error}
                )
            # All results for one turn go back in a single user message.
            self.messages.append({"role": "user", "content": tool_results})
        else:
            result.answer = "I couldn't finish within the step limit. Try asking a narrower question."
            # Leave the conversation in a valid state for the next question.
            if self.messages and self.messages[-1]["role"] == "user":
                self.messages.append({"role": "assistant", "content": result.answer})

        result.queries = executor.queries
        result.charts = executor.charts
        return result
