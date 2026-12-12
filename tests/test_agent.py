"""Offline tests: no API key needed. Run with `pytest`."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from agent import DataAgent, SQLiteDatabase
from agent.charts import build_figure
from agent.db import UnsafeSQLError, validate_sql
from agent.tools import ToolExecutor
from evals.run_eval import results_match

DB = SQLiteDatabase(Path(__file__).resolve().parent.parent / "data" / "chinook.db")


# ---------- SQL safety ----------
@pytest.mark.parametrize("sql", [
    "SELECT * FROM Customer",
    "  select count(*) from Track;  ",
    "WITH t AS (SELECT 1 AS x) SELECT x FROM t",
    "SELECT * FROM Artist WHERE Name = 'Drop Kick Murphys; update'",  # keywords inside strings are fine
])
def test_validate_sql_accepts_reads(sql):
    assert validate_sql(sql)


@pytest.mark.parametrize("sql", [
    "DELETE FROM Customer",
    "DROP TABLE Customer",
    "SELECT 1; DROP TABLE Customer",
    "UPDATE Track SET UnitPrice = 0",
    "PRAGMA table_info(Customer)",
    "",
])
def test_validate_sql_rejects_writes(sql):
    with pytest.raises(UnsafeSQLError):
        validate_sql(sql)


def test_connection_is_read_only():
    # Even if validation were bypassed, the read-only connection refuses writes.
    conn = DB._connect()
    with pytest.raises(Exception):
        conn.execute("DELETE FROM Customer")


# ---------- tools ----------
def test_run_sql_returns_query_id_and_rows():
    ex = ToolExecutor(DB)
    out, is_error = ex.run("run_sql", {"sql": "SELECT COUNT(*) AS n FROM Customer", "purpose": "count"})
    assert not is_error and '"query_id": "q1"' in out and "59" in out


def test_run_sql_reports_errors_back():
    ex = ToolExecutor(DB)
    out, is_error = ex.run("run_sql", {"sql": "SELECT nope FROM Customer", "purpose": "bad"})
    assert is_error and "no such column" in out


def test_create_chart_validates_columns():
    ex = ToolExecutor(DB)
    ex.run("run_sql", {"sql": "SELECT BillingCountry AS country, SUM(Total) AS revenue FROM Invoice GROUP BY 1",
                       "purpose": "rev"})
    bad, is_error = ex.run("create_chart", {"query_id": "q1", "chart_type": "bar", "x": "nation", "y": "revenue",
                                            "color": "", "title": "t"})
    assert is_error
    ok, is_error = ex.run("create_chart", {"query_id": "q1", "chart_type": "bar", "x": "country", "y": "revenue",
                                           "color": "", "title": "Revenue by country"})
    assert not is_error and len(ex.charts) == 1
    fig = build_figure(ex.charts[0], ex.queries[0].df)
    assert fig.layout.title.text == "Revenue by country"


# ---------- eval comparison ----------
def test_results_match_ignores_names_and_extra_columns():
    gold = pd.DataFrame({"a": ["USA", "Canada"], "b": [523.06, 303.96]})
    pred = pd.DataFrame({"rev": [303.959, 523.06], "country": ["Canada", "USA"], "extra": [1, 2]})
    assert results_match(gold, pred, order_matters=False)
    assert not results_match(gold, pred, order_matters=True)
    assert not results_match(gold, pred.head(1), order_matters=False)


# ---------- agent loop with a fake Claude ----------
def _block(**kw):
    return SimpleNamespace(**kw)


class FakeClaude:
    """Replays scripted responses so the loop can be tested without an API key."""

    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})  # snapshot
        return next(self.responses)


def _resp(content, stop):
    return SimpleNamespace(content=content, stop_reason=stop, usage=SimpleNamespace(input_tokens=10, output_tokens=5))


def test_agent_loop_runs_tools_then_answers():
    fake = FakeClaude([
        _resp([_block(type="tool_use", id="t1", name="run_sql",
                      input={"sql": "SELECT COUNT(*) AS n FROM Customer", "purpose": "count customers"})], "tool_use"),
        _resp([_block(type="text", text="There are 59 customers.")], "end_turn"),
    ])
    agent = DataAgent(DB, client=fake)
    result = agent.ask("How many customers are there?")
    assert result.answer == "There are 59 customers."
    assert result.final_query.df.iloc[0, 0] == 59
    assert result.turns == 2
    # The tool result went back to Claude in one user message.
    sent = fake.calls[1]["messages"][-1]
    assert sent["role"] == "user" and sent["content"][0]["tool_use_id"] == "t1"
    assert fake.calls[0]["model"] == "claude-opus-5-5"


# ---------- Gemini provider with a fake client ----------
from google.genai import types as gtypes  # noqa: E402

from agent import create_agent, get_provider, has_api_key, model_name  # noqa: E402
from agent.gemini_agent import GeminiDataAgent, gemini_tools  # noqa: E402


class FakeGemini:
    """Replays scripted Gemini responses so the Gemini loop can be tested without an API key."""

    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        return next(self.responses)


def _gemini_resp(parts, finish="STOP"):
    return gtypes.GenerateContentResponse(
        candidates=[gtypes.Candidate(content=gtypes.Content(role="model", parts=parts), finish_reason=finish)],
        usage_metadata=gtypes.GenerateContentResponseUsageMetadata(
            prompt_token_count=10, candidates_token_count=5, thoughts_token_count=2
        ),
    )


def _call(name, args, call_id):
    return gtypes.Part(function_call=gtypes.FunctionCall(id=call_id, name=name, args=args))


def test_gemini_tools_match_claude_tools():
    decls = gemini_tools()[0].function_declarations
    assert [d.name for d in decls] == ["describe_table", "run_sql", "create_chart"]
    assert "additionalProperties" not in decls[1].parameters_json_schema
    assert decls[1].parameters_json_schema["required"] == ["sql", "purpose"]


def test_gemini_loop_runs_tools_then_answers():
    fake = FakeGemini([
        _gemini_resp([_call("run_sql", {"sql": "SELECT COUNT(*) AS n FROM Customer", "purpose": "count"}, "c1")]),
        _gemini_resp([gtypes.Part(text="thinking...", thought=True), gtypes.Part(text="There are 59 customers.")]),
    ])
    agent = GeminiDataAgent(DB, client=fake, model="gemini-test")
    result = agent.ask("How many customers are there?")
    assert result.answer == "There are 59 customers."  # thought text is left out
    assert result.final_query.df.iloc[0, 0] == 59
    assert result.turns == 2 and result.input_tokens == 20 and result.output_tokens == 14
    sent = fake.calls[1]["contents"]
    assert [c.role for c in sent] == ["user", "model", "user"]
    reply = sent[-1].parts[0].function_response
    assert reply.id == "c1" and reply.name == "run_sql" and '"query_id": "q1"' in reply.response["output"]
    assert fake.calls[0]["model"] == "gemini-test"
    assert fake.calls[0]["config"].automatic_function_calling.disable is True


def test_gemini_reports_tool_errors_and_charts():
    fake = FakeGemini([
        _gemini_resp([_call("run_sql", {"sql": "SELECT nope FROM Customer", "purpose": "bad"}, "c1")]),
        _gemini_resp([
            _call("run_sql", {"sql": "SELECT BillingCountry AS country, SUM(Total) AS revenue FROM Invoice "
                                     "GROUP BY 1 ORDER BY 2 DESC LIMIT 5", "purpose": "top countries"}, "c2"),
        ]),
        _gemini_resp([_call("create_chart", {"query_id": "q2", "chart_type": "bar", "x": "country", "y": "revenue",
                                             "color": "", "title": "USA leads revenue"}, "c3")]),
        _gemini_resp([gtypes.Part(text="The USA brings in the most revenue.")]),
    ])
    steps = []
    result = GeminiDataAgent(DB, client=fake).ask("Top countries?", on_step=lambda k, d: steps.append(k))
    first_reply = fake.calls[1]["contents"][-1].parts[0].function_response
    assert "error" in first_reply.response and "no such column" in first_reply.response["error"]
    assert result.final_query.query_id == "q2" and len(result.charts) == 1
    assert steps.count("tool_call") == 3


def test_gemini_blocked_response():
    fake = FakeGemini([_gemini_resp([gtypes.Part(text="")], finish="SAFETY")])
    result = GeminiDataAgent(DB, client=fake).ask("something unsafe")
    assert result.answer.startswith("Sorry") and result.stop_reason == "SAFETY"


def test_provider_switch(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert get_provider() == "gemini" and has_api_key() and model_name() == "gemini-3.8-flash"
    assert isinstance(create_agent(DB), GeminiDataAgent)
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    assert isinstance(create_agent(DB), DataAgent)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(ValueError):
        get_provider()


# ---------- Gemini retries and fallback ----------
from google.genai import errors as gerrors  # noqa: E402

from agent.providers import friendly_error  # noqa: E402


def _busy():
    return gerrors.ServerError(503, {"error": {"code": 503, "message": "This model is currently experiencing high demand.",
                                              "status": "UNAVAILABLE"}})


class FlakyGemini(FakeGemini):
    """Raises the scripted exceptions first, then replays responses."""

    def _generate(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        item = next(self.responses)
        if isinstance(item, Exception):
            raise item
        return item


def _agent(fake, **kw):
    sleeps = []
    agent = GeminiDataAgent(DB, client=fake, model="main", fallback_model="lite", max_attempts=3,
                            sleep=sleeps.append, **kw)
    return agent, sleeps


def test_gemini_retries_busy_errors_with_backoff():
    fake = FlakyGemini([_busy(), _busy(), _gemini_resp([gtypes.Part(text="59 customers.")])])
    agent, sleeps = _agent(fake)
    result = agent.ask("How many customers?")
    assert result.answer == "59 customers." and result.model == "main"
    assert [c["model"] for c in fake.calls] == ["main", "main", "main"]
    assert len(sleeps) == 2 and sleeps[1] > sleeps[0]  # exponential backoff


def test_gemini_falls_back_to_lighter_model_and_stays_on_it():
    fake = FlakyGemini([
        _busy(), _busy(), _busy(),
        _gemini_resp([_call("run_sql", {"sql": "SELECT COUNT(*) AS n FROM Customer", "purpose": "count"}, "c1")]),
        _gemini_resp([gtypes.Part(text="59 customers.")]),
    ])
    steps = []
    agent, _ = _agent(fake)
    result = agent.ask("How many customers?", on_step=lambda k, d: steps.append(k))
    assert result.answer == "59 customers." and result.model == "lite"
    assert [c["model"] for c in fake.calls] == ["main"] * 3 + ["lite", "lite"]
    assert "fallback" in steps and steps.count("retry") == 2
    # The next question tries the main model again.
    fake.responses = iter([_gemini_resp([gtypes.Part(text="ok")])])
    assert agent.ask("Again?").model == "main"


def test_gemini_gives_up_and_keeps_history_clean():
    fake = FlakyGemini([_gemini_resp([gtypes.Part(text="first answer")])] + [_busy()] * 6)
    agent, _ = _agent(fake)
    agent.ask("First question")
    with pytest.raises(gerrors.ServerError):
        agent.ask("Second question")
    assert [c.role for c in agent.contents] == ["user", "model"]  # failed question removed
    assert len(fake.calls) == 7


def test_gemini_does_not_retry_bad_requests():
    bad_key = gerrors.ClientError(400, {"error": {"code": 400, "message": "API key not valid.",
                                                  "status": "INVALID_ARGUMENT"}})
    fake = FlakyGemini([bad_key])
    agent, sleeps = _agent(fake)
    with pytest.raises(gerrors.ClientError):
        agent.ask("Hi")
    assert len(fake.calls) == 1 and not sleeps


def test_fallback_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "none")
    assert GeminiDataAgent(DB, client=FakeGemini([])).fallback_model is None
    monkeypatch.delenv("GEMINI_FALLBACK_MODEL")
    assert GeminiDataAgent(DB, client=FakeGemini([])).fallback_model == "gemini-3.5-flash-lite"


def test_friendly_error_messages():
    assert "busy" in friendly_error(_busy())
    limit = gerrors.ClientError(429, {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}})
    assert "limit" in friendly_error(limit)
    key = gerrors.ClientError(400, {"error": {"code": 400, "message": "API key not valid.", "status": "INVALID_ARGUMENT"}})
    assert "key" in friendly_error(key)
    assert "went wrong" in friendly_error(ValueError("boom"))
