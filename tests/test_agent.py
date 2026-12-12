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
