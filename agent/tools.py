"""The tools Claude can call, and the code that runs them."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import pandas as pd

from .db import Database, UnsafeSQLError

PREVIEW_ROWS = 50  # rows of each result Claude gets to see
MAX_ROWS = 1000  # rows kept for charts and the data table

CHART_TYPES = ["bar", "horizontal_bar", "line", "scatter", "pie"]

TOOLS = [
    {
        "name": "describe_table",
        "description": (
            "Show the columns, types and 3 sample rows of one table. Use it when you need to see "
            "what values a column actually holds (date formats, category spellings) before filtering."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"table_name": {"type": "string", "description": "Exact table name."}},
            "required": ["table_name"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "run_sql",
        "description": (
            "Run one read-only SELECT query and get back up to 50 rows as JSON, plus a query_id. "
            "If the query fails you get the database error; fix the SQL and try again."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "sql": {"type": "string", "description": "A single SELECT (or WITH ... SELECT) statement."},
                "purpose": {"type": "string", "description": "One short sentence: what this query finds out."},
            },
            "required": ["sql", "purpose"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "create_chart",
        "description": (
            "Draw a chart from the result of an earlier run_sql call. Choose the form by the data's job: "
            "line for change over time, bar or horizontal_bar to compare categories (horizontal_bar when "
            "labels are long), scatter for the relationship between two numbers, pie only for 2 to 5 parts "
            "of a whole. Skip the chart when the answer is a single number."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query_id": {"type": "string", "description": "The query_id returned by run_sql, e.g. q2."},
                "chart_type": {"type": "string", "enum": CHART_TYPES},
                "x": {"type": "string", "description": "Column for the x axis (category or date)."},
                "y": {"type": "string", "description": "Numeric column for the y axis (the value)."},
                "color": {
                    "type": "string",
                    "description": "Optional column to split into series; empty string for none.",
                },
                "title": {"type": "string", "description": "A title that states the takeaway."},
            },
            "required": ["query_id", "chart_type", "x", "y", "color", "title"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


@dataclass
class QueryRecord:
    query_id: str
    sql: str
    purpose: str
    df: pd.DataFrame | None = None
    truncated: bool = False
    error: str | None = None


@dataclass
class ChartSpec:
    query_id: str
    chart_type: str
    x: str
    y: str
    color: str
    title: str


@dataclass
class ToolExecutor:
    """Runs tool calls against one database and remembers queries and charts."""

    db: Database
    queries: list[QueryRecord] = field(default_factory=list)
    charts: list[ChartSpec] = field(default_factory=list)

    def run(self, name: str, tool_input: dict) -> tuple[str, bool]:
        """Return (result_text, is_error)."""
        try:
            if name == "describe_table":
                return self._describe_table(tool_input["table_name"]), False
            if name == "run_sql":
                return self._run_sql(tool_input["sql"], tool_input.get("purpose", ""))
            if name == "create_chart":
                return self._create_chart(tool_input)
            return f"Unknown tool: {name}", True
        except Exception as exc:  # report any failure back to Claude instead of crashing
            return f"{type(exc).__name__}: {exc}", True

    def _describe_table(self, table: str) -> str:
        cols = self.db.describe_table(table)
        sample = self.db.run_query(f'SELECT * FROM "{table}" LIMIT 3' if self.db.dialect == "SQLite"
                                   else f"SELECT * FROM `{getattr(self.db, 'dataset', '')}.{table}` LIMIT 3")
        return json.dumps(
            {"table": table, "columns": cols.to_dict("records"), "sample_rows": _records(sample.df)},
            default=str,
        )

    def _run_sql(self, sql: str, purpose: str) -> tuple[str, bool]:
        record = QueryRecord(query_id=f"q{len(self.queries) + 1}", sql=sql, purpose=purpose)
        self.queries.append(record)
        try:
            result = self.db.run_query(sql, max_rows=MAX_ROWS)
        except UnsafeSQLError as exc:
            record.error = str(exc)
            return f"Rejected: {exc}", True
        except Exception as exc:
            record.error = str(exc)
            return f"Database error: {exc}", True
        record.df, record.truncated = result.df, result.truncated
        payload = {
            "query_id": record.query_id,
            "row_count": len(result.df) if not result.truncated else f"more than {MAX_ROWS}",
            "columns": list(result.df.columns),
            "rows": _records(result.df.head(PREVIEW_ROWS)),
        }
        if len(result.df) > PREVIEW_ROWS:
            payload["note"] = f"Only the first {PREVIEW_ROWS} rows are shown. Aggregate in SQL instead of reading rows."
        return json.dumps(payload, default=str), False

    def _create_chart(self, args: dict) -> tuple[str, bool]:
        record = next((q for q in self.queries if q.query_id == args["query_id"]), None)
        if record is None or record.df is None:
            return f"No successful query with id {args['query_id']}.", True
        columns = list(record.df.columns)
        for key in ("x", "y", "color"):
            if args.get(key) and args[key] not in columns:
                return f"Column '{args[key]}' is not in {args['query_id']}. Columns: {columns}", True
        if not pd.api.types.is_numeric_dtype(pd.to_numeric(record.df[args["y"]], errors="coerce").dropna()):
            return f"Column '{args['y']}' must be numeric for the y axis.", True
        if args["chart_type"] not in CHART_TYPES:
            return f"chart_type must be one of {CHART_TYPES}", True
        spec = ChartSpec(
            query_id=args["query_id"], chart_type=args["chart_type"], x=args["x"], y=args["y"],
            color=args.get("color") or "", title=args["title"],
        )
        self.charts.append(spec)
        return f"Chart created from {spec.query_id}. It will be shown under your answer.", False


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso", double_precision=4))
