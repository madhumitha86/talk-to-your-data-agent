"""Database backends for the agent.

The agent only talks to the `Database` interface below, so swapping SQLite for
BigQuery (or Postgres, Snowflake, ...) means writing one small class.
"""

from __future__ import annotations

import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd

# Statements the agent is never allowed to run. The real protection is the
# read-only connection; this check gives Claude a clear error message instead.
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|truncate|merge|grant|revoke|"
    r"attach|detach|pragma|vacuum|reindex)\b",
    re.IGNORECASE,
)
_STRING_LITERAL = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"")
_COMMENT = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)


class UnsafeSQLError(ValueError):
    """Raised when a query is not a single read-only SELECT."""


def validate_sql(sql: str) -> str:
    """Return a cleaned query, or raise UnsafeSQLError if it is not read-only."""
    cleaned = _COMMENT.sub(" ", sql).strip().rstrip(";").strip()
    if not cleaned:
        raise UnsafeSQLError("The query is empty.")
    no_strings = _STRING_LITERAL.sub("''", cleaned)
    if ";" in no_strings:
        raise UnsafeSQLError("Only one statement per query is allowed.")
    first_word = no_strings.split(None, 1)[0].lower()
    if first_word not in ("select", "with"):
        raise UnsafeSQLError("Only SELECT queries (optionally starting with WITH) are allowed.")
    match = _FORBIDDEN.search(no_strings)
    if match:
        raise UnsafeSQLError(f"Keyword '{match.group(0).upper()}' is not allowed: the agent is read-only.")
    return cleaned


@dataclass
class QueryResult:
    df: pd.DataFrame
    truncated: bool  # True when the query returned more rows than max_rows


class Database(Protocol):
    dialect: str
    name: str

    def list_tables(self) -> list[str]: ...

    def describe_table(self, table: str) -> pd.DataFrame: ...

    def schema_summary(self) -> str: ...

    def run_query(self, sql: str, max_rows: int = 1000) -> QueryResult: ...


class SQLiteDatabase:
    """A SQLite file opened read-only."""

    dialect = "SQLite"

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"SQLite database not found: {self.path}")
        self.name = self.path.stem

    def _connect(self) -> sqlite3.Connection:
        # mode=ro: the database file cannot be modified, whatever SQL is sent.
        return sqlite3.connect(f"file:{self.path.resolve()}?mode=ro", uri=True, check_same_thread=False)

    def list_tables(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        return [r[0] for r in rows]

    def describe_table(self, table: str) -> pd.DataFrame:
        if table not in self.list_tables():
            raise ValueError(f"Unknown table '{table}'. Available: {', '.join(self.list_tables())}")
        with self._connect() as conn:
            info = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
        return pd.DataFrame(
            [{"column": r[1], "type": r[2] or "ANY", "primary_key": bool(r[5])} for r in info]
        )

    def foreign_keys(self, table: str) -> list[str]:
        with self._connect() as conn:
            fks = conn.execute(f'PRAGMA foreign_key_list("{table}")').fetchall()
        return [f"{table}.{r[3]} -> {r[2]}.{r[4]}" for r in fks]

    def schema_summary(self) -> str:
        lines = []
        with self._connect() as conn:
            for table in self.list_tables():
                cols = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
                count = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
                col_text = ", ".join(f"{c[1]} {c[2]}".strip() for c in cols)
                lines.append(f"- {table} ({count} rows): {col_text}")
        fks = [fk for t in self.list_tables() for fk in self.foreign_keys(t)]
        if fks:
            lines.append("Foreign keys: " + "; ".join(fks))
        return "\n".join(lines)

    def run_query(self, sql: str, max_rows: int = 1000) -> QueryResult:
        sql = validate_sql(sql)
        with self._connect() as conn:
            cur = conn.execute(sql)
            columns = [d[0] for d in cur.description or []]
            rows = cur.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        return QueryResult(pd.DataFrame(rows[:max_rows], columns=columns), truncated)


class BigQueryDatabase:
    """Google BigQuery backend. Needs `pip install google-cloud-bigquery[pandas]`
    and credentials (`gcloud auth application-default login`)."""

    dialect = "BigQuery Standard SQL"

    def __init__(self, dataset: str, project: str | None = None, max_bytes_billed: int = 1_000_000_000):
        from google.cloud import bigquery  # imported lazily so SQLite users don't need it

        self._bq = bigquery
        self.client = bigquery.Client(project=project)
        self.dataset = dataset  # e.g. "bigquery-public-data.thelook_ecommerce"
        self.name = dataset
        self.max_bytes_billed = max_bytes_billed

    def list_tables(self) -> list[str]:
        return sorted(t.table_id for t in self.client.list_tables(self.dataset))

    def describe_table(self, table: str) -> pd.DataFrame:
        t = self.client.get_table(f"{self.dataset}.{table}")
        return pd.DataFrame([{"column": f.name, "type": f.field_type, "primary_key": False} for f in t.schema])

    def schema_summary(self) -> str:
        lines = [f"All tables live in dataset `{self.dataset}`; always use fully qualified names."]
        for table in self.list_tables():
            t = self.client.get_table(f"{self.dataset}.{table}")
            cols = ", ".join(f"{f.name} {f.field_type}" for f in t.schema)
            lines.append(f"- {table} ({t.num_rows} rows): {cols}")
        return "\n".join(lines)

    def run_query(self, sql: str, max_rows: int = 1000) -> QueryResult:
        sql = validate_sql(sql)
        config = self._bq.QueryJobConfig(maximum_bytes_billed=self.max_bytes_billed)  # cost guardrail
        rows = self.client.query(sql, job_config=config).result(max_results=max_rows + 1)
        df = rows.to_dataframe()
        return QueryResult(df.head(max_rows), len(df) > max_rows)


def get_database() -> Database:
    """Build the database from environment variables (see .env.example)."""
    backend = os.getenv("DB_BACKEND", "sqlite").lower()
    if backend == "bigquery":
        return BigQueryDatabase(
            dataset=os.environ["BQ_DATASET"],
            project=os.getenv("BQ_PROJECT"),
            max_bytes_billed=int(os.getenv("BQ_MAX_BYTES_BILLED", "1000000000")),
        )
    default_path = Path(__file__).resolve().parent.parent / "data" / "chinook.db"
    return SQLiteDatabase(os.getenv("SQLITE_PATH", str(default_path)))
