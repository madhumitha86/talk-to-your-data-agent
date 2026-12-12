"""Streamlit chat app: ask your database questions in plain English.

Run locally:  streamlit run app.py
"""

from __future__ import annotations

import os
import time

import streamlit as st
from dotenv import load_dotenv

from agent import DataAgent, get_database
from agent.charts import build_figure

load_dotenv()
# On Streamlit Cloud, settings come from the app's Secrets instead of a .env file.
for key in ("ANTHROPIC_API_KEY", "CLAUDE_MODEL", "CLAUDE_EFFORT", "DB_BACKEND", "BQ_DATASET", "BQ_PROJECT"):
    try:
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = str(st.secrets[key])
    except FileNotFoundError:
        break

EXAMPLES = [
    "Which 5 countries bring in the most revenue?",
    "How has monthly revenue changed over time?",
    "Which genres sell the most tracks?",
    "Who are our top 10 customers by total spend, and who is their support rep?",
    "Which sales support agent generated the most revenue in 2024?",
]

st.set_page_config(page_title="Talk to your data", page_icon="📊", layout="wide")


@st.cache_resource
def load_db():
    return get_database()


def get_agent() -> DataAgent:
    if "agent" not in st.session_state:
        st.session_state.agent = DataAgent(load_db())
    return st.session_state.agent


def render_result(entry: dict) -> None:
    st.markdown(entry["answer"].replace("$", "\\$"))  # stop "$" being read as LaTeX
    for chart in entry["charts"]:
        st.plotly_chart(chart, width="stretch")
    if entry["queries"]:
        with st.expander(f"How I got this ({len(entry['queries'])} queries, {entry['seconds']:.1f}s)"):
            for q in entry["queries"]:
                st.caption(f"{q['query_id']}: {q['purpose']}")
                st.code(q["sql"], language="sql")
                if q["error"]:
                    st.error(q["error"])
                elif q["df"] is not None:
                    st.dataframe(q["df"], hide_index=True, width="stretch")


with st.sidebar:
    st.header("📊 Talk to your data")
    st.write(
        "An AI agent that turns your question into SQL, runs it on a read-only database, "
        "checks the result and answers with a chart."
    )
    db = load_db()
    st.caption(f"Database: **{db.name}** ({db.dialect})")
    with st.expander("Tables"):
        st.write(", ".join(db.list_tables()))
    st.caption(f"Model: `{os.getenv('CLAUDE_MODEL', 'claude-opus-5-5')}`")
    if st.button("New conversation", width="stretch"):
        st.session_state.pop("agent", None)
        st.session_state.history = []
        st.rerun()

if not os.getenv("ANTHROPIC_API_KEY"):
    st.warning("Add your ANTHROPIC_API_KEY to a .env file (or to Streamlit secrets) to start.")
    st.stop()

st.title("Ask a question about the music store data")
st.session_state.setdefault("history", [])

if not st.session_state.history:
    st.write("Try one of these:")
    cols = st.columns(len(EXAMPLES))
    for col, example in zip(cols, EXAMPLES):
        if col.button(example, width="stretch"):
            st.session_state.pending = example
            st.rerun()

for entry in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(entry["question"])
    with st.chat_message("assistant"):
        render_result(entry)

question = st.chat_input("e.g. What were total sales by year?") or st.session_state.pop("pending", None)
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        status = st.status("Thinking...", expanded=False)

        def on_step(kind: str, data: dict) -> None:
            if kind == "tool_call" and data["name"] == "run_sql":
                status.update(label=f"Running SQL: {data['input'].get('purpose', '')}")
                status.code(data["input"]["sql"], language="sql")
            elif kind == "tool_call" and data["name"] == "describe_table":
                status.update(label=f"Looking at table {data['input']['table_name']}")
            elif kind == "tool_call" and data["name"] == "create_chart":
                status.update(label="Drawing a chart")
            elif kind == "tool_result" and data["is_error"]:
                status.write(f"⚠️ {data['output'][:300]} (retrying)")

        start = time.time()
        try:
            result = get_agent().ask(question, on_step=on_step)
        except Exception as exc:  # show API errors (bad key, rate limit) instead of a stack trace
            status.update(label="Something went wrong", state="error")
            st.error(f"{type(exc).__name__}: {exc}")
            st.stop()
        status.update(label="Done", state="complete")

        queries = {q.query_id: q for q in result.queries}
        charts = [build_figure(c, queries[c.query_id].df) for c in result.charts]
        entry = {
            "question": question,
            "answer": result.answer,
            "charts": charts,
            "seconds": time.time() - start,
            "queries": [
                {"query_id": q.query_id, "purpose": q.purpose, "sql": q.sql, "error": q.error, "df": q.df}
                for q in result.queries
            ],
        }
        render_result(entry)
        st.session_state.history.append(entry)
