# 📊 Talk to Your Data: an AI agent that answers business questions with SQL

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://talk-to-your-data-agent-7ifulbf69hffmdpnyruqmu.streamlit.app)

Ask a question in plain English. The agent reads the database schema, writes SQL, runs it, checks the result, fixes its own mistakes, and answers with a short summary and a chart.

> **Live demo:** [talk-to-your-data-agent-7ifulbf69hffmdpnyruqmu.streamlit.app](https://talk-to-your-data-agent-7ifulbf69hffmdpnyruqmu.streamlit.app)
> **Accuracy:** _XX% execution accuracy on a 30-question test set (see [Evaluation](#evaluation))_

![Demo](docs/demo.gif) <!-- Record a 20-second GIF of the app and save it as docs/demo.gif -->

## Why I built this

Most people in a business can't write SQL, so simple questions ("Which countries bring in the most revenue?") wait in an analyst's queue. This project explores how far an LLM agent can take that first step on its own, and, just as important, **how to measure whether its answers are right**.

## What it does

- **Plain-English questions → SQL → answer.** Works on any SQLite file; switch one setting to use BigQuery.
- **Two model providers.** Runs on Claude (Anthropic) or Gemini (Google): switch with one setting, `LLM_PROVIDER`. The same tools, prompt and eval work with both, so the two can be compared on the same test set.
- **Resilient.** If Gemini answers "high demand" (503) or hits a rate limit (429), the agent retries with exponential backoff, then falls back to a lighter model (`GEMINI_FALLBACK_MODEL`, default `gemini-3.5-flash-lite`). The app shows a plain-English message instead of a stack trace.
- **Agentic, not one-shot.** The model chooses its own steps: inspect a table, run a query, read the error, try again, then chart the result.
- **Shows its work.** Every answer has an expander with each SQL query, its purpose and the result table, so a human can verify it.
- **Safe by design.** The database is opened read-only, and every query is checked to be a single `SELECT` before it runs. On BigQuery a bytes-billed cap limits cost.
- **Follow-up questions.** The conversation keeps context ("now split that by year").
- **Measured.** An evaluation harness scores execution accuracy on 30 questions of increasing difficulty.

## Architecture

```mermaid
flowchart LR
    U[User question] --> A[Streamlit chat UI]
    A --> L{Agent loop}
    L -->|schema + question| C[Claude or Gemini API<br/>tool calling]
    C -->|tool call| T[Tools]
    T --> D1[describe_table]
    T --> D2[run_sql<br/>read-only + validated]
    T --> D3[create_chart]
    D2 --> DB[(SQLite / BigQuery)]
    T -->|results or error| L
    C -->|final answer| A
    A --> V[Answer + Plotly chart + SQL shown]
```

**How the loop works** (`agent/agent.py` for Claude, `agent/gemini_agent.py` for Gemini):

1. The system prompt contains the database schema (tables, columns, row counts, foreign keys).
2. The model replies either with a tool call or with the final answer.
3. Tool calls run locally (`agent/tools.py`). Errors such as a misspelled column go back to the model as tool results, so it can correct itself.
4. The loop ends when the model answers, or after 12 steps.

| File | What it does |
|---|---|
| `app.py` | Streamlit chat interface |
| `ask.py` | Ask one question from the terminal |
| `agent/agent.py` | The agent loop for Claude (Anthropic Messages API, tool use) |
| `agent/gemini_agent.py` | The same loop for Gemini (Google Gen AI SDK, function calling) |
| `agent/providers.py` | Picks Claude or Gemini from `LLM_PROVIDER` |
| `agent/tools.py` | Tool definitions and their implementations |
| `agent/db.py` | SQLite and BigQuery backends, SQL safety checks |
| `agent/charts.py` | Turns the agent's chart request into a Plotly chart |
| `agent/prompts.py` | System prompt |
| `evals/` | Test questions, gold SQL and the scoring script |
| `tests/` | Offline unit tests (no API key needed) |

## Tech stack

Python · Claude API (`claude-opus-5-5`, tool use, adaptive thinking) · Gemini API (`gemini-3.8-flash`, function calling) · SQLite / BigQuery · pandas · Plotly · Streamlit · pytest

## Dataset

[Chinook](https://github.com/lerocha/chinook-database): a sample database for a digital music store, with 11 tables covering customers, employees, invoices, tracks, albums, artists and genres (invoices from 2021 to 2025). It's small enough to ship in the repo and rich enough to need multi-table joins.

## Run it locally

You need Python 3.10 or newer and one API key:

- **Claude:** an Anthropic API key from [console.anthropic.com](https://console.anthropic.com) (paid, a few dollars of credit is plenty).
- **Gemini:** a free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey). Then set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY=...` in `.env`.

```bash
git clone https://github.com/madhumitha86/talk-to-your-data-agent.git
cd talk-to-your-data-agent
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then paste your API key into .env
streamlit run app.py
```

Or from the terminal: `python ask.py "Which 5 artists earned the most revenue?"`

## Evaluation

`evals/questions.jsonl` holds 30 questions (10 easy, 10 medium, 10 hard), each with a hand-written **gold SQL** query. The script runs the agent on every question and compares the result of the agent's final query with the gold result (**execution accuracy**). Column names, column order and extra columns don't matter; values must match (numbers rounded to 2 decimals), and row order must match when the question asks for an order.

```bash
python -m evals.run_eval              # full run (uses your API key)
python -m evals.run_eval --limit 5    # quick check
python -m evals.run_eval --provider gemini   # run it on Gemini instead
python -m evals.run_eval --dry-run    # test the harness itself, no API calls
```

| Difficulty | Examples | Accuracy |
|---|---|---|
| Easy | counts, simple filters | _x/10_ |
| Medium | joins, GROUP BY, top-N | _x/10_ |
| Hard | multi-hop joins, subqueries, window functions, percentages | _x/10_ |
| **Total** | | **_x/30_** |

_Fill this in with your own run, say which model the numbers are for (or add a column per model to compare Claude and Gemini), and write one or two sentences about the failures you saw and what you changed._

## Switch to BigQuery

```bash
pip install "google-cloud-bigquery[pandas]"
gcloud auth application-default login
```

Then in `.env`:

```
DB_BACKEND=bigquery
BQ_PROJECT=your-gcp-project
BQ_DATASET=bigquery-public-data.thelook_ecommerce
BQ_MAX_BYTES_BILLED=1000000000
```

The agent is told the dialect, so it writes BigQuery SQL automatically. The eval set is written for Chinook, so it only runs on SQLite.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use fake Claude and Gemini clients, so they run without an API key: SQL safety rules, the read-only connection, each tool, the eval comparison, both agent loops, the provider switch, and Gemini's retries and fallback.

## What I'd do next

- Add few-shot examples of tricky questions to the prompt and measure the change in accuracy.
- Ask the user a clarifying question when a request is ambiguous ("revenue" before or after refunds?).
- Add a semantic layer (metric definitions such as "active customer") so answers match company definitions.
- Log questions and failures to build a bigger eval set from real use.

## License

MIT. The Chinook database is by Luis Rocha and is also MIT licensed.
