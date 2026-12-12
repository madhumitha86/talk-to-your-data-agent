"""Measure how often the agent gets the right answer.

Execution accuracy: for each test question we run the agent, take the final SQL
it ran, and compare that query's result with the result of a hand-written gold
query. Two queries count as a match when they return the same values, even if
the column names, column order or extra columns differ.

Usage:
    python -m evals.run_eval                  # all questions
    python -m evals.run_eval --limit 5        # quick smoke test
    python -m evals.run_eval --dry-run        # check the harness without calling the API
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from agent import SQLiteDatabase, create_agent, get_provider, model_name

HERE = Path(__file__).resolve().parent
DB_PATH = HERE.parent / "data" / "chinook.db"


def _norm(value):
    """Make values comparable: numbers rounded to 2 decimals, everything else as text."""
    if hasattr(value, "item"):  # numpy scalar -> Python value
        value = value.item()
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value), 2)
    text = str(value).strip()
    try:
        return round(float(text), 2)  # "2024" and 2024 count as the same
    except ValueError:
        return text


def _columns(df: pd.DataFrame) -> list[list]:
    return [[_norm(v) for v in df.iloc[:, i].tolist()] for i in range(df.shape[1])]


def _sort_key(col):
    return sorted(col, key=lambda v: (v is None, str(v)))


def results_match(gold: pd.DataFrame, pred: pd.DataFrame, order_matters: bool) -> bool:
    """True if every gold column appears in the prediction with the same rows."""
    if len(gold) != len(pred):
        return False
    gold_cols, pred_cols = _columns(gold), _columns(pred)
    # Map each gold column to a not-yet-used predicted column holding the same values.
    used: set[int] = set()
    mapping = []
    for g in gold_cols:
        found = next(
            (j for j, p in enumerate(pred_cols) if j not in used and _sort_key(p) == _sort_key(g)), None
        )
        if found is None:
            return False
        used.add(found)
        mapping.append(found)
    gold_rows = list(zip(*gold_cols))
    pred_rows = list(zip(*[pred_cols[j] for j in mapping]))
    if order_matters:
        return gold_rows == pred_rows
    key = lambda row: tuple((v is None, str(v)) for v in row)  # noqa: E731
    return sorted(gold_rows, key=key) == sorted(pred_rows, key=key)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Only run the first N questions.")
    parser.add_argument("--model", default=None, help="Override the model (CLAUDE_MODEL or GEMINI_MODEL).")
    parser.add_argument("--provider", choices=["anthropic", "gemini"], default=None,
                        help="Override LLM_PROVIDER.")
    parser.add_argument("--dry-run", action="store_true", help="Use the gold SQL as the prediction (no API calls).")
    args = parser.parse_args()

    provider = args.provider or get_provider()
    db = SQLiteDatabase(DB_PATH)
    questions = [json.loads(line) for line in (HERE / "questions.jsonl").read_text().splitlines() if line.strip()]
    questions = questions[: args.limit] if args.limit else questions

    rows, by_level = [], defaultdict(Counter)
    total_in = total_out = 0
    for q in questions:
        gold = db.run_query(q["gold_sql"]).df
        start = time.time()
        pred_sql, error, answer = None, None, ""
        try:
            if args.dry_run:
                pred_sql = q["gold_sql"]
                pred = db.run_query(pred_sql).df
            else:
                agent = create_agent(db, provider=provider, model=args.model)
                result = agent.ask(q["question"])
                total_in += result.input_tokens
                total_out += result.output_tokens
                answer = result.answer
                final = result.final_query
                pred_sql = final.sql if final else None
                pred = final.df if final else None
            correct = pred is not None and results_match(gold, pred, q["order_matters"])
        except Exception as exc:
            correct, error = False, f"{type(exc).__name__}: {exc}"
        seconds = time.time() - start
        by_level[q["difficulty"]]["total"] += 1
        by_level[q["difficulty"]]["correct"] += int(correct)
        rows.append({**q, "pred_sql": pred_sql, "correct": correct, "error": error, "answer": answer,
                     "seconds": round(seconds, 1)})
        print(f"[{'PASS' if correct else 'FAIL'}] #{q['id']:>2} ({q['difficulty']}) {q['question'][:70]}"
              + (f"  -> {error}" if error else ""))

    n_correct = sum(r["correct"] for r in rows)
    print("\n=== Execution accuracy ===")
    for level in ("easy", "medium", "hard"):
        c = by_level.get(level)
        if c:
            print(f"{level:>6}: {c['correct']}/{c['total']} ({100 * c['correct'] / c['total']:.0f}%)")
    print(f"{'total':>6}: {n_correct}/{len(rows)} ({100 * n_correct / len(rows):.1f}%)")
    if not args.dry_run:
        print(f"Tokens: {total_in:,} in / {total_out:,} out")

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    summary = {
        "provider": provider,
        "model": "dry-run" if args.dry_run else (args.model or model_name(provider)),
        "accuracy": n_correct / len(rows),
        "by_difficulty": {k: dict(v) for k, v in by_level.items()},
        "results": rows,
    }
    path = out_dir / f"eval-{stamp}.json"
    path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"Saved details to {path.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
