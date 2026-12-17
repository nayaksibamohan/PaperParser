"""Text-to-SQL evaluation harness for the tabular RAG path (app/tables.py),
so the text-to-SQL path is evaluated as its own component.

Uses app.tables.diagnose_table_query rather than answer_from_tables, which
distinguishes *why* a query produced no answer (no schemas ingested yet vs.
the model said NOT_APPLICABLE vs. generated SQL was rejected by validation
[even after a repair attempt] vs. valid SQL raised at execution time) -
answer_from_tables collapses all of these to a single None for production
use, which made this script's old executed_ok field tautologically equal to
sql_generated (there was no way to tell a broken generator from a
not-yet-ingested paper).

ASSUMPTION: The inline test cases below are written generically against
"Table 1" of sample.pdf (see eval/eval_dataset.json's notes: "Table 1 shows
the components in the real-time infrastructure used by the representative
use case for each category"), asking only for a non-empty row count rather
than exact cell values, since this script doesn't have ground-truth access
to the table's exact column names as extracted by marker-pdf. Adjust
`TEST_CASES` once the real extracted schema is known (e.g. via
`python -c "from app.tables import get_table_schemas; print(get_table_schemas(['sample.pdf']))"`).

Usage:
    python eval/evaluate_tables.py [--filenames sample.pdf]

Requires a populated Postgres table store (i.e. sample.pdf already ingested) to
actually run - `--help` works without it.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.tables import diagnose_table_query  # noqa: E402
from eval.eval_history import append_run, print_trend  # noqa: E402

RUBRIC_PATH = Path(__file__).parent / "rubric.json"


def _load_rubric() -> dict:
    if not RUBRIC_PATH.exists():
        return {}
    return json.loads(RUBRIC_PATH.read_text(encoding="utf-8"))


TEST_CASES = [
    {
        "question": "What components are listed in Table 1 of the paper?",
        "filenames": ["sample.pdf"],
        "expect_non_empty": True,
    },
    {
        "question": "How many rows are in Table 1?",
        "filenames": ["sample.pdf"],
        "expect_non_empty": True,
    },
    {
        "question": "List every category and component from the representative use case table.",
        "filenames": ["sample.pdf"],
        "expect_non_empty": True,
    },
]


def evaluate_case(case: dict) -> dict:
    diagnosis = diagnose_table_query(case["question"], filenames=case["filenames"])
    status = diagnosis["status"]
    table_answer = diagnosis["table_answer"]

    sql_generated = status not in ("no_schemas", "not_applicable")
    executed_ok = status == "ok"
    row_count = len(table_answer.rows) if table_answer is not None else 0
    passed = executed_ok and (row_count > 0) == case["expect_non_empty"]

    return {
        "question": case["question"],
        "status": status,
        "sql_generated": sql_generated,
        "sql": diagnosis["sql"],
        "executed_ok": executed_ok,
        "row_count": row_count,
        "passed": passed,
    }


def main() -> None:
    rubric = _load_rubric()
    default_min_pass_rate = float(
        rubric.get("metrics", {}).get("text_to_sql_pass_rate", {}).get("minimum_acceptable", 0.0)
    )

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--filenames",
        nargs="*",
        default=None,
        help="Restrict test cases to these filenames instead of each case's own default",
    )
    parser.add_argument(
        "--min-pass-rate",
        type=float,
        default=default_min_pass_rate,
        help=f"Exit non-zero if the pass rate falls below this (rubric default: {default_min_pass_rate})",
    )
    args = parser.parse_args()

    cases = TEST_CASES
    if args.filenames:
        cases = [{**c, "filenames": args.filenames} for c in cases]

    results = [evaluate_case(case) for case in cases]

    for r in results:
        print(f"Question: {r['question']}")
        print(f"  status={r['status']} sql_generated={r['sql_generated']} executed_ok={r['executed_ok']} row_count={r['row_count']}")
        if r["sql"]:
            print(f"  sql: {r['sql']}")
        print(f"  passed={r['passed']}")

    pass_count = sum(1 for r in results if r["passed"])
    pass_rate = pass_count / len(results) if results else 0.0
    print(f"\nPassed {pass_count}/{len(results)} table test cases (pass rate {pass_rate:.2f}).")

    status_counts: dict[str, int] = {}
    for r in results:
        status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1
    print(f"Status breakdown: {status_counts}")

    passed = pass_rate >= args.min_pass_rate
    append_run("evaluate_tables", {"pass_rate": pass_rate, "pass_count": pass_count, "total": len(results)}, passed)
    print_trend("evaluate_tables")

    if not passed:
        print("Text-to-SQL pass rate below threshold.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
