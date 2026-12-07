"""Eval-run trend tracking: a single eval run tells you pass/fail *today*, not
whether quality is drifting over time. Before this module, every eval
script (evaluate_retrieval.py, evaluate_generation.py, evaluate_tables.py)
was a stateless snapshot printed to stdout and discarded - there was no way
to tell a one-off blip apart from a real regression introduced by a
chunking/prompt/model change, short of a human remembering last run's
numbers.

append_run appends one JSON line per invocation to a shared history file;
print_trend reads the last N runs for a given script back out and prints
them alongside a simple regression flag (any tracked metric that dropped
versus the immediately preceding run). Each of the three eval scripts calls
both at the end of main().
"""

import json
import time
from pathlib import Path

DEFAULT_HISTORY_PATH = Path(__file__).parent / "eval_history.jsonl"


def append_run(script: str, metrics: dict, passed: bool, history_path: Path = DEFAULT_HISTORY_PATH) -> dict:
    """Appends one run record and returns it. 'metrics' should be a flat
    dict of numeric (or otherwise comparable) values - e.g.
    {"avg_precision": 0.82, "avg_recall": 0.71}."""
    record = {"timestamp": time.time(), "script": script, "metrics": metrics, "passed": passed}
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


def load_history(script: str | None = None, history_path: Path = DEFAULT_HISTORY_PATH) -> list[dict]:
    if not history_path.exists():
        return []
    records = []
    with history_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if script is None or record.get("script") == script:
                records.append(record)
    return records


def detect_regressions(previous_metrics: dict, current_metrics: dict) -> list[str]:
    """Returns a list of "metric_name: old -> new" strings for every numeric
    metric present in both runs that decreased. Non-numeric metrics (e.g. a
    qualitative label) are skipped rather than compared."""
    regressions = []
    for key, current_value in current_metrics.items():
        previous_value = previous_metrics.get(key)
        if not isinstance(current_value, (int, float)) or not isinstance(previous_value, (int, float)):
            continue
        if current_value < previous_value:
            regressions.append(f"{key}: {previous_value:.3f} -> {current_value:.3f}")
    return regressions


def print_trend(script: str, history_path: Path = DEFAULT_HISTORY_PATH, last_n: int = 10) -> None:
    records = load_history(script, history_path)[-last_n:]
    if not records:
        print(f"\nNo prior history for '{script}' yet - this is the first recorded run.")
        return

    print(f"\nTrend for '{script}' (last {len(records)} run(s)):")
    previous_metrics: dict | None = None
    for record in records:
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(record["timestamp"]))
        metrics_str = ", ".join(f"{k}={v}" for k, v in record["metrics"].items())
        print(f"  {ts} passed={record['passed']} {{{metrics_str}}}")
        if previous_metrics is not None:
            regressions = detect_regressions(previous_metrics, record["metrics"])
            for regression in regressions:
                print(f"    REGRESSION vs previous run: {regression}")
        previous_metrics = record["metrics"]
