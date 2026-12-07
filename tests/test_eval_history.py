import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.eval_history import append_run, detect_regressions, load_history, print_trend  # noqa: E402


def test_append_run_writes_a_jsonl_line(tmp_path):
    history_path = tmp_path / "eval_history.jsonl"
    record = append_run("evaluate_retrieval", {"avg_precision": 0.8}, True, history_path=history_path)

    assert history_path.exists()
    assert record["script"] == "evaluate_retrieval"
    assert record["metrics"] == {"avg_precision": 0.8}
    assert record["passed"] is True
    assert "timestamp" in record


def test_load_history_filters_by_script(tmp_path):
    history_path = tmp_path / "eval_history.jsonl"
    append_run("evaluate_retrieval", {"avg_precision": 0.8}, True, history_path=history_path)
    append_run("evaluate_generation", {"faithfulness_rate": 1.0}, True, history_path=history_path)
    append_run("evaluate_retrieval", {"avg_precision": 0.6}, False, history_path=history_path)

    retrieval_only = load_history("evaluate_retrieval", history_path=history_path)
    assert len(retrieval_only) == 2
    assert all(r["script"] == "evaluate_retrieval" for r in retrieval_only)

    everything = load_history(history_path=history_path)
    assert len(everything) == 3


def test_load_history_returns_empty_list_when_file_missing(tmp_path):
    missing = tmp_path / "does_not_exist.jsonl"
    assert load_history("evaluate_retrieval", history_path=missing) == []


def test_load_history_skips_malformed_lines(tmp_path):
    history_path = tmp_path / "eval_history.jsonl"
    history_path.write_text('{"script": "evaluate_retrieval", "metrics": {}, "passed": true, "timestamp": 1}\nnot json\n', encoding="utf-8")
    records = load_history(history_path=history_path)
    assert len(records) == 1


def test_detect_regressions_flags_decreased_numeric_metrics():
    previous = {"avg_precision": 0.8, "avg_recall": 0.7}
    current = {"avg_precision": 0.6, "avg_recall": 0.7}
    regressions = detect_regressions(previous, current)
    assert len(regressions) == 1
    assert "avg_precision" in regressions[0]


def test_detect_regressions_ignores_non_numeric_metrics():
    previous = {"faithfulness_label": "yes"}
    current = {"faithfulness_label": "no"}
    assert detect_regressions(previous, current) == []


def test_detect_regressions_empty_when_metrics_improve_or_stay_same():
    previous = {"avg_precision": 0.7}
    current = {"avg_precision": 0.9}
    assert detect_regressions(previous, current) == []


def test_print_trend_handles_no_prior_history(capsys, tmp_path):
    missing = tmp_path / "does_not_exist.jsonl"
    print_trend("evaluate_retrieval", history_path=missing)
    out = capsys.readouterr().out
    assert "No prior history" in out


def test_print_trend_reports_regression(capsys, tmp_path):
    history_path = tmp_path / "eval_history.jsonl"
    append_run("evaluate_retrieval", {"avg_precision": 0.9}, True, history_path=history_path)
    append_run("evaluate_retrieval", {"avg_precision": 0.5}, False, history_path=history_path)

    print_trend("evaluate_retrieval", history_path=history_path)

    out = capsys.readouterr().out
    assert "REGRESSION" in out
    assert "avg_precision" in out
