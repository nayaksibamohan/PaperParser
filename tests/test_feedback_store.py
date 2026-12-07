import json
from pathlib import Path

from app import feedback_store


def test_lookup_qa_returns_none_for_unknown_trace_id():
    assert feedback_store.lookup_qa("unknown-trace-id-xyz") is None


def test_remember_qa_then_lookup_round_trips():
    feedback_store.remember_qa("trace-1", "What is X?", "X is a database.")
    qa = feedback_store.lookup_qa("trace-1")
    assert qa == {"question": "What is X?", "answer": "X is a database."}


def test_remember_qa_stores_citations_when_provided():
    citations = [{"filename": "paper.pdf", "page_number": 3}]
    feedback_store.remember_qa("trace-with-citations", "What is X?", "X is a database.", citations)
    qa = feedback_store.lookup_qa("trace-with-citations")
    assert qa == {"question": "What is X?", "answer": "X is a database.", "citations": citations}


def test_remember_qa_omits_citations_key_when_empty_list_given():
    feedback_store.remember_qa("trace-empty-citations", "What is X?", "X is a database.", [])
    qa = feedback_store.lookup_qa("trace-empty-citations")
    assert qa == {"question": "What is X?", "answer": "X is a database."}


def test_record_feedback_writes_jsonl_line_with_question_and_answer(tmp_path, monkeypatch):
    log_path = tmp_path / "nested" / "feedback.jsonl"
    monkeypatch.setattr(feedback_store, "FEEDBACK_LOG_PATH", str(log_path))

    feedback_store.remember_qa("trace-2", "What is Y?", "Y is a framework.")
    feedback_store.record_feedback("trace-2", "up", "very helpful")

    assert log_path.exists()
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["trace_id"] == "trace-2"
    assert record["rating"] == "up"
    assert record["comment"] == "very helpful"
    assert record["question"] == "What is Y?"
    assert record["answer"] == "Y is a framework."


def test_record_feedback_for_unknown_trace_id_still_writes_with_null_qa(tmp_path, monkeypatch):
    log_path = tmp_path / "feedback.jsonl"
    monkeypatch.setattr(feedback_store, "FEEDBACK_LOG_PATH", str(log_path))

    feedback_store.record_feedback("never-seen-trace", "down", None)

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    record = json.loads(lines[0])
    assert record["question"] is None
    assert record["answer"] is None


# --- Feedback consumer: iter_all_feedback / iter_negative_feedback ----------
# (closes the "write-only" gap - without a reader, nothing could ever act on
# recorded feedback.)


def test_iter_all_feedback_returns_empty_list_when_file_missing(tmp_path):
    missing_path = tmp_path / "does_not_exist.jsonl"
    assert feedback_store.iter_all_feedback(str(missing_path)) == []


def test_iter_all_feedback_reads_every_line(tmp_path):
    log_path = tmp_path / "feedback.jsonl"
    log_path.write_text(
        json.dumps({"trace_id": "t1", "rating": "up"}) + "\n" + json.dumps({"trace_id": "t2", "rating": "down"}) + "\n",
        encoding="utf-8",
    )
    records = feedback_store.iter_all_feedback(str(log_path))
    assert len(records) == 2
    assert {r["trace_id"] for r in records} == {"t1", "t2"}


def test_iter_all_feedback_skips_malformed_lines(tmp_path):
    log_path = tmp_path / "feedback.jsonl"
    log_path.write_text('{"trace_id": "t1", "rating": "up"}\nnot json\n\n', encoding="utf-8")
    records = feedback_store.iter_all_feedback(str(log_path))
    assert len(records) == 1
    assert records[0]["trace_id"] == "t1"


def test_iter_negative_feedback_filters_to_down_with_question(tmp_path):
    log_path = tmp_path / "feedback.jsonl"
    records = [
        {"trace_id": "t1", "rating": "up", "question": "q1", "answer": "a1"},
        {"trace_id": "t2", "rating": "down", "question": "q2", "answer": "a2"},
        {"trace_id": "t3", "rating": "down", "question": None, "answer": None},
    ]
    log_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    negative = feedback_store.iter_negative_feedback(str(log_path))
    assert len(negative) == 1
    assert negative[0]["trace_id"] == "t2"


# --- Automatic flywheel: negative feedback -> finetune data + eval set ------


def test_negative_feedback_with_comment_logs_a_finetune_example(tmp_path, monkeypatch):
    log_path = tmp_path / "feedback.jsonl"
    monkeypatch.setattr(feedback_store, "FEEDBACK_LOG_PATH", str(log_path))

    logged = []
    monkeypatch.setattr(feedback_store, "log_training_example", lambda kind, i, o: logged.append((kind, i, o)))
    monkeypatch.setattr(feedback_store, "append_to_eval_dataset", lambda entries: 0)

    feedback_store.remember_qa("trace-3", "What is X?", "wrong answer")
    feedback_store.record_feedback("trace-3", "down", "X is actually a distributed key-value store.")

    assert logged == [("feedback_correction", "What is X?", "X is actually a distributed key-value store.")]


def test_negative_feedback_grows_eval_dataset_from_remembered_citations(tmp_path, monkeypatch):
    log_path = tmp_path / "feedback.jsonl"
    monkeypatch.setattr(feedback_store, "FEEDBACK_LOG_PATH", str(log_path))
    monkeypatch.setattr(feedback_store, "log_training_example", lambda *a: None)

    appended = []
    monkeypatch.setattr(feedback_store, "append_to_eval_dataset", lambda entries: appended.extend(entries) or len(entries))

    citations = [
        {"filename": "paper.pdf", "page_number": 3},
        {"filename": "paper.pdf", "page_number": 5},
        {"filename": "other.pdf", "page_number": 1},
    ]
    feedback_store.remember_qa("trace-4", "What is X?", "wrong answer", citations)
    feedback_store.record_feedback("trace-4", "down", "The correct answer is Y.")

    by_filename = {e["filename"]: e for e in appended}
    assert set(by_filename) == {"paper.pdf", "other.pdf"}
    assert by_filename["paper.pdf"]["relevant_pages"] == [3, 5]
    assert by_filename["paper.pdf"]["query"] == "What is X?"
    assert by_filename["paper.pdf"]["expected_answer_summary"] == "The correct answer is Y."
    assert by_filename["other.pdf"]["relevant_pages"] == [1]


def test_negative_feedback_without_citations_skips_eval_growth(tmp_path, monkeypatch):
    log_path = tmp_path / "feedback.jsonl"
    monkeypatch.setattr(feedback_store, "FEEDBACK_LOG_PATH", str(log_path))
    monkeypatch.setattr(feedback_store, "log_training_example", lambda *a: None)

    def fail_if_called(entries):
        raise AssertionError("append_to_eval_dataset should not be called with no remembered citations")

    monkeypatch.setattr(feedback_store, "append_to_eval_dataset", fail_if_called)

    feedback_store.remember_qa("trace-5", "What is X?", "wrong answer")  # no citations
    feedback_store.record_feedback("trace-5", "down", "The correct answer is Y.")


def test_positive_feedback_does_not_trigger_flywheel(tmp_path, monkeypatch):
    log_path = tmp_path / "feedback.jsonl"
    monkeypatch.setattr(feedback_store, "FEEDBACK_LOG_PATH", str(log_path))

    def fail_if_called(*a, **k):
        raise AssertionError("flywheel should not run for a thumbs-up rating")

    monkeypatch.setattr(feedback_store, "log_training_example", fail_if_called)
    monkeypatch.setattr(feedback_store, "append_to_eval_dataset", fail_if_called)

    feedback_store.remember_qa("trace-6", "What is X?", "a good answer", [{"filename": "p.pdf", "page_number": 1}])
    feedback_store.record_feedback("trace-6", "up", "very helpful")


def test_negative_feedback_without_comment_does_not_trigger_flywheel(tmp_path, monkeypatch):
    log_path = tmp_path / "feedback.jsonl"
    monkeypatch.setattr(feedback_store, "FEEDBACK_LOG_PATH", str(log_path))

    def fail_if_called(*a, **k):
        raise AssertionError("flywheel needs a human-supplied correction to act on")

    monkeypatch.setattr(feedback_store, "log_training_example", fail_if_called)
    monkeypatch.setattr(feedback_store, "append_to_eval_dataset", fail_if_called)

    feedback_store.remember_qa("trace-7", "What is X?", "wrong answer", [{"filename": "p.pdf", "page_number": 1}])
    feedback_store.record_feedback("trace-7", "down", None)


def test_flywheel_failure_does_not_break_feedback_recording(tmp_path, monkeypatch):
    """The feedback itself must already be durably written before the
    flywheel runs, and a flywheel failure must not raise back out of
    record_feedback."""
    log_path = tmp_path / "feedback.jsonl"
    monkeypatch.setattr(feedback_store, "FEEDBACK_LOG_PATH", str(log_path))

    def raise_error(*a, **k):
        raise RuntimeError("finetune log unavailable")

    monkeypatch.setattr(feedback_store, "log_training_example", raise_error)
    monkeypatch.setattr(feedback_store, "append_to_eval_dataset", raise_error)

    feedback_store.remember_qa("trace-8", "What is X?", "wrong answer", [{"filename": "p.pdf", "page_number": 1}])
    feedback_store.record_feedback("trace-8", "down", "correction")  # should not raise

    assert log_path.exists()
    record = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert record["trace_id"] == "trace-8"


def test_review_feedback_script_runs_end_to_end(tmp_path, capsys):
    import importlib.util

    log_path = tmp_path / "feedback.jsonl"
    log_path.write_text(
        json.dumps({"trace_id": "t2", "rating": "down", "question": "What is Y?", "answer": "wrong answer", "comment": "hallucinated"}) + "\n",
        encoding="utf-8",
    )

    script_path = Path(__file__).resolve().parent.parent / "eval" / "review_feedback.py"
    spec = importlib.util.spec_from_file_location("review_feedback", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    import sys as sys_module

    old_argv = sys_module.argv
    sys_module.argv = ["review_feedback.py", "--path", str(log_path)]
    try:
        module.main()
    finally:
        sys_module.argv = old_argv

    out = capsys.readouterr().out
    assert "What is Y?" in out
    assert "hallucinated" in out
