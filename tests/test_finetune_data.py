import json

from app import finetune_data


def test_log_training_example_writes_jsonl_line(tmp_path, monkeypatch):
    target = tmp_path / "nested" / "finetune_examples.jsonl"
    monkeypatch.setenv("FINETUNE_DATA_PATH", str(target))

    finetune_data.log_training_example("entity_extraction", "some input", '{"tools": []}')

    assert target.exists()
    line = target.read_text(encoding="utf-8").strip()
    record = json.loads(line)
    assert record == {"kind": "entity_extraction", "input": "some input", "output": '{"tools": []}'}


def test_log_training_example_appends_multiple_lines(tmp_path, monkeypatch):
    target = tmp_path / "finetune_examples.jsonl"
    monkeypatch.setenv("FINETUNE_DATA_PATH", str(target))

    finetune_data.log_training_example("text_to_sql", "in1", "out1")
    finetune_data.log_training_example("text_to_sql", "in2", "out2")

    lines = target.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["input"] == "in1"
    assert json.loads(lines[1])["input"] == "in2"


def test_log_training_example_swallows_write_errors(monkeypatch, tmp_path):
    # Point at a path whose parent can't be created (a file, not a dir) to
    # force an exception, and confirm it never propagates.
    blocked = tmp_path / "blocked_file"
    blocked.write_text("not a directory")
    monkeypatch.setenv("FINETUNE_DATA_PATH", str(blocked / "sub" / "examples.jsonl"))

    finetune_data.log_training_example("entity_extraction", "in", "out")
