"""tests eval/run_eval.py (model drift detection, the automated-
re-evaluation half): eval/ is a script directory, not a package, so it's
loaded via importlib the same way the other eval/*.py tests do."""
import importlib.util
import sys
from pathlib import Path

import pytest

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"


def _load_module(name: str):
    spec = importlib.util.spec_from_file_location(name, EVAL_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def scheduled_eval():
    return _load_module("run_eval")


def test_run_one_calls_main_fn(scheduled_eval):
    called = []
    scheduled_eval._run_one("some_script", lambda: called.append(True))
    assert called == [True]


def test_run_one_restores_sys_argv(scheduled_eval):
    original = list(sys.argv)
    scheduled_eval._run_one("some_script", lambda: None)
    assert sys.argv == original


def test_run_one_sets_argv_to_just_the_script_name(scheduled_eval):
    captured = {}

    def fake_main():
        captured["argv"] = list(sys.argv)

    scheduled_eval._run_one("evaluate_retrieval", fake_main)
    assert captured["argv"] == ["evaluate_retrieval"]


def test_run_one_catches_system_exit_from_a_failed_threshold(scheduled_eval):
    def fake_main():
        sys.exit(1)

    # Must not propagate - a threshold miss is a real signal (already
    # recorded to eval_history.jsonl by the script itself) but shouldn't
    # kill the scheduler loop.
    scheduled_eval._run_one("evaluate_retrieval", fake_main)


def test_run_one_catches_unexpected_crash(scheduled_eval):
    def fake_main():
        raise RuntimeError("no papers ingested yet")

    scheduled_eval._run_one("evaluate_tables", fake_main)


def test_run_all_once_invokes_all_three_scripts(scheduled_eval, monkeypatch):
    calls = []
    monkeypatch.setattr(scheduled_eval, "_run_one", lambda name, main_fn: calls.append(name))

    scheduled_eval.run_all_once()

    assert calls == ["evaluate_retrieval", "evaluate_generation", "evaluate_tables"]
