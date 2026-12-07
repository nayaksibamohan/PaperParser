import logging

from app import trace_context
from app.logging_config import JsonFormatter, TraceIdFilter, get_logger


def test_get_trace_id_defaults_to_none():
    assert trace_context.get_trace_id() is None


def test_set_and_reset_trace_id():
    token = trace_context.set_trace_id("abc-123")
    assert trace_context.get_trace_id() == "abc-123"
    trace_context.reset_trace_id(token)
    assert trace_context.get_trace_id() is None


def test_bind_trace_id_context_manager_resets_on_exit():
    with trace_context.bind_trace_id("xyz-789"):
        assert trace_context.get_trace_id() == "xyz-789"
    assert trace_context.get_trace_id() is None


def test_bind_trace_id_resets_even_on_exception():
    try:
        with trace_context.bind_trace_id("boom-trace"):
            assert trace_context.get_trace_id() == "boom-trace"
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert trace_context.get_trace_id() is None


def test_nested_bind_restores_outer_trace_id():
    with trace_context.bind_trace_id("outer"):
        with trace_context.bind_trace_id("inner"):
            assert trace_context.get_trace_id() == "inner"
        assert trace_context.get_trace_id() == "outer"
    assert trace_context.get_trace_id() is None


# --- Integration with logging: this is the actual gap-closing behavior -----
# (trace_id reaching log lines emitted from modules that never accept or
# forward a trace_id parameter, e.g. app/retrieval.py, app/generation.py).
#
# Tested directly against TraceIdFilter.filter() + JsonFormatter.format()
# rather than through configure_logging()'s installed handler: this app's
# logger.info() calls happen on a per-module CHILD logger (e.g.
# "app.retrieval"), and Handler.filter() (not Logger.filter()) is what runs
# for records reaching a handler regardless of which logger they came from -
# so the filter must live on the handler, which is exactly what
# configure_logging() does. Exercising the filter+formatter directly is more
# robust than asserting on captured process stdout, which interacts poorly
# with pytest's own logging/capture fixtures and with this module's
# call-once-per-process configure_logging() guard.


def _make_record(logger_name: str, message: str, extra: dict | None = None) -> logging.LogRecord:
    record = logging.LogRecord(
        name=logger_name, level=logging.INFO, pathname=__file__, lineno=1, msg=message, args=None, exc_info=None
    )
    for key, value in (extra or {}).items():
        setattr(record, key, value)
    return record


def test_trace_id_filter_stamps_bound_trace_id_onto_unrelated_log_call():
    record = _make_record("some.deep.module", "deep_module_event", {"some_field": "value"})

    with trace_context.bind_trace_id("trace-in-deep-module"):
        TraceIdFilter().filter(record)

    assert record.trace_id == "trace-in-deep-module"
    assert JsonFormatter().format(record)  # noqa: no exception formatting a real record


def test_trace_id_filter_does_not_stamp_when_nothing_bound():
    record = _make_record("some.deep.module", "deep_module_event")

    TraceIdFilter().filter(record)

    assert not hasattr(record, "trace_id")


def test_trace_id_filter_does_not_overwrite_explicit_trace_id():
    record = _make_record("some.deep.module", "explicit_event", {"trace_id": "explicit-trace"})

    with trace_context.bind_trace_id("bound-trace"):
        TraceIdFilter().filter(record)

    assert record.trace_id == "explicit-trace"


def test_trace_id_filter_returns_true_so_the_record_is_never_dropped():
    record = _make_record("some.deep.module", "event")
    assert TraceIdFilter().filter(record) is True


def test_json_formatter_includes_trace_id_in_final_output():
    import json

    record = _make_record("some.deep.module", "deep_module_event")
    with trace_context.bind_trace_id("trace-abc"):
        TraceIdFilter().filter(record)
    payload = json.loads(JsonFormatter().format(record))
    assert payload["trace_id"] == "trace-abc"
    assert payload["message"] == "deep_module_event"


def test_get_logger_is_unaffected_by_trace_context(monkeypatch):
    # Sanity check that get_logger() itself still works normally (doesn't
    # require a bound trace_id, doesn't raise) - the mechanism is purely
    # additive via the filter.
    logger = get_logger("some.deep.module")
    logger.info("no_trace_bound_event")
