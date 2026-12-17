"""app.telemetry: spans, trace-id correlation, propagation across the S3 -> SQS
hop, and the sampler that keeps an idle system from emitting noise traces.

Uses an in-memory exporter, so no collector is needed. Skipped when the
OpenTelemetry SDK is not installed (the app itself runs fine without it).
"""

from types import SimpleNamespace

import pytest
from prometheus_client import CollectorRegistry, Histogram

from app import telemetry

pytest.importorskip("opentelemetry.sdk.trace")

from opentelemetry import trace  # noqa: E402
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402
from opentelemetry.trace import SpanKind, StatusCode  # noqa: E402


@pytest.fixture
def exporter(monkeypatch):
    """Routes app.telemetry's tracer to a private in-memory provider (the
    global provider can only be installed once per process)."""
    provider = TracerProvider()
    memory = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    monkeypatch.setattr(telemetry, "_tracer", lambda: provider.get_tracer("test"))
    monkeypatch.setattr(telemetry, "_enabled", True)
    return memory


def _by_name(exporter):
    return {s.name: s for s in exporter.get_finished_spans()}


def test_tracing_is_off_unless_enabled(monkeypatch):
    monkeypatch.setattr(telemetry, "_configured", False)
    monkeypatch.setattr(telemetry, "_enabled", False)
    assert telemetry.configure_tracing("x") is False
    assert telemetry.tracing_enabled() is False


def test_nested_spans_and_attribute_cleaning(exporter):
    with telemetry.span("outer"):
        with telemetry.span("inner", count=3, skipped=None, obj={"a": 1}):
            pass
    spans = _by_name(exporter)
    inner, outer = spans["inner"], spans["outer"]
    assert inner.parent.span_id == outer.context.span_id
    assert inner.attributes["count"] == 3
    assert "skipped" not in inner.attributes  # None is dropped, not exported as "None"
    assert inner.attributes["obj"] == "{'a': 1}"  # non-primitive values are stringified


def test_span_records_the_exception_and_reraises(exporter):
    with pytest.raises(ValueError):
        with telemetry.span("boom"):
            raise ValueError("bad input")
    span = _by_name(exporter)["boom"]
    assert span.status.status_code == StatusCode.ERROR
    assert any(event.name == "exception" for event in span.events)


def test_traced_decorator_keeps_function_identity_and_wraps_in_span(exporter):
    @telemetry.traced("work", component="x")
    def do_work(value):
        """docstring"""
        telemetry.set_attributes(result=value * 2)
        return value * 2

    assert do_work(21) == 42
    assert do_work.__name__ == "do_work" and do_work.__doc__ == "docstring"
    span = _by_name(exporter)["work"]
    assert span.attributes["component"] == "x" and span.attributes["result"] == 42


def test_new_trace_id_is_the_otel_trace_id_inside_a_span_else_a_uuid(exporter):
    outside = telemetry.new_trace_id()
    assert len(outside) == 36 and outside.count("-") == 4  # uuid4, the old behaviour

    with telemetry.span("req") as current:
        inside = telemetry.new_trace_id()
        assert inside == format(current.get_span_context().trace_id, "032x")
        assert telemetry.current_trace_id() == inside


def test_traceparent_round_trip_continues_the_same_trace(exporter):
    """What POST /documents writes as S3 metadata and the worker reads back."""
    with telemetry.span("POST /documents") as upload:
        carrier = telemetry.inject_traceparent()
    assert carrier["traceparent"].startswith("00-")

    # S3 hands user metadata back lower-cased; be tolerant of any case.
    for key in ("traceparent", "Traceparent"):
        exporter.clear()
        with telemetry.continue_trace({key: carrier["traceparent"]}, "ingest.document", queue_wait=4.5):
            pass
        ingest = _by_name(exporter)["ingest.document"]
        assert ingest.context.trace_id == upload.get_span_context().trace_id
        assert ingest.parent.span_id == upload.get_span_context().span_id
        assert ingest.kind == SpanKind.CONSUMER
        assert ingest.attributes["queue_wait"] == 4.5


@pytest.mark.parametrize("carrier", [None, {}, {"traceparent": "garbage"}, {"unrelated": "x"}])
def test_missing_or_invalid_context_starts_a_fresh_root_trace(exporter, carrier):
    with telemetry.continue_trace(carrier, "ingest.document"):
        pass
    assert _by_name(exporter)["ingest.document"].parent is None


def test_inject_without_an_active_span_is_empty(exporter):
    assert telemetry.inject_traceparent() == {}


def test_detached_span_is_not_current_and_records_errors(exporter):
    handle = telemetry.start_detached_span("openai.generation_stream", kind="client")
    assert telemetry.current_trace_id() is None  # never made current
    telemetry.end_span(handle, RuntimeError("stream broke"), time_to_first_token_s=0.4)
    span = _by_name(exporter)["openai.generation_stream"]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["time_to_first_token_s"] == 0.4
    assert span.kind == SpanKind.CLIENT
    telemetry.end_span(None)  # tolerated


def test_stage_observes_the_histogram_even_when_the_block_fails(exporter):
    registry = CollectorRegistry()
    histogram = Histogram("stage_seconds", "x", ["stage"], registry=registry)
    with pytest.raises(RuntimeError):
        with telemetry.stage("ingest.parse", histogram, "parse"):
            raise RuntimeError("parser crashed")
    with telemetry.stage("ingest.parse", histogram, "parse"):
        pass
    assert registry.get_sample_value("stage_seconds_count", {"stage": "parse"}) == 2
    assert _by_name(exporter)["ingest.parse"] is not None


def test_annotate_llm_result_records_model_and_usage(exporter):
    result = SimpleNamespace(model="gpt-4o-mini", usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30))
    with telemetry.span("openai.generation"):
        telemetry.annotate_llm_result(result)
    attrs = _by_name(exporter)["openai.generation"].attributes
    assert attrs["gen_ai.response.model"] == "gpt-4o-mini"
    assert attrs["gen_ai.usage.input_tokens"] == 120 and attrs["gen_ai.usage.output_tokens"] == 30


def test_sampler_drops_lone_client_spans_but_keeps_real_work():
    """An idle worker polls SQS / Postgres constantly; those root client
    spans must not become one-span traces. Real work, and client calls made
    *within* it, are kept."""
    provider = TracerProvider(sampler=telemetry._build_sampler(1.0))
    memory = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    tracer = provider.get_tracer("t")

    tracer.start_span("SQS.ReceiveMessage", kind=SpanKind.CLIENT).end()  # orphan -> dropped
    with tracer.start_as_current_span("ingest.document", kind=SpanKind.CONSUMER):
        tracer.start_span("S3.GetObject", kind=SpanKind.CLIENT).end()  # child -> kept
    names = sorted(s.name for s in memory.get_finished_spans())
    assert names == ["S3.GetObject", "ingest.document"]


def test_sampler_honours_the_ratio_for_root_work():
    provider = TracerProvider(sampler=telemetry._build_sampler(0.0))
    memory = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    with provider.get_tracer("t").start_as_current_span("request", kind=SpanKind.SERVER):
        pass
    assert memory.get_finished_spans() == ()


def test_everything_is_a_noop_without_the_packages(monkeypatch):
    monkeypatch.setattr(telemetry, "_OTEL_API", False)
    with telemetry.span("x") as current:
        assert current is None
    with telemetry.continue_trace({"traceparent": "x"}, "y") as current:
        assert current is None
    assert telemetry.inject_traceparent() == {}
    assert telemetry.current_trace_id() is None
    assert len(telemetry.new_trace_id()) == 36
    telemetry.set_attributes(a=1)  # must not raise
    assert telemetry.start_detached_span("z") is None
