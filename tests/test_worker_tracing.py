"""worker.py's tracing: one trace from upload to indexed, and the queue-wait
metric. Uses fake S3 objects and an in-memory exporter - no AWS, no collector.

Context: S3 -> SQS carries no trace headers, so POST /documents stores the
W3C traceparent as the object's user metadata and the worker reads it back
with a HEAD request before it starts working on the paper."""

from datetime import datetime, timedelta, timezone

import pytest
from prometheus_client import REGISTRY

pytest.importorskip("opentelemetry.sdk.trace")

import worker  # noqa: E402
from app import telemetry  # noqa: E402
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402
from opentelemetry.trace import SpanKind, StatusCode  # noqa: E402


@pytest.fixture
def exporter(monkeypatch):
    provider = TracerProvider()
    memory = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    monkeypatch.setattr(telemetry, "_tracer", lambda: provider.get_tracer("test"))
    monkeypatch.setattr(telemetry, "_enabled", True)
    return memory


class FakeS3:
    def __init__(self, metadata=None, fail=False):
        self.metadata = metadata or {}
        self.fail = fail
        self.head_calls = []

    def head_object(self, **kwargs):
        self.head_calls.append(kwargs)
        if self.fail:
            raise RuntimeError("S3 unavailable")
        return {"Metadata": self.metadata}


def _record(event="ObjectCreated:Put", key="abc_paper.pdf", event_time=None):
    record = {"eventName": event, "s3": {"bucket": {"name": "my-pdf-bucket"}, "object": {"key": key}}}
    if event_time is not None:
        record["eventTime"] = event_time
    return record


def _queue_wait_sum():
    return REGISTRY.get_sample_value("paperparser_ingestion_queue_wait_seconds_sum") or 0.0


def _queue_wait_count():
    return REGISTRY.get_sample_value("paperparser_ingestion_queue_wait_seconds_count") or 0.0


def test_carrier_is_read_from_s3_metadata_with_a_head_request(exporter):
    s3 = FakeS3({"traceparent": "00-" + "a" * 32 + "-" + "b" * 16 + "-01"})
    assert worker._upload_trace_carrier(_record(), s3)["traceparent"].startswith("00-")
    assert s3.head_calls == [{"Bucket": "my-pdf-bucket", "Key": "abc_paper.pdf"}]


def test_no_head_request_when_tracing_is_off(monkeypatch):
    monkeypatch.setattr(telemetry, "_enabled", False)
    s3 = FakeS3({"traceparent": "x"})
    assert worker._upload_trace_carrier(_record(), s3) == {}
    assert s3.head_calls == []  # the common (untraced) path costs nothing extra


def test_a_failing_head_request_never_fails_ingestion(exporter):
    assert worker._upload_trace_carrier(_record(), FakeS3(fail=True)) == {}


@pytest.mark.parametrize(
    "raw",
    [
        (datetime.now(timezone.utc) - timedelta(seconds=30)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
        (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat(),
        (datetime.now(timezone.utc) - timedelta(seconds=30)).replace(tzinfo=None).isoformat(),  # naive = UTC
    ],
)
def test_queue_wait_parses_the_s3_event_time_formats(raw):
    wait = worker._queue_wait_seconds(_record(event_time=raw))
    assert 28 <= wait <= 40


def test_queue_wait_is_none_without_a_usable_time_and_never_negative():
    assert worker._queue_wait_seconds(_record()) is None
    assert worker._queue_wait_seconds(_record(event_time="not a date")) is None
    future = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    assert worker._queue_wait_seconds(_record(event_time=future)) == 0.0  # clock skew


def test_process_record_continues_the_uploads_trace_and_records_queue_wait(exporter, monkeypatch):
    with telemetry.span("POST /documents", kind="server") as upload:
        metadata = telemetry.inject_traceparent()
    seen = {}

    def inner(record, s3_client, qdrant_client, model_dict):
        seen["trace_id"] = telemetry.current_trace_id()  # what bind_trace_id will stamp on every log line

    monkeypatch.setattr(worker, "_process_record_inner", inner)
    waited_before, count_before = _queue_wait_sum(), _queue_wait_count()
    event_time = (datetime.now(timezone.utc) - timedelta(seconds=45)).isoformat()

    worker._process_record(_record(event_time=event_time), FakeS3(metadata), None, {})

    spans = {s.name: s for s in exporter.get_finished_spans()}
    ingest = spans["ingest.document"]
    assert ingest.context.trace_id == upload.get_span_context().trace_id  # ONE trace, upload -> indexing
    assert ingest.parent.span_id == upload.get_span_context().span_id
    assert ingest.kind == SpanKind.CONSUMER
    assert ingest.attributes["document.object_key"] == "abc_paper.pdf"
    assert 44 <= ingest.attributes["ingest.queue_wait_s"] <= 60
    assert seen["trace_id"] == format(upload.get_span_context().trace_id, "032x")
    assert _queue_wait_count() == count_before + 1
    assert 44 <= _queue_wait_sum() - waited_before <= 60


def test_an_object_that_did_not_come_through_the_api_starts_a_new_trace(exporter, monkeypatch):
    monkeypatch.setattr(worker, "_process_record_inner", lambda *a, **k: None)
    worker._process_record(_record(), FakeS3({}), None, {})
    assert next(iter(exporter.get_finished_spans())).parent is None


def test_delete_events_skip_the_head_request_and_the_queue_wait_metric(exporter, monkeypatch):
    monkeypatch.setattr(worker, "_process_record_inner", lambda *a, **k: None)
    s3 = FakeS3({"traceparent": "x"})
    count_before = _queue_wait_count()
    event_time = (datetime.now(timezone.utc) - timedelta(seconds=300)).isoformat()

    worker._process_record(_record(event="ObjectRemoved:Delete", event_time=event_time), s3, None, {})

    assert s3.head_calls == []
    assert _queue_wait_count() == count_before
    assert [s.name for s in exporter.get_finished_spans()] == ["ingest.delete_paper"]


def test_a_failed_ingestion_marks_its_span_as_an_error_and_still_raises(exporter, monkeypatch):
    def inner(*args, **kwargs):
        raise RuntimeError("marker crashed")

    monkeypatch.setattr(worker, "_process_record_inner", inner)
    with pytest.raises(RuntimeError, match="marker crashed"):  # SQS must still see the failure
        worker._process_record(_record(), FakeS3({}), None, {})
    span = next(iter(exporter.get_finished_spans()))
    assert span.status.status_code == StatusCode.ERROR
