"""worker._handle_message and friends: lease handling, retry backoff and the
ordering guarantees around deleting a message."""

import dataclasses
import json

import pytest

from tests.vector_helpers import import_worker

worker = import_worker()
from app.sqs_heartbeat import retry_delay_s  # noqa: E402


def _message(receive_count="3", key="a.pdf", event="ObjectCreated:Put") -> dict:
    body = {"Records": [{"eventName": event, "s3": {"bucket": {"name": "b"}, "object": {"key": key}}}]}
    return {
        "MessageId": "m-1",
        "ReceiptHandle": "rh-1",
        "Body": json.dumps(body),
        "Attributes": {"ApproximateReceiveCount": receive_count},
    }


class RecordingSqs:
    """Records every call in one shared, ordered event list."""

    def __init__(self, events, fail_delete=False):
        self.events = events
        self.fail_delete = fail_delete

    def delete_message(self, **kwargs):
        self.events.append(("delete", kwargs["ReceiptHandle"]))
        if self.fail_delete:
            raise ConnectionError("sqs down")

    def change_message_visibility(self, **kwargs):
        self.events.append(("visibility", kwargs["VisibilityTimeout"]))


class FakeHeartbeat:
    def __init__(self, events, lost=False):
        self.events = events
        self.lost = lost

    def stop(self):
        self.events.append(("heartbeat_stop",))


def _handle(sqs, heartbeat, message=None):
    worker._handle_message(message or _message(), object(), sqs, object(), {}, "queue-url", heartbeat)


def test_success_stops_the_heartbeat_before_deleting_the_message(monkeypatch):
    events = []
    monkeypatch.setattr(worker, "_process_record", lambda *a, **k: events.append(("processed",)))

    _handle(RecordingSqs(events), FakeHeartbeat(events))

    assert events == [("processed",), ("heartbeat_stop",), ("delete", "rh-1")]


def test_failure_keeps_the_message_and_schedules_a_backed_off_retry(monkeypatch):
    events = []

    def explode(*a, **k):
        raise RuntimeError("embedding failed")

    monkeypatch.setattr(worker, "_process_record", explode)

    _handle(RecordingSqs(events), FakeHeartbeat(events), _message(receive_count="3"))

    expected = retry_delay_s(3, worker.settings.sqs_retry_backoff_base_s, worker.settings.sqs_retry_backoff_max_s)
    # Stopped renewing first, never deleted, and hidden only for the backoff.
    assert events == [("heartbeat_stop",), ("visibility", expected)]


def test_retry_backoff_grows_with_the_receive_count(monkeypatch):
    monkeypatch.setattr(worker, "_process_record", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    delays = []
    for count in ("1", "2", "3"):
        events = []
        _handle(RecordingSqs(events), None, _message(receive_count=count))
        delays.append(events[-1][1])
    assert delays[0] < delays[1] < delays[2]


def test_a_failed_delete_after_success_is_not_a_processing_failure(monkeypatch):
    events = []
    monkeypatch.setattr(worker, "_process_record", lambda *a, **k: None)

    _handle(RecordingSqs(events, fail_delete=True), FakeHeartbeat(events))  # must not raise

    assert ("visibility",) not in events and not any(e[0] == "visibility" for e in events)


def test_a_lost_lease_still_acknowledges_a_finished_job(monkeypatch):
    events = []
    monkeypatch.setattr(worker, "_process_record", lambda *a, **k: None)

    _handle(RecordingSqs(events), FakeHeartbeat(events, lost=True))

    assert ("delete", "rh-1") in events


def test_unparseable_and_recordless_messages_are_deleted_without_processing(monkeypatch):
    called = []
    monkeypatch.setattr(worker, "_process_record", lambda *a, **k: called.append(1))

    for body in ("not json{", json.dumps({"Event": "s3:TestEvent"})):
        events = []
        message = _message()
        message["Body"] = body
        _handle(RecordingSqs(events), None, message)
        assert events == [("delete", "rh-1")]
    assert called == []


def test_receive_count_is_parsed_defensively():
    assert worker._receive_count({"Attributes": {"ApproximateReceiveCount": "4"}}) == 4
    assert worker._receive_count({}) == 1
    assert worker._receive_count({"Attributes": {"ApproximateReceiveCount": "garbage"}}) == 1
    assert worker._receive_count({"Attributes": {"ApproximateReceiveCount": "0"}}) == 1


def test_heartbeat_is_started_from_settings_and_can_be_disabled(monkeypatch):
    class Sqs:
        def change_message_visibility(self, **kwargs):
            pass

    started = worker._start_heartbeat(Sqs(), "queue-url", _message())
    try:
        assert started is not None and started._thread.is_alive()
        assert started._timeout_s == worker.settings.sqs_visibility_timeout_s
    finally:
        started.stop()

    monkeypatch.setattr(worker, "settings", dataclasses.replace(worker.settings, sqs_heartbeat_enabled=False))
    assert worker._start_heartbeat(Sqs(), "queue-url", _message()) is None
