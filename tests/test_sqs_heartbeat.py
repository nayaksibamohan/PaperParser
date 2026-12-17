"""app.sqs_heartbeat: the lease renewal that keeps a long-running message
hidden from other workers, and the retry backoff for failed ones."""

import threading
import time

import pytest
from botocore.exceptions import ClientError

from app.metrics import SQS_LEASES_LOST, SQS_VISIBILITY_EXTENSIONS
from app.sqs_heartbeat import VisibilityHeartbeat, retry_delay_s, set_visibility


def _client_error(code: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": "boom"}}, "ChangeMessageVisibility")


class FakeSqs:
    def __init__(self, errors=None):
        self.calls: list[dict] = []
        self._errors = list(errors or [])
        self._lock = threading.Lock()

    def change_message_visibility(self, **kwargs):
        with self._lock:
            self.calls.append(kwargs)
            error = self._errors.pop(0) if self._errors else None
        if error is not None:
            raise error


def _wait_until(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


def _heartbeat(sqs, **overrides):
    params = dict(timeout_s=120, interval_s=0.01, max_total_s=60.0, message_id="m-1")
    params.update(overrides)
    return VisibilityHeartbeat(sqs, "queue-url", "receipt-1", **params)


def _counter(counter, **labels) -> float:
    return counter.labels(**labels)._value.get() if labels else counter._value.get()


def test_renews_the_lease_repeatedly_with_the_configured_timeout():
    sqs = FakeSqs()
    heartbeat = _heartbeat(sqs).start()
    try:
        assert _wait_until(lambda: len(sqs.calls) >= 3)
    finally:
        heartbeat.stop()

    assert all(call == {"QueueUrl": "queue-url", "ReceiptHandle": "receipt-1", "VisibilityTimeout": 120} for call in sqs.calls)
    assert heartbeat.renewals >= 3
    assert not heartbeat.lost


def test_stop_halts_renewals_and_is_idempotent():
    sqs = FakeSqs()
    heartbeat = _heartbeat(sqs).start()
    assert _wait_until(lambda: len(sqs.calls) >= 1)

    heartbeat.stop()
    heartbeat.stop()
    after_stop = len(sqs.calls)
    time.sleep(0.1)

    assert len(sqs.calls) == after_stop
    assert not heartbeat._thread.is_alive()


def test_context_manager_starts_and_stops_the_thread():
    sqs = FakeSqs()
    with _heartbeat(sqs) as heartbeat:
        assert _wait_until(lambda: len(sqs.calls) >= 1)
        thread = heartbeat._thread
    assert not thread.is_alive()


def test_a_lost_lease_is_flagged_counted_and_ends_the_thread():
    sqs = FakeSqs(errors=[_client_error("InvalidParameterValue")])
    lost_before = _counter(SQS_LEASES_LOST)
    lost_extensions_before = _counter(SQS_VISIBILITY_EXTENSIONS, result="lost")

    heartbeat = _heartbeat(sqs).start()
    try:
        assert _wait_until(lambda: heartbeat.lost)
        assert _wait_until(lambda: not heartbeat._thread.is_alive())
    finally:
        heartbeat.stop()

    assert len(sqs.calls) == 1  # it did not keep hammering a message that is no longer ours
    assert _counter(SQS_LEASES_LOST) == lost_before + 1
    assert _counter(SQS_VISIBILITY_EXTENSIONS, result="lost") == lost_extensions_before + 1


@pytest.mark.parametrize("code", ["ReceiptHandleIsInvalid", "MessageNotInflight"])
def test_other_lease_lost_error_codes_are_recognised(code):
    sqs = FakeSqs(errors=[_client_error(code)])
    heartbeat = _heartbeat(sqs).start()
    try:
        assert _wait_until(lambda: heartbeat.lost)
    finally:
        heartbeat.stop()


def test_a_transient_error_does_not_stop_the_heartbeat():
    sqs = FakeSqs(errors=[ConnectionError("blip"), _client_error("ThrottlingException")])
    errors_before = _counter(SQS_VISIBILITY_EXTENSIONS, result="error")

    heartbeat = _heartbeat(sqs).start()
    try:
        assert _wait_until(lambda: heartbeat.renewals >= 2)
    finally:
        heartbeat.stop()

    assert not heartbeat.lost
    assert _counter(SQS_VISIBILITY_EXTENSIONS, result="error") >= errors_before + 2


def test_stops_after_the_maximum_total_time():
    sqs = FakeSqs()
    heartbeat = _heartbeat(sqs, interval_s=0.01, max_total_s=0.05).start()
    try:
        assert _wait_until(lambda: not heartbeat._thread.is_alive())
    finally:
        heartbeat.stop()
    calls = len(sqs.calls)
    assert 1 <= calls <= 10
    time.sleep(0.05)
    assert len(sqs.calls) == calls


def test_an_error_that_arrives_after_stop_is_not_reported_as_a_lost_lease():
    """stop() is called before the message is deleted; a renewal in flight at
    that moment legitimately fails and must not look like a lost lease."""
    release = threading.Event()
    entered = threading.Event()

    class SlowFailingSqs:
        def change_message_visibility(self, **kwargs):
            entered.set()
            release.wait(2)
            raise _client_error("InvalidParameterValue")

    heartbeat = _heartbeat(SlowFailingSqs()).start()
    assert entered.wait(2)
    heartbeat._stop.set()  # what stop() does first
    release.set()
    heartbeat.stop()

    assert not heartbeat.lost


def test_interval_must_be_positive():
    with pytest.raises(ValueError):
        _heartbeat(FakeSqs(), interval_s=0)


def test_retry_delay_doubles_per_attempt_and_is_capped():
    assert [retry_delay_s(n, 30, 600) for n in (1, 2, 3, 4, 5, 6)] == [30, 60, 120, 240, 480, 600]
    assert retry_delay_s(0, 30, 600) == 30  # a missing/zero receive count behaves like the first
    assert retry_delay_s(50, 30, 600) == 600


def test_set_visibility_reports_failure_instead_of_raising():
    assert set_visibility(FakeSqs(), "q", "r", 30) is True
    assert set_visibility(FakeSqs(errors=[_client_error("InvalidParameterValue")]), "q", "r", 30) is False
