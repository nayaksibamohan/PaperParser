"""Keeps an SQS message hidden for as long as a worker is still working on it.

Why this exists
---------------
When a worker receives a message, SQS hides it from every other consumer for
the *visibility timeout*. It is a lease: if the worker has not deleted the
message by then, SQS assumes the worker died and hands the message to someone
else. A fixed timeout is wrong either way:

* too short and a slow paper (a big PDF through marker, vision calls,
  embeddings) is picked up by a second worker while the first is still on it -
  duplicate OpenAI spend, flapping status, and every redelivery counts towards
  the dead-letter threshold, so a healthy-but-slow paper can end up in the DLQ;
* too long and a crashed worker's paper sits invisible for the whole timeout.

The fix is a short lease that the worker keeps renewing: a background thread
calls ChangeMessageVisibility every few seconds while the job runs, each time
setting the timeout to `timeout_s` from now. A crashed worker stops renewing,
so its message reappears within `timeout_s`, however long jobs normally take.

Failure behaviour
-----------------
* A renewal that fails for a transient reason (network blip, throttling) is
  retried at the next tick; with interval <= timeout / 3 two renewals can fail
  before the lease actually lapses.
* If SQS says the receipt handle is no longer valid, the lease is *lost*:
  another worker may now have the message. The job cannot be safely aborted
  mid-flight, so it carries on (the pipeline is idempotent: points are
  replaced by filename, signatures and tables are rewritten) but the loss is
  flagged (`.lost`), logged and counted, and the thread stops renewing.
* SQS refuses to keep a message hidden for more than 12 hours in total, so the
  thread stops after `max_total_s` and lets the message reappear.
"""

import threading
import time

from botocore.exceptions import ClientError

from app.logging_config import get_logger
from app.metrics import SQS_LEASES_LOST, SQS_VISIBILITY_EXTENSIONS

logger = get_logger(__name__)

# What SQS answers when the receipt handle no longer identifies an in-flight
# message (the lease lapsed, the message was redelivered or already deleted).
# Real SQS reports it as InvalidParameterValue; the others cover older/
# alternative emulations.
_LEASE_LOST_CODES = frozenset({"ReceiptHandleIsInvalid", "MessageNotInflight", "InvalidParameterValue"})


def _error_code(exc: Exception) -> str | None:
    if isinstance(exc, ClientError):
        return exc.response.get("Error", {}).get("Code")
    return None


def retry_delay_s(receive_count: int, base_s: int, max_s: int) -> int:
    """Seconds to keep a failed message hidden before its next attempt:
    base * 2**(attempt - 1), capped. receive_count is SQS's
    ApproximateReceiveCount (1 on the first delivery)."""
    attempt = max(1, int(receive_count))
    return int(min(base_s * (2 ** (attempt - 1)), max_s))


def set_visibility(sqs_client, queue_url: str, receipt_handle: str, seconds: int) -> bool:
    """One ChangeMessageVisibility call. Returns False (and logs) instead of
    raising - callers use it for best-effort adjustments."""
    try:
        sqs_client.change_message_visibility(
            QueueUrl=queue_url, ReceiptHandle=receipt_handle, VisibilityTimeout=int(seconds)
        )
        return True
    except Exception as exc:
        logger.warning("sqs_change_visibility_failed", extra={"error": repr(exc), "seconds": seconds})
        return False


class VisibilityHeartbeat:
    """Background lease renewal for ONE received message.

    Use as a context manager, or call start()/stop(). stop() is idempotent and
    must be called before the message is deleted (so a renewal can't race the
    delete and be miscounted as a lost lease)."""

    def __init__(
        self,
        sqs_client,
        queue_url: str,
        receipt_handle: str,
        *,
        timeout_s: int,
        interval_s: float,
        max_total_s: float,
        message_id: str | None = None,
        clock=time.monotonic,
    ):
        if interval_s <= 0:
            raise ValueError("interval_s must be positive")
        self._sqs = sqs_client
        self._queue_url = queue_url
        self._receipt_handle = receipt_handle
        self._timeout_s = int(timeout_s)
        self._interval_s = float(interval_s)
        self._max_total_s = float(max_total_s)
        self._message_id = message_id
        self._clock = clock
        self._started_at: float | None = None
        self._stop = threading.Event()
        self._lost = threading.Event()
        self._thread: threading.Thread | None = None
        self.renewals = 0

    # -- public ----------------------------------------------------------
    @property
    def lost(self) -> bool:
        """True once SQS reported that this message is no longer ours."""
        return self._lost.is_set()

    def start(self) -> "VisibilityHeartbeat":
        if self._thread is not None:
            return self
        self._started_at = self._clock()
        self._thread = threading.Thread(
            target=self._run, name=f"sqs-heartbeat-{(self._message_id or '')[:8]}", daemon=True
        )
        self._thread.start()
        return self

    def stop(self, join_timeout_s: float = 5.0) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=join_timeout_s)

    def __enter__(self) -> "VisibilityHeartbeat":
        return self.start()

    def __exit__(self, *exc_info) -> None:
        self.stop()

    # -- internals -------------------------------------------------------
    def _run(self) -> None:
        # Event.wait returns True as soon as stop() is called, so the thread
        # exits immediately instead of sleeping out its interval.
        while not self._stop.wait(self._interval_s):
            if self._clock() - (self._started_at or 0.0) >= self._max_total_s:
                logger.warning(
                    "sqs_heartbeat_max_total_reached",
                    extra={"message_id": self._message_id, "max_total_s": self._max_total_s},
                )
                return
            if not self._renew():
                return

    def _renew(self) -> bool:
        """One renewal. Returns False when the thread should stop."""
        try:
            self._sqs.change_message_visibility(
                QueueUrl=self._queue_url,
                ReceiptHandle=self._receipt_handle,
                VisibilityTimeout=self._timeout_s,
            )
        except Exception as exc:
            if self._stop.is_set():
                # The job finished (and the message may already be deleted)
                # while this call was in flight - not a real failure.
                return False
            if _error_code(exc) in _LEASE_LOST_CODES:
                self._lost.set()
                SQS_VISIBILITY_EXTENSIONS.labels(result="lost").inc()
                SQS_LEASES_LOST.inc()
                logger.error(
                    "sqs_lease_lost",
                    extra={"message_id": self._message_id, "error": repr(exc)},
                )
                return False
            SQS_VISIBILITY_EXTENSIONS.labels(result="error").inc()
            logger.warning(
                "sqs_heartbeat_renewal_failed",
                extra={"message_id": self._message_id, "error": repr(exc)},
            )
            return True  # transient: try again at the next tick
        self.renewals += 1
        SQS_VISIBILITY_EXTENSIONS.labels(result="ok").inc()
        return True
