"""A tiny periodic background task, shared by the worker's housekeeping loops
(queue-depth gauges, the cleanup outbox runner, the reconciler).

These run in their own daemon threads - not in the worker's SQS loop - because
that loop can be busy inside one multi-minute paper for as long as it likes,
and housekeeping (a stuck cleanup, a growing dead-letter queue) matters
*most* exactly when the main loop is wedged.

The function runs once every `interval_s`, after the first interval (or at
once with run_immediately=True). An exception is logged and the schedule
carries on: housekeeping must never take the process down.
"""

import threading

from app.logging_config import get_logger

logger = get_logger(__name__)


class PeriodicTask:
    def __init__(self, name: str, interval_s: float, fn, *, run_immediately: bool = False):
        if interval_s <= 0:
            raise ValueError("interval_s must be positive")
        self.name = name
        self.interval_s = float(interval_s)
        self._fn = fn
        self._run_immediately = run_immediately
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> "PeriodicTask":
        if self._thread is not None:
            return self
        self._thread = threading.Thread(target=self._loop, name=f"periodic-{self.name}", daemon=True)
        self._thread.start()
        return self

    def stop(self, join_timeout_s: float = 5.0) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=join_timeout_s)

    def run_once(self) -> bool:
        """Runs the function now, swallowing (and logging) any exception.
        Returns True if it completed."""
        try:
            self._fn()
            return True
        except Exception:
            logger.exception("periodic_task_failed", extra={"task": self.name})
            return False

    def _loop(self) -> None:
        if self._run_immediately and not self._stop.is_set():
            self.run_once()
        while not self._stop.wait(self.interval_s):
            self.run_once()
