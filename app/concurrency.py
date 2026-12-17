"""Concurrency limits for the API process: a bulkhead around CPU-bound model
inference, and the sizing of the thread pool the blocking endpoints run in.

The problem these solve together. Every /ask, /search and /ask/stream is a
blocking `def` endpoint, so each in-flight request occupies one thread of
Starlette's pool (40 by default) for its whole life - and most of that life is
waiting on the LLM, not computing. Two opposite failures follow:

- too FEW threads: requests queue before their handler even starts while the
  CPU idles (the saturation signal is paperparser_threadpool_borrowed_tokens ==
  paperparser_threadpool_total_tokens with low CPU);
- too MANY threads running the model: N threads inside the cross-encoder or the
  SPLADE encoder on C cores is not N x the throughput, it is C x the throughput
  plus context-switch and cache thrash, so every request gets slower.

So the pool is made large (cheap: a thread parked on a socket costs almost
nothing) and the part that really burns CPU is limited separately with a
semaphore sized to the core count. Waiting for a slot is measured, and a request
that waits longer than settings.cpu_bulkhead_timeout_s is shed with a 503
instead of joining an ever-longer queue (a request that will answer after the
client gave up is pure waste).

This is a bulkhead, not async I/O: threads are still held during LLM calls. It
raises the ceiling and protects the CPU; getting a thread back during the wait
needs the LLM/Qdrant/Postgres clients to be async (see docs for the trade-off).
"""
import os
import threading
import time
from contextlib import contextmanager

from fastapi import HTTPException
from prometheus_client import Counter, Gauge, Histogram

from app.config import settings
from app.logging_config import get_logger

logger = get_logger(__name__)

CPU_BULKHEAD_WAIT = Histogram(
    "paperparser_cpu_bulkhead_wait_seconds",
    "Time spent waiting for a CPU-inference slot, by stage",
    ["stage"],
    buckets=(0.001, 0.005, 0.025, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30),
)
CPU_BULKHEAD_WAITING = Gauge("paperparser_cpu_bulkhead_waiting", "Requests currently waiting for a CPU-inference slot")
CPU_BULKHEAD_ACTIVE = Gauge("paperparser_cpu_bulkhead_active", "Requests currently running CPU inference")
CPU_BULKHEAD_SHED = Counter(
    "paperparser_cpu_bulkhead_shed_total", "Requests rejected (503) because no CPU slot freed up in time", ["stage"]
)

_lock = threading.Lock()
_semaphore: threading.BoundedSemaphore | None = None
_semaphore_size = 0


def cpu_slots() -> int:
    configured = settings.cpu_concurrency
    return configured if configured > 0 else max(1, os.cpu_count() or 1)


def _get_semaphore() -> threading.BoundedSemaphore:
    """Built lazily and rebuilt if the configured size changes (tests)."""
    global _semaphore, _semaphore_size
    size = cpu_slots()
    if _semaphore is None or _semaphore_size != size:
        with _lock:
            if _semaphore is None or _semaphore_size != size:
                _semaphore = threading.BoundedSemaphore(size)
                _semaphore_size = size
    return _semaphore


@contextmanager
def cpu_bulkhead(stage: str):
    """Hold one CPU-inference slot for the duration of the block.

    Raises HTTPException(503) if no slot frees up within
    settings.cpu_bulkhead_timeout_s. Used inside request handlers' call graph
    (rerank, sparse embedding), where an HTTPException propagates to FastAPI
    as a normal 503; outside a request (worker, eval scripts) a timeout just
    surfaces as that exception.
    """
    semaphore = _get_semaphore()
    timeout = settings.cpu_bulkhead_timeout_s or None
    started = time.monotonic()
    CPU_BULKHEAD_WAITING.inc()
    try:
        acquired = semaphore.acquire(timeout=timeout)
    finally:
        CPU_BULKHEAD_WAITING.dec()
    CPU_BULKHEAD_WAIT.labels(stage=stage).observe(time.monotonic() - started)
    if not acquired:
        CPU_BULKHEAD_SHED.labels(stage=stage).inc()
        logger.warning("cpu_bulkhead_shed", extra={"stage": stage, "slots": cpu_slots()})
        raise HTTPException(status_code=503, detail="Server is busy, try again shortly", headers={"Retry-After": "2"})
    CPU_BULKHEAD_ACTIVE.inc()
    try:
        yield
    finally:
        CPU_BULKHEAD_ACTIVE.dec()
        semaphore.release()


def configure_threadpool() -> int | None:
    """Sizes anyio's default thread limiter - the pool every blocking `def`
    endpoint and dependency runs in - to settings.api_threadpool_size. Must run
    inside the event loop (a startup hook is). Returns the new size, or None if
    left at the library default (setting <= 0)."""
    size = settings.api_threadpool_size
    if size <= 0:
        return None
    import anyio.to_thread

    anyio.to_thread.current_default_thread_limiter().total_tokens = size
    return size
