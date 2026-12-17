"""Request-level Prometheus metrics for the API, plus saturation gauges.

app.metrics already times the RAG pipeline per endpoint (QUERY_LATENCY,
goodput), but nothing counted *HTTP outcomes*: there was no way to ask "what
fraction of requests returned 5xx" or "which route is slow" for the routes
that are not /ask or /search (uploads, login, document lists, SSE status
streams). This module adds that, so availability SLOs and burn-rate alerts
have something to read.

HttpMetricsMiddleware is a plain ASGI middleware, not Starlette's
BaseHTTPMiddleware: the latter buffers the response body and breaks the
contextvars the SSE endpoints rely on (see app.trace_context). A pure ASGI
wrapper just observes the status code and the time the response finishes.

Cardinality: the `route` label is the route *template* ("/documents/{document_id}"),
never the raw path, and requests that match no route share one "unmatched"
label, so a crawler cannot create unbounded series.

Saturation, for "what breaks first" (docs/perf-baseline.md):
- in-flight requests;
- the threadpool every blocking `def` endpoint runs in (anyio's default
  limiter, 40 tokens): when `borrowed == total`, new requests queue
  *before their handler even starts*, and latency climbs without any CPU
  being used;
- Postgres connections checked out of the SQLAlchemy pool.
CPU and memory come from prometheus_client's built-in process collector
(process_cpu_seconds_total, process_resident_memory_bytes).
"""

from __future__ import annotations

import time

from prometheus_client import Counter, Gauge, Histogram

HTTP_REQUESTS = Counter(
    "paperparser_http_requests_total",
    "HTTP requests handled by the API, by method, route template and status code",
    ["method", "route", "status"],
)
HTTP_REQUEST_DURATION = Histogram(
    "paperparser_http_request_duration_seconds",
    "Time from request start until the response has been fully sent (streams included)",
    ["method", "route"],
    # Dense around the SLO targets (3 s search, 8 s ask, 12 s agentic).
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 12, 20, 30, 60, 120),
)
HTTP_REQUESTS_IN_FLIGHT = Gauge("paperparser_http_requests_in_flight", "Requests currently being handled")
THREADPOOL_BORROWED = Gauge(
    "paperparser_threadpool_borrowed_tokens", "Threads currently running blocking endpoint code (anyio default limiter)"
)
THREADPOOL_TOTAL = Gauge("paperparser_threadpool_total_tokens", "Size of the blocking-endpoint thread pool")
DB_POOL_CHECKED_OUT = Gauge("paperparser_db_pool_checked_out", "Postgres connections currently checked out of the pool")
DB_POOL_CAPACITY = Gauge("paperparser_db_pool_capacity", "Maximum Postgres connections the pool may hand out (size + overflow)")
STUB_EXTERNALS_ENABLED = Gauge(
    "paperparser_stub_externals_enabled",
    "1 when LLM/embedding calls are simulated (STUB_EXTERNALS) - a load-test run, not production numbers",
)

UNMATCHED_ROUTE = "unmatched"
# Not measured: it is scraped every few seconds and would drown real traffic.
_UNMEASURED_PATHS = frozenset({"/metrics", "/healthz", "/readyz"})


def _db_pools():
    from app import db

    return [engine.pool for engine in list(db._engines.values())]


def _pool_checked_out() -> float:
    return float(sum(getattr(pool, "checkedout", lambda: 0)() for pool in _db_pools()))


def _pool_capacity() -> float:
    total = 0
    for pool in _db_pools():
        size = getattr(pool, "size", None)
        if size is not None:
            total += size() + getattr(pool, "_max_overflow", 0)
    return float(total)


DB_POOL_CHECKED_OUT.set_function(_pool_checked_out)
DB_POOL_CAPACITY.set_function(_pool_capacity)


def _sample_threadpool() -> None:
    """Reads anyio's limiter. It is only reachable from inside the event
    loop, which is why this is sampled by the middleware (on every request,
    including each /metrics scrape) rather than from a callback gauge."""
    try:
        import anyio.to_thread

        limiter = anyio.to_thread.current_default_thread_limiter()
        THREADPOOL_BORROWED.set(limiter.borrowed_tokens)
        THREADPOOL_TOTAL.set(limiter.total_tokens)
    except Exception:
        pass


def _route_label(scope) -> str:
    route = scope.get("route")
    path = getattr(route, "path", None)
    return path if isinstance(path, str) and path else UNMATCHED_ROUTE


class HttpMetricsMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        _sample_threadpool()
        if scope.get("path") in _UNMEASURED_PATHS:
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "GET")
        status = 500  # what a handler that raises before responding becomes
        started = time.perf_counter()

        async def send_wrapper(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        HTTP_REQUESTS_IN_FLIGHT.inc()
        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            HTTP_REQUESTS_IN_FLIGHT.dec()
            route = _route_label(scope)
            HTTP_REQUESTS.labels(method=method, route=route, status=str(status)).inc()
            HTTP_REQUEST_DURATION.labels(method=method, route=route).observe(time.perf_counter() - started)
            _sample_threadpool()
