"""OpenTelemetry tracing: one timeline per request, and one trace that follows
an uploaded paper from POST /documents, through the S3 -> SQS hop, to the
worker that indexes it.

Everything here is a no-op unless OTEL_ENABLED=true (settings.otel_enabled),
and also when the OpenTelemetry packages are not installed - so unit tests,
scripts and local runs without a collector behave exactly as before. Callers
never need to check: `span(...)`, `traced(...)`, `set_attributes(...)` are
always safe to call.

What gets traced
- Automatic: inbound HTTP (FastAPI), Postgres (SQLAlchemy), every outbound
  HTTP call made with httpx (the OpenAI SDK and the Qdrant REST client both
  use it) and AWS calls (botocore: S3 / SQS).
- Manual spans, named after what the code is doing rather than the wire call
  (`retrieval.hybrid_search`, `rerank`, `openai.generation`, `ingest.parse`
  ...), so a trace reads as the pipeline, not as a list of POSTs.

Correlation with logs: `new_trace_id()` returns the active OpenTelemetry trace
id (32 hex chars) when there is one, otherwise a uuid4 as before. The request
handlers bind that value with app.trace_context.bind_trace_id, so every log
line, the `trace_id` returned to the client and the `/feedback` reference all
equal the trace id you can paste into Grafana/Tempo.

Why the S3 hop needs help: S3 -> SQS is a service-to-service notification, so
nothing carries the W3C `traceparent` header across it. The upload handler
therefore writes it into the object's user metadata (inject_traceparent) and
the worker reads it back with a HEAD request (continue_trace). Objects that
did not come through the API (dropped straight into the bucket) simply start a
new trace.

Sampling: parent-based; a *root* span that is only a client call (a worker
polling SQS, the outbox polling Postgres, a heartbeat) is dropped. Without
that, an idle system would emit a new one-span trace every few seconds.
"""

from __future__ import annotations

import functools
import os
import socket
import time
import uuid
from contextlib import contextmanager
from typing import Any, Callable, Iterator

from app.config import settings
from app.logging_config import get_logger

logger = get_logger(__name__)

try:  # the API package alone is enough for the no-op (non-recording) behaviour
    from opentelemetry import context as otel_context
    from opentelemetry import trace
    from opentelemetry.trace import SpanKind
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    _OTEL_API = True
except ImportError:  # pragma: no cover - exercised only without the packages
    _OTEL_API = False

TRACER_NAME = "paperparser"
_propagator = TraceContextTextMapPropagator() if _OTEL_API else None
_configured = False
_enabled = False

# Never worth a trace of their own (scraped / polled constantly).
EXCLUDED_URLS = "metrics,health,readyz"


def tracing_enabled() -> bool:
    """True once configure_tracing() has installed a real provider."""
    return _enabled


def _tracer():
    return trace.get_tracer(TRACER_NAME)


def _clean(attributes: dict[str, Any] | None) -> dict[str, Any]:
    """OpenTelemetry attribute values must be str/bool/int/float (or lists of
    them); drop None and stringify anything else instead of letting the SDK
    log a warning on every call."""
    out: dict[str, Any] = {}
    for key, value in (attributes or {}).items():
        if value is None:
            continue
        out[key] = value if isinstance(value, (str, bool, int, float)) else str(value)
    return out


# --------------------------------------------------------------------------- #
# Setup
# --------------------------------------------------------------------------- #


def _build_sampler(ratio: float):
    from opentelemetry.sdk.trace.sampling import (
        Decision,
        ParentBased,
        Sampler,
        SamplingResult,
        TraceIdRatioBased,
    )

    class _RootSampler(Sampler):
        """Ratio sampling for root spans, except lone client calls (see the
        module docstring) which are always dropped."""

        _ORPHAN_KINDS = (SpanKind.CLIENT, SpanKind.PRODUCER)

        def __init__(self):
            self._ratio = TraceIdRatioBased(ratio)

        def should_sample(self, parent_context, trace_id, name, kind=None, attributes=None, links=None, trace_state=None):
            if kind in self._ORPHAN_KINDS:
                return SamplingResult(Decision.DROP)
            return self._ratio.should_sample(parent_context, trace_id, name, kind, attributes, links, trace_state)

        def get_description(self) -> str:
            return f"DropOrphanClientSpans(ratio={ratio})"

    return ParentBased(root=_RootSampler())


def configure_tracing(service_name: str | None = None) -> bool:
    """Installs the tracer provider, exporter and the automatic
    instrumentations. Idempotent. Returns whether tracing is now active."""
    global _configured, _enabled
    if _configured:
        return _enabled
    _configured = True

    if not settings.otel_enabled:
        return False
    if not _OTEL_API:
        logger.warning("otel_enabled_but_packages_missing", extra={"hint": "pip install -r requirements.txt"})
        return False

    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        logger.warning("otel_enabled_but_sdk_missing")
        return False

    # An explicit OTEL_SERVICE_NAME (set per container in docker-compose.yml)
    # wins; otherwise the caller's default ("paperparser-api"/"-worker").
    name = os.environ.get("OTEL_SERVICE_NAME") or service_name or settings.otel_service_name
    resource = Resource.create(
        {
            "service.name": name,
            "service.namespace": "paperparser",
            "service.instance.id": f"{socket.gethostname()}-{os.getpid()}",
        }
    )
    provider = TracerProvider(resource=resource, sampler=_build_sampler(settings.otel_sample_ratio))
    endpoint = settings.otel_exporter_endpoint.rstrip("/")
    provider.add_span_processor(
        BatchSpanProcessor(
            OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces", timeout=5),
            schedule_delay_millis=2000,
        )
    )
    trace.set_tracer_provider(provider)
    _enabled = True
    _instrument_libraries()
    logger.info(
        "tracing_enabled",
        extra={"service": name, "endpoint": endpoint, "sample_ratio": settings.otel_sample_ratio},
    )
    return True


def _instrument_libraries() -> None:
    """Each library is optional: one failing to load must not take the app
    down or hide the others."""
    for label, loader in (
        ("sqlalchemy", _instrument_sqlalchemy),
        ("httpx", _instrument_httpx),
        ("botocore", _instrument_botocore),
    ):
        try:
            loader()
        except Exception:
            logger.warning("otel_instrumentation_failed", extra={"library": label}, exc_info=True)


def _instrument_sqlalchemy() -> None:
    from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor

    # Global: patches create_engine, and app.db builds its engines lazily on
    # first use - after this has run.
    SQLAlchemyInstrumentor().instrument()


def _instrument_httpx() -> None:
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

    HTTPXClientInstrumentor().instrument()


def _instrument_botocore() -> None:
    from opentelemetry.instrumentation.botocore import BotocoreInstrumentor

    BotocoreInstrumentor().instrument()


def instrument_fastapi(app) -> None:
    """Adds the inbound-request span (kind SERVER) to every route except the
    scrape/health endpoints."""
    if not _enabled:
        return
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        # receive/send spans (one per ASGI message) only add noise: a streamed
        # answer would otherwise carry hundreds of them.
        FastAPIInstrumentor.instrument_app(app, excluded_urls=EXCLUDED_URLS, exclude_spans=["receive", "send"])
    except Exception:
        logger.warning("otel_instrumentation_failed", extra={"library": "fastapi"}, exc_info=True)


# --------------------------------------------------------------------------- #
# Spans
# --------------------------------------------------------------------------- #


@contextmanager
def span(name: str, *, kind: str = "internal", **attributes: Any) -> Iterator[Any]:
    """Opens a child span of whatever is current and yields it (None when
    tracing is unavailable). Exceptions are recorded on the span and
    re-raised."""
    if not _OTEL_API:
        yield None
        return
    span_kind = getattr(SpanKind, kind.upper(), SpanKind.INTERNAL)
    with _tracer().start_as_current_span(
        name, kind=span_kind, attributes=_clean(attributes), record_exception=True, set_status_on_exception=True
    ) as current:
        yield current


def traced(name: str, **static_attributes: Any) -> Callable:
    """Decorator form of `span` for plain functions."""

    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with span(name, **static_attributes):
                return fn(*args, **kwargs)

        return wrapper

    return decorator


def set_attributes(**attributes: Any) -> None:
    """Adds attributes to the current span (no-op when there is none)."""
    if not _OTEL_API:
        return
    current = trace.get_current_span()
    if current.is_recording():
        for key, value in _clean(attributes).items():
            current.set_attribute(key, value)


def start_detached_span(name: str, *, kind: str = "internal", **attributes: Any):
    """A span that is NOT made current. For code whose start and end can run
    in different contexts - chiefly generators consumed by Starlette, which
    runs each next() in a fresh copy of the context - where attaching and
    detaching a context token would fail. The parent is whatever is current
    now; end it with end_span(). Returns None when tracing is unavailable."""
    if not _OTEL_API:
        return None
    span_kind = getattr(SpanKind, kind.upper(), SpanKind.INTERNAL)
    return _tracer().start_span(name, kind=span_kind, attributes=_clean(attributes))


def end_span(detached, error: BaseException | None = None, **attributes: Any) -> None:
    if detached is None:
        return
    for key, value in _clean(attributes).items():
        detached.set_attribute(key, value)
    if error is not None:
        detached.record_exception(error)
        detached.set_status(trace.Status(trace.StatusCode.ERROR, str(error)))
    detached.end()


def annotate_llm_result(result: Any) -> None:
    """Records model + token usage from an OpenAI response on the current
    span, so a slow or expensive call can be read straight off the trace."""
    if not _OTEL_API:
        return
    usage = getattr(result, "usage", None)
    set_attributes(
        **{
            "gen_ai.response.model": getattr(result, "model", None),
            "gen_ai.usage.input_tokens": getattr(usage, "prompt_tokens", None),
            "gen_ai.usage.output_tokens": getattr(usage, "completion_tokens", None),
        }
    )


# --------------------------------------------------------------------------- #
# Trace ids (log correlation)
# --------------------------------------------------------------------------- #


def current_trace_id() -> str | None:
    """The active OpenTelemetry trace id as 32 lowercase hex chars, or None."""
    if not _OTEL_API:
        return None
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else None


def new_trace_id() -> str:
    """The id request handlers bind for logging and return to clients: the
    OpenTelemetry trace id when a trace is active, else a fresh uuid4."""
    return current_trace_id() or str(uuid.uuid4())


# --------------------------------------------------------------------------- #
# Crossing the S3 -> SQS hop
# --------------------------------------------------------------------------- #


def inject_traceparent() -> dict[str, str]:
    """{'traceparent': ...} for the current span, or {} when there is none."""
    if not _OTEL_API:
        return {}
    carrier: dict[str, str] = {}
    _propagator.inject(carrier)
    return carrier


def extract_context(carrier: dict[str, str] | None):
    """The OpenTelemetry context carried by `carrier` (keys are matched
    case-insensitively, as S3 returns user metadata in lower case), or None."""
    if not _OTEL_API or not carrier:
        return None
    lowered = {str(k).lower(): v for k, v in carrier.items()}
    if "traceparent" not in lowered:
        return None
    ctx = _propagator.extract(lowered)
    return ctx if trace.get_current_span(ctx).get_span_context().is_valid else None


@contextmanager
def continue_trace(carrier: dict[str, str] | None, name: str, *, kind: str = "consumer", **attributes: Any) -> Iterator[Any]:
    """Opens `name` as a child of the trace carried in `carrier` (or as a new
    root when there is none) and makes it current for the block."""
    if not _OTEL_API:
        yield None
        return
    parent = extract_context(carrier)
    span_kind = getattr(SpanKind, kind.upper(), SpanKind.INTERNAL)
    with _tracer().start_as_current_span(
        name,
        context=parent,
        kind=span_kind,
        attributes=_clean(attributes),
        record_exception=True,
        set_status_on_exception=True,
    ) as current:
        yield current


# --------------------------------------------------------------------------- #
# A span plus a latency histogram, for pipeline stages
# --------------------------------------------------------------------------- #


@contextmanager
def stage(span_name: str, histogram=None, label: str | None = None, **attributes: Any) -> Iterator[Any]:
    """A span that also observes its duration in `histogram.labels(label)`.
    The histogram is observed even when the block raises (a failed parse is
    still time spent)."""
    start = time.monotonic()
    try:
        with span(span_name, **attributes) as current:
            yield current
    finally:
        if histogram is not None and label is not None:
            histogram.labels(label).observe(time.monotonic() - start)


def reset_for_tests() -> None:  # pragma: no cover - test helper
    global _configured, _enabled
    _configured = False
    _enabled = False
