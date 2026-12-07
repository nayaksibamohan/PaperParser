"""structured (JSON) logging so ingestion/query events can be shipped to a
log aggregator and filtered/alerted on in production, instead of relying on
unparseable print() statements.

TraceIdFilter stamps the current request's trace_id (app.trace_context) onto
every LogRecord, app-wide, before it's formatted - this is what lets a
trace_id set once in api.py automatically show up in log lines emitted from
deep inside app/retrieval.py, app/generation.py, or app/openai_client.py
without those modules needing to accept or forward a trace_id parameter.
Log lines emitted outside any request context (e.g. worker.py's ingestion
loop) simply get no trace_id field, since none is bound there.
"""
import json
import logging
import sys
import time

from app.config import settings

_RESERVED = set(logging.LogRecord(None, None, "", 0, "", None, None).__dict__.keys())


class TraceIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "trace_id"):
            from app.trace_context import get_trace_id

            trace_id = get_trace_id()
            if trace_id is not None:
                record.trace_id = trace_id
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        extras = {k: v for k, v in record.__dict__.items() if k not in _RESERVED}
        if extras:
            payload.update(extras)
        return json.dumps(payload, default=str)


_configured = False


def configure_logging() -> None:
    global _configured
    if _configured:
        return
    root = logging.getLogger()
    root.setLevel(settings.log_level.upper())
    handler = logging.StreamHandler(sys.stdout)
    if settings.log_json:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    # A handler-level filter (rather than a logger-level one): Logger.filter()
    # only runs for records logged directly on that logger, not for records
    # propagating up from a child logger (e.g. app.retrieval's own logger) -
    # but Handler.filter() runs for every record that reaches the handler
    # regardless of which logger originated it, which is what's needed here
    # since nearly every log call in this codebase is on a per-module child
    # logger, not the root logger itself.
    handler.addFilter(TraceIdFilter())
    root.handlers = [handler]
    _configured = True


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(name)
