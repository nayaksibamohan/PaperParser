"""Per-call OpenAI cost tracking:
the latency half of the SLO story already existed (app.metrics.record_goodput);
this adds the cost half, which previously didn't exist anywhere in the
codebase at all.

Cost is approximated from each call's token usage against a small, manually
maintained pricing table (OpenAI doesn't expose pricing via the API itself).
Every call is recorded into a global Prometheus counter for overall spend
monitoring; a ContextVar additionally accumulates cost per-request so a
single /search, /ask, or /ask/agentic call can be checked against a cost SLO
target the same way record_goodput checks latency.

Scope limit, by design: the per-request ContextVar accumulator only works
within a single, uninterrupted execution context, which holds for the three
synchronous endpoints above but not for /ask/stream's multi-yield generator
- the exact same constraint that required set_trace_id_for_segment instead
of bind_trace_id there (see app.trace_context's docstring). /ask/stream's
OpenAI calls still increment the global cost counter normally; they're just
not gated against a per-request cost SLO. This is a documented boundary, not
an oversight.

Phase 3 of the UI-module build adds a second, durable form of the same
data: every call also gets a CallCost row (app/models.py), attributed to
the request's trace_id (app.trace_context) and, if bound, its query
session (app.session_context) - this is what backs the per-call/per-trace/
per-session token and cost views the UI shows, as opposed to the
Prometheus counters above, which are process-wide totals with no way to
ask "how much did THIS call/question/session cost."
"""
from contextvars import ContextVar

from app import cost_budget
from app.db import get_session
from app.logging_config import get_logger
from app.metrics import OPENAI_COST_UNKNOWN_MODEL, OPENAI_COST_USD
from app.models import CallCost
from app.session_context import get_session_id
from app.trace_context import get_trace_id, get_user_id

logger = get_logger(__name__)

# (model name prefix -> (input $/1K tokens, output $/1K tokens)). Matched by
# `model.startswith(prefix)` against the *actual* response model (e.g.
# "gpt-4o-mini-2024-07-18"), since OpenAI's dated model snapshots share their
# base name's pricing. Update when app.config's openai_chat_model /
# # openai_chat_model_fallbacks / openai_embedding_model change, or pricing does.
MODEL_PRICING_PER_1K_TOKENS: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-3.5-turbo": (0.0005, 0.0015),
    "text-embedding-3-small": (0.00002, 0.0),
    "text-embedding-3-large": (0.00013, 0.0),
}

_request_cost_var: ContextVar[list | None] = ContextVar("request_cost", default=None)


def _price_model(model: str) -> tuple[float, float] | None:
    for prefix, prices in MODEL_PRICING_PER_1K_TOKENS.items():
        if model.startswith(prefix):
            return prices
    return None


def _persist_call_cost(call_type: str, model: str, prompt_tokens: int, completion_tokens: int, cost: float) -> None:
    trace_id = get_trace_id()
    if trace_id is None:
        # No request-scoped trace_id bound (e.g. a call made from a script
        # or test outside any /search, /ask, /ask/agentic, or worker.py
        # ingestion context) - nothing to attribute this call to, so skip
        # persistence rather than writing a row with no trace_id to ever
        # look it up by.
        return
    try:
        with get_session() as session:
            session.add(
                CallCost(
                    trace_id=trace_id,
                    session_id=get_session_id(),
                    user_id=get_user_id(),
                    call_type=call_type,
                    model=model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_usd=cost,
                )
            )
    except Exception:
        # This function is called from inside app.openai_client._timed_call
        # AFTER a real OpenAI call has already succeeded - a transient DB
        # error here (row lock contention from a concurrent writer,
        # connection-pool exhaustion, network blip) must never propagate and
        # discard an already-successful, already-billed response. Losing
        # one CallCost row is an acceptable observability gap; failing the
        # whole call because we couldn't log it is not - see record_cost's
        # docstring for the invariant this upholds.
        logger.exception("call_cost_persistence_failed", extra={"trace_id": trace_id, "call_type": call_type})


def record_cost(call_type: str, model: str, prompt_tokens: int, completion_tokens: int = 0) -> float:
    """Computes and records the approximate USD cost of one OpenAI call.
    Returns 0.0 (and records to OPENAI_COST_UNKNOWN_MODEL instead) for a
    model not in the pricing table, rather than raising - cost tracking must
    never be able to break a real request. Persists a CallCost row either
    way (see _persist_call_cost) - even an unknown-model call still has
    real prompt/completion token counts worth showing per-call, just priced
    at $0 until MODEL_PRICING_PER_1K_TOKENS is updated for it."""
    prices = _price_model(model)
    if prices is None:
        OPENAI_COST_UNKNOWN_MODEL.labels(model=model).inc()
        _persist_call_cost(call_type, model, prompt_tokens, completion_tokens, 0.0)
        return 0.0

    input_price, output_price = prices
    cost = (prompt_tokens / 1000.0) * input_price + (completion_tokens / 1000.0) * output_price
    OPENAI_COST_USD.labels(call_type=call_type, model=model).inc(cost)
    _persist_call_cost(call_type, model, prompt_tokens, completion_tokens, cost)
    # After the row is saved (Postgres is the source of truth for budgets); this
    # only keeps the Redis running totals in step. Never raises.
    cost_budget.add_spend(get_user_id(), cost)

    bucket = _request_cost_var.get()
    if bucket is not None:
        bucket.append(cost)
    return cost


def reset_request_cost() -> None:
    """Starts a fresh per-request cost accumulator. Call once at the top of
    a synchronous request handler (not inside a multi-yield generator - see
    module docstring)."""
    _request_cost_var.set([])


def get_request_cost() -> float:
    bucket = _request_cost_var.get()
    return sum(bucket) if bucket else 0.0
