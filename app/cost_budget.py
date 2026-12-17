"""Per-user LLM spend budgets, a fleet-wide daily ceiling, and a kill switch.

Why this exists next to the request rate limiter (app.rate_limit): that counts
REQUESTS, but one request can cost a fraction of a cent (a cached answer) or
several dollars (an agentic question, a 300-page upload). A budget caps what a
caller can actually cost, which is the abuse that matters for an LLM service.

How money is counted. Every OpenAI call already writes a call_costs row
(app.cost_tracking.record_cost); that row now carries the acting user's id, so
Postgres is the source of truth: spend for "user U today" is a SUM over an
indexed (user_id, created_at) range. Summing on every request would hammer the
database, so Redis holds a running total per (scope, period) as a cache:

  check:      GET the counter; if absent, seed it from the Postgres SUM (SET NX).
  record:     INCRBYFLOAT the counters - but only those that already exist, so a
              counter is never started from just this call (it is seeded from
              Postgres on the next check, which already includes the call).
  no Redis:   every check sums Postgres directly. Slower, always correct.

Enforcement points (the HTTP layer, before work starts): /ask, /ask/stream,
/ask/agentic (and so the session endpoints that call them), and POST /documents.
The agent loop also re-checks between steps so one runaway question cannot blow
far past the limit. A request already in flight when the limit is crossed is
allowed to finish - budgets are soft by about one request, not a hard meter.

Periods are UTC days/months. A limit of 0 turns that limit off. The kill switch
(LLM_KILL_SWITCH=true, or PUT /admin/llm-kill-switch at runtime) refuses every
LLM-backed request with 503; the runtime flag is stored in Redis so all replicas
see it, and falls back to this process alone when Redis isn't there.
"""

import threading
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException
from prometheus_client import Counter
from sqlalchemy import func

from app import redis_client
from app.config import settings
from app.db import get_session
from app.logging_config import get_logger
from app.models import CallCost
from app.trace_context import get_user_id

logger = get_logger(__name__)

BUDGET_REJECTIONS = Counter(
    "paperparser_budget_rejections_total",
    "Requests refused for budget reasons (user_daily, user_monthly, global_daily, kill_switch)",
    ["scope"],
)

SCOPE_USER_DAILY = "user_daily"
SCOPE_USER_MONTHLY = "user_monthly"
SCOPE_GLOBAL_DAILY = "global_daily"
SCOPE_KILL_SWITCH = "kill_switch"

_DAY_TTL_S = 2 * 86400
_MONTH_TTL_S = 33 * 86400
# Only INCRBYFLOAT the counters that exist; see the module docstring.
_ADD_IF_EXISTS_LUA = """
for i = 1, #KEYS do
  if redis.call('EXISTS', KEYS[i]) == 1 then redis.call('INCRBYFLOAT', KEYS[i], ARGV[1]) end
end
return 1
"""
_script = None
_script_client = None

_local_kill_switch = False
_local_lock = threading.Lock()


class BudgetExceeded(Exception):
    def __init__(self, scope: str, message: str, retry_after_s: int, status_code: int):
        super().__init__(message)
        self.scope = scope
        self.message = message
        self.retry_after_s = retry_after_s
        self.status_code = status_code


# --- periods -----------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _day_start(now: datetime) -> datetime:
    return now.replace(hour=0, minute=0, second=0, microsecond=0)


def _month_start(now: datetime) -> datetime:
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def _seconds_until_next_day(now: datetime) -> int:
    return max(1, int((_day_start(now) + timedelta(days=1) - now).total_seconds()))


def _seconds_until_next_month(now: datetime) -> int:
    first = _month_start(now)
    next_month = (first + timedelta(days=32)).replace(day=1)
    return max(1, int((next_month - now).total_seconds()))


# --- spend lookup ------------------------------------------------------------


def _db_sum(user_id: str | None, since: datetime) -> float:
    with get_session() as session:
        query = session.query(func.coalesce(func.sum(CallCost.cost_usd), 0.0)).filter(CallCost.created_at >= since)
        if user_id is not None:
            query = query.filter(CallCost.user_id == user_id)
        return float(query.scalar() or 0.0)


def _counter_key(scope_part: str, period: str) -> str:
    return redis_client.key("spend", scope_part, period)


def _spent(user_id: str | None, since: datetime, period_label: str, ttl_s: int) -> float:
    """Spend so far in the period: Redis counter if present, else seeded from Postgres."""
    scope_part = f"u:{user_id}" if user_id is not None else "global"
    key = _counter_key(scope_part, period_label)
    if redis_client.is_configured():
        cached = redis_client.redis_call("budget", lambda c: c.get(key))
        if cached is not redis_client.UNAVAILABLE:
            if cached is not None:
                return float(cached)
            total = _db_sum(user_id, since)
            redis_client.redis_call("budget", lambda c: c.set(key, total, nx=True, ex=ttl_s))
            return total
    return _db_sum(user_id, since)


def _user_spend_today(user_id: str, now: datetime) -> float:
    return _spent(user_id, _day_start(now), "d" + now.strftime("%Y%m%d"), _DAY_TTL_S)


def _user_spend_month(user_id: str, now: datetime) -> float:
    return _spent(user_id, _month_start(now), "m" + now.strftime("%Y%m"), _MONTH_TTL_S)


def _global_spend_today(now: datetime) -> float:
    return _spent(None, _day_start(now), "d" + now.strftime("%Y%m%d"), _DAY_TTL_S)


# --- recording ---------------------------------------------------------------


def add_spend(user_id: str | None, cost_usd: float) -> None:
    """Bumps the cached counters after a call has been persisted. Never raises:
    a budget-accounting hiccup must not fail a call that already succeeded and
    was already billed."""
    if cost_usd <= 0 or not redis_client.is_configured():
        return
    now = _now()
    day, month = "d" + now.strftime("%Y%m%d"), "m" + now.strftime("%Y%m")
    keys = [_counter_key("global", day)]
    if user_id is not None:
        keys += [_counter_key(f"u:{user_id}", day), _counter_key(f"u:{user_id}", month)]

    def run(client):
        global _script, _script_client
        if _script is None or _script_client is not client:
            _script = client.register_script(_ADD_IF_EXISTS_LUA)
            _script_client = client
        return _script(keys=keys, args=[cost_usd])

    try:
        redis_client.redis_call("budget", run)
    except Exception:
        logger.exception("budget_add_spend_failed")


# --- kill switch -------------------------------------------------------------


def _kill_switch_key() -> str:
    return redis_client.key("llm_kill_switch")


def kill_switch_active() -> bool:
    if settings.llm_kill_switch:
        return True
    if redis_client.is_configured():
        value = redis_client.redis_call("budget", lambda c: c.get(_kill_switch_key()))
        if value is not redis_client.UNAVAILABLE:
            return value == "1"
    with _local_lock:
        return _local_kill_switch


def set_kill_switch(enabled: bool) -> None:
    """Runtime switch (admin endpoint). In Redis it reaches every replica; the
    in-process copy covers Redis-less setups and a Redis outage."""
    global _local_kill_switch
    with _local_lock:
        _local_kill_switch = enabled
    if redis_client.is_configured():
        if enabled:
            redis_client.redis_call("budget", lambda c: c.set(_kill_switch_key(), "1"))
        else:
            redis_client.redis_call("budget", lambda c: c.delete(_kill_switch_key()))
    logger.warning("llm_kill_switch_changed", extra={"enabled": enabled})


# --- checks ------------------------------------------------------------------


def check_budget(user_id: str | None) -> None:
    """Raises BudgetExceeded if the user (or the fleet, or the kill switch)
    says no LLM work may start now."""
    now = _now()
    if kill_switch_active():
        raise BudgetExceeded(
            SCOPE_KILL_SWITCH, "AI features are temporarily disabled by an administrator.", 60, 503
        )
    if settings.global_daily_budget_usd > 0 and _global_spend_today(now) >= settings.global_daily_budget_usd:
        raise BudgetExceeded(
            SCOPE_GLOBAL_DAILY,
            "The service's daily AI budget has been used up; it resets at 00:00 UTC.",
            _seconds_until_next_day(now),
            503,
        )
    if user_id is None:
        return
    if settings.user_daily_budget_usd > 0 and _user_spend_today(user_id, now) >= settings.user_daily_budget_usd:
        raise BudgetExceeded(
            SCOPE_USER_DAILY,
            f"Daily AI budget of ${settings.user_daily_budget_usd:.2f} reached; it resets at 00:00 UTC.",
            _seconds_until_next_day(now),
            429,
        )
    if settings.user_monthly_budget_usd > 0 and _user_spend_month(user_id, now) >= settings.user_monthly_budget_usd:
        raise BudgetExceeded(
            SCOPE_USER_MONTHLY,
            f"Monthly AI budget of ${settings.user_monthly_budget_usd:.2f} reached; it resets on the 1st (UTC).",
            _seconds_until_next_month(now),
            429,
        )


def enforce_budget(principal) -> None:
    """HTTP-layer wrapper: translates BudgetExceeded into 429 (this user is over)
    or 503 (the service is), with a Retry-After header."""
    try:
        check_budget(principal.id)
    except BudgetExceeded as exceeded:
        BUDGET_REJECTIONS.labels(scope=exceeded.scope).inc()
        logger.warning("budget_exceeded", extra={"scope": exceeded.scope, "user_id": principal.id})
        raise HTTPException(
            status_code=exceeded.status_code,
            detail=exceeded.message,
            headers={"Retry-After": str(exceeded.retry_after_s)},
        ) from exceeded


def budget_exhausted_now() -> BudgetExceeded | None:
    """For code deep inside a running request (the agent loop): is the acting
    user - taken from the request context - over budget right now? Returns the
    reason, or None when fine / when no user is bound."""
    try:
        check_budget(get_user_id())
    except BudgetExceeded as exceeded:
        BUDGET_REJECTIONS.labels(scope=exceeded.scope).inc()
        return exceeded
    except Exception:
        # A broken budget lookup must not abort an answer mid-flight.
        logger.exception("budget_check_failed")
    return None


def get_usage(user_id: str) -> dict:
    now = _now()
    return {
        "spent_today_usd": round(_user_spend_today(user_id, now), 6),
        "spent_this_month_usd": round(_user_spend_month(user_id, now), 6),
        "daily_limit_usd": settings.user_daily_budget_usd,
        "monthly_limit_usd": settings.user_monthly_budget_usd,
    }


def reset_for_tests() -> None:
    global _local_kill_switch, _script, _script_client
    with _local_lock:
        _local_kill_switch = False
    _script = None
    _script_client = None
