"""Query session + message persistence (app/models.py's QuerySession/
QueryMessage), plus cost rollups over app/models.py's CallCost - the
per-call token/cost ledger app.cost_tracking.record_cost writes to.
"""

from datetime import datetime, timezone

from sqlalchemy import func

from app.db import get_session
from app.models import CallCost, QueryMessage, QuerySession


def create_session(owner_user_id: str, title: str | None = None) -> QuerySession:
    with get_session() as session:
        query_session = QuerySession(owner_user_id=owner_user_id, title=title)
        session.add(query_session)
        session.flush()
        session.expunge(query_session)
        return query_session


def list_sessions(owner_user_id: str) -> list[QuerySession]:
    with get_session() as session:
        sessions = (
            session.query(QuerySession)
            .filter(QuerySession.owner_user_id == owner_user_id)
            .order_by(QuerySession.updated_at.desc())
            .all()
        )
        for query_session in sessions:
            session.expunge(query_session)
        return sessions


def get_session_by_id(session_id: str) -> QuerySession | None:
    with get_session() as session:
        query_session = session.query(QuerySession).filter(QuerySession.id == session_id).one_or_none()
        if query_session is not None:
            session.expunge(query_session)
        return query_session


def list_all_sessions() -> list[QuerySession]:
    """Unfiltered, for the admin view - list_sessions always scopes to one
    owner, which is what every non-admin caller needs."""
    with get_session() as session:
        sessions = session.query(QuerySession).order_by(QuerySession.updated_at.desc()).all()
        for query_session in sessions:
            session.expunge(query_session)
        return sessions


def set_title_if_unset(session_id: str, title: str) -> None:
    """Auto-titles a session from its first question (truncated), so a
    session list has something more useful to show than every row reading
    the same placeholder - called once a first exchange actually happens,
    not at creation time, since the caller may not have a title yet.

    A single UPDATE...WHERE title IS NULL, not a SELECT-then-assign: two
    concurrent first messages in the same brand-new session (two tabs, a
    client retry) would otherwise both read title=None before either
    commits, and whichever finishes last would silently overwrite the
    other's title. The WHERE clause makes "only set if still unset" an
    atomic, database-enforced condition instead of a racy check-then-act.
    """
    with get_session() as session:
        session.query(QuerySession).filter(QuerySession.id == session_id, QuerySession.title.is_(None)).update(
            {"title": title[:200]}
        )


def add_message(
    session_id: str,
    role: str,
    content: str,
    trace_id: str | None = None,
    user_group_id: str | None = None,
    document_group_id: str | None = None,
    citations: list[dict] | None = None,
    faithfulness: str | None = None,
    reasoning: str | None = None,
) -> QueryMessage:
    with get_session() as session:
        message = QueryMessage(
            session_id=session_id,
            role=role,
            content=content,
            trace_id=trace_id,
            user_group_id=user_group_id,
            document_group_id=document_group_id,
            citations=citations,
            faithfulness=faithfulness,
            reasoning=reasoning,
        )
        session.add(message)
        query_session = session.query(QuerySession).filter(QuerySession.id == session_id).one_or_none()
        if query_session is not None:
            # Bumps updated_at so list_sessions's recency ordering reflects
            # actual conversation activity, not just session creation time.
            # onupdate=_utcnow (see app.models) only fires when a column is
            # actually reassigned, so this can't just rely on "touching" a
            # row with no real column change.
            query_session.updated_at = datetime.now(timezone.utc)
        session.flush()
        session.expunge(message)
        return message


def list_messages(session_id: str) -> list[QueryMessage]:
    with get_session() as session:
        messages = (
            session.query(QueryMessage)
            .filter(QueryMessage.session_id == session_id)
            .order_by(QueryMessage.created_at.asc())
            .all()
        )
        for message in messages:
            session.expunge(message)
        return messages


def _aggregate_cost(rows: list[CallCost]) -> dict:
    return {
        "prompt_tokens": sum(r.prompt_tokens for r in rows),
        "completion_tokens": sum(r.completion_tokens for r in rows),
        "cost_usd": sum(r.cost_usd for r in rows),
        "calls": [
            {
                "call_type": r.call_type,
                "model": r.model,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "cost_usd": r.cost_usd,
            }
            for r in rows
        ],
    }


def get_session_cost(session_id: str) -> dict:
    with get_session() as session:
        rows = session.query(CallCost).filter(CallCost.session_id == session_id).order_by(CallCost.id.asc()).all()
        return _aggregate_cost(rows)


def get_trace_cost(trace_id: str) -> dict:
    with get_session() as session:
        rows = session.query(CallCost).filter(CallCost.trace_id == trace_id).order_by(CallCost.id.asc()).all()
        return _aggregate_cost(rows)


def get_trace_owner(trace_id: str) -> str | None:
    """Returns the owning principal.id for a trace_id, used to authorize
    GET /trace/{trace_id}/cost. Returns None if the trace has no session
    association at all (e.g. a plain /search, /ask, or /ask/agentic call
    made outside any session, or ingestion), in which case there is no
    ownership to check and that endpoint correctly refuses the request
    rather than risk serving another user's cost data.

    Checked two ways, since a trace can legitimately have zero CallCost
    rows: a turn answered from ask()'s exact-match cache makes no OpenAI
    calls at all (so record_cost/_persist_call_cost never runs for it), but
    still gets a real QueryMessage row - post_session_message persists both
    turns unconditionally regardless of whether the answer was cached. A
    CallCost-only check would treat that cache-hit trace identically to one
    with no session at all and incorrectly deny its own owner.
    """
    with get_session() as session:
        result = (
            session.query(QuerySession.owner_user_id)
            .join(CallCost, CallCost.session_id == QuerySession.id)
            .filter(CallCost.trace_id == trace_id)
            .first()
        )
        if result:
            return result[0]
        result = (
            session.query(QuerySession.owner_user_id)
            .join(QueryMessage, QueryMessage.session_id == QuerySession.id)
            .filter(QueryMessage.trace_id == trace_id)
            .first()
        )
        return result[0] if result else None


def get_admin_cost_summary(top_n: int = 10) -> dict:
    """Global cost rollup for the admin dashboard: overall totals, broken
    down by owning user and by day, plus the top N sessions/traces by
    cost. Calls with no session (session_id is NULL - a plain /search,
    /ask, /ask/agentic call made outside any session, or worker.py
    ingestion) have no user to attribute to in the current schema, so
    they're grouped under owner_user_id=None ("unattributed") rather than
    silently dropped from the by_user breakdown.
    """
    with get_session() as session:
        total_prompt_tokens, total_completion_tokens, total_cost_usd = session.query(
            func.coalesce(func.sum(CallCost.prompt_tokens), 0),
            func.coalesce(func.sum(CallCost.completion_tokens), 0),
            func.coalesce(func.sum(CallCost.cost_usd), 0.0),
        ).one()

        by_user = [
            {
                "owner_user_id": owner_user_id,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cost_usd": cost_usd,
            }
            for owner_user_id, prompt_tokens, completion_tokens, cost_usd in (
                session.query(
                    QuerySession.owner_user_id,
                    func.sum(CallCost.prompt_tokens),
                    func.sum(CallCost.completion_tokens),
                    func.sum(CallCost.cost_usd),
                )
                .select_from(CallCost)
                .outerjoin(QuerySession, CallCost.session_id == QuerySession.id)
                .group_by(QuerySession.owner_user_id)
                .order_by(func.sum(CallCost.cost_usd).desc())
                .all()
            )
        ]

        by_day = [
            # Postgres's date() returns a datetime.date (SQLite returned a
            # string); the API contract (AdminCostSummaryResponse) is a string.
            {"day": day.isoformat() if hasattr(day, "isoformat") else day, "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "cost_usd": cost_usd}
            for day, prompt_tokens, completion_tokens, cost_usd in (
                session.query(
                    func.date(CallCost.created_at),
                    func.sum(CallCost.prompt_tokens),
                    func.sum(CallCost.completion_tokens),
                    func.sum(CallCost.cost_usd),
                )
                .group_by(func.date(CallCost.created_at))
                .order_by(func.date(CallCost.created_at).desc())
                .all()
            )
        ]

        top_sessions = [
            {"session_id": session_id, "owner_user_id": owner_user_id, "title": title, "cost_usd": cost_usd}
            for session_id, owner_user_id, title, cost_usd in (
                session.query(
                    QuerySession.id, QuerySession.owner_user_id, QuerySession.title, func.sum(CallCost.cost_usd)
                )
                .join(CallCost, CallCost.session_id == QuerySession.id)
                .group_by(QuerySession.id)
                .order_by(func.sum(CallCost.cost_usd).desc())
                .limit(top_n)
                .all()
            )
        ]

        top_traces = [
            {"trace_id": trace_id, "session_id": session_id, "cost_usd": cost_usd}
            for trace_id, session_id, cost_usd in (
                # Every call in a trace shares one session_id (or none), so
                # max() just picks it - Postgres rejects a bare non-grouped
                # column here, unlike SQLite.
                session.query(CallCost.trace_id, func.max(CallCost.session_id), func.sum(CallCost.cost_usd))
                .group_by(CallCost.trace_id)
                .order_by(func.sum(CallCost.cost_usd).desc())
                .limit(top_n)
                .all()
            )
        ]

        # top_sessions/top_traces are capped at top_n - these counts are
        # what let a caller tell "there are only top_n" from "these are
        # just the top_n of many more" (see AdminCostSummaryResponse).
        total_sessions_with_cost = (
            session.query(func.count(func.distinct(QuerySession.id)))
            .select_from(CallCost)
            .join(QuerySession, CallCost.session_id == QuerySession.id)
            .scalar()
        )

        total_traces_with_cost = session.query(func.count(func.distinct(CallCost.trace_id))).scalar()

        return {
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_cost_usd": total_cost_usd,
            "total_sessions_with_cost": total_sessions_with_cost,
            "total_traces_with_cost": total_traces_with_cost,
            "by_user": by_user,
            "by_day": by_day,
            "top_sessions": top_sessions,
            "top_traces": top_traces,
        }
