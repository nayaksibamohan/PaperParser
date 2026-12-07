"""Query sessions ("multiple query session options") + per-call/per-trace/
per-session token and cost views. A session is a persistence wrapper around
/ask, not a fork of it: POST /sessions/{id}/messages calls
app.routers.query.ask directly (the same function every /ask HTTP request
uses) rather than reimplementing retrieval/generation, and derives `history`
from this session's own persisted messages instead of asking the client to
resend it on every turn - the whole point of a server-side session.
"""

import json

from fastapi import APIRouter, Depends, HTTPException
from starlette.concurrency import run_in_threadpool
from starlette.responses import StreamingResponse

from app.auth import Principal, get_current_principal
from app.query_sessions import (
    add_message,
    create_session,
    get_session_by_id,
    get_session_cost,
    get_trace_cost,
    get_trace_owner,
    list_messages,
    list_sessions,
    set_title_if_unset,
)
from app.routers.query import ask, ask_agentic, ask_stream
from app.routers.query import search as search_endpoint
from app.schemas import (
    AgenticAskRequest,
    AskRequest,
    ChatTurn,
    CostBreakdownResponse,
    CreateSessionRequest,
    SearchRequest,
    SearchResult,
    SessionDetailResponse,
    SessionMessageHistoryItem,
    SessionMessageRequest,
    SessionMessageResponse,
    SessionResponse,
)
from app.session_context import bind_session_id, set_session_id_for_segment

router = APIRouter()


# How many of a session's most recent turns get resent as `history` on
# every subsequent message. Without a cap, POST /sessions/{id}/messages
# would re-send the ENTIRE, ever-growing conversation to rewrite_query on
# every single turn - cost/latency for a long-running session would grow
# without bound, and it could eventually exceed the model's context
# window. A fixed window keeps per-turn rewrite cost roughly constant
# regardless of how long the session has been going.
SESSION_HISTORY_WINDOW_TURNS = 10


@router.post("/sessions", response_model=SessionResponse, status_code=201)
def create_session_endpoint(
    request: CreateSessionRequest,
    principal: Principal = Depends(get_current_principal),
):
    query_session = create_session(principal.id, request.title)
    return SessionResponse.model_validate(query_session, from_attributes=True)


@router.get("/sessions", response_model=list[SessionResponse])
def list_sessions_endpoint(
    principal: Principal = Depends(get_current_principal),
):
    sessions = list_sessions(principal.id)
    return [
        SessionResponse.model_validate(s, from_attributes=True)
        for s in sessions
    ]


@router.get("/sessions/{session_id}", response_model=SessionDetailResponse)
def get_session_endpoint(
    session_id: str, principal: Principal = Depends(get_current_principal)
):
    query_session = get_session_by_id(session_id)
    # Not found and not-yours are deliberately indistinguishable (404, not
    # 403) - same reasoning as GET /documents/{id}.
    if query_session is None or query_session.owner_user_id != principal.id:
        raise HTTPException(status_code=404, detail="Session not found")
    messages = list_messages(session_id)
    return SessionDetailResponse(
        id=query_session.id,
        owner_user_id=query_session.owner_user_id,
        title=query_session.title,
        created_at=query_session.created_at,
        updated_at=query_session.updated_at,
        messages=[
            SessionMessageHistoryItem.model_validate(
                m, from_attributes=True
            )
            for m in messages
        ],
    )


def _owned_session_or_404(session_id: str, principal: Principal):
    query_session = get_session_by_id(session_id)
    if query_session is None or query_session.owner_user_id != principal.id:
        raise HTTPException(status_code=404, detail="Session not found")
    return query_session


def _session_history(session_id: str) -> list[ChatTurn]:
    # Known, accepted limitation: this read, the pipeline call that follows
    # it, and the persistence after that are not serialized per session_id.
    # Two genuinely concurrent posts to the same session (two tabs, a client
    # retry) can each build `history` from a stale snapshot that omits the
    # other's in-flight turn. This is a low-stakes, self-correcting ordering
    # quirk (the next message in the session sees the full, correct history)
    # for a rare double-submission case, not a security or data-loss issue -
    # see set_title_if_unset for the one piece of this that WAS worth
    # making atomic (which title wins is user-visible and easy to fix).
    return [
        ChatTurn(role=m.role, content=m.content)
        for m in list_messages(session_id)
        if m.role in ("user", "assistant")
    ][-SESSION_HISTORY_WINDOW_TURNS:]


def _persist_turn(
    session_id: str,
    request: SessionMessageRequest,
    *,
    trace_id: str,
    answer: str,
    citations: list[dict],
    faithfulness: str | None,
    reasoning: str | None,
) -> None:
    # The User Group / Document Group pair is recorded per turn, not fixed
    # for the whole session - a session can move between groups turn to
    # turn (ACCESS_CONTROL_DESIGN.md sec.5).
    add_message(
        session_id,
        "user",
        request.question,
        trace_id=trace_id,
        user_group_id=request.user_group_id,
        document_group_id=request.document_group_id,
    )
    add_message(
        session_id,
        "assistant",
        answer,
        trace_id=trace_id,
        user_group_id=request.user_group_id,
        document_group_id=request.document_group_id,
        citations=citations,
        faithfulness=faithfulness,
        reasoning=reasoning,
    )
    set_title_if_unset(session_id, request.question)


def _format_search_results(results: list[SearchResult]) -> str:
    """/search returns raw passages, not an answer - rendered as plain text
    so a retrieval-only turn can live in the same persisted chat history as
    generated answers."""
    if not results:
        return "No matching passages were found in the selected documents."
    lines = [f"Top {len(results)} passages (retrieval only, no generated answer):"]
    for index, result in enumerate(results, start=1):
        citation = result.citation
        page = f", p. {citation.page_number}" if citation.page_number else ""
        snippet = " ".join(result.text.split())
        if len(snippet) > 500:
            snippet = snippet[:500].rstrip() + "..."
        lines.append(f"\n[{index}] {citation.paper_title} ({citation.filename}{page})\n{snippet}")
    return "\n".join(lines)


@router.post(
    "/sessions/{session_id}/messages", response_model=SessionMessageResponse
)
def post_session_message(
    session_id: str,
    request: SessionMessageRequest,
    principal: Principal = Depends(get_current_principal),
):
    _owned_session_or_404(session_id, principal)
    history = _session_history(session_id)

    iterations: int | None = None
    tool_calls_made: list[str] = []
    tool_errors: list[str] = []
    reasoning: str | None = None

    # bind_session_id is safe here (not set_session_id_for_segment) because
    # this whole call, including the nested pipeline call, is a single,
    # uninterrupted synchronous call - the same reasoning as ask() binding
    # its own trace_id via bind_trace_id rather than the /ask/stream
    # generator's segment-based variant. Both context vars are bound
    # simultaneously during the nested call, which is exactly what
    # app.cost_tracking.record_cost needs to attribute each OpenAI call
    # triggered inside to both this trace_id and this session_id.
    with bind_session_id(session_id):
        if request.mode == "agentic":
            agentic = ask_agentic(
                AgenticAskRequest(
                    question=request.question,
                    history=history,
                    user_group_id=request.user_group_id,
                    document_group_id=request.document_group_id,
                    filenames=request.filenames,
                    max_iterations=request.max_iterations,
                ),
                principal=principal,
            )
            answer, citations = agentic.answer, agentic.citations
            faithfulness, trace_id = agentic.faithfulness, agentic.trace_id
            iterations = agentic.iterations
            tool_calls_made = agentic.tool_calls_made
            tool_errors = agentic.tool_errors
        elif request.mode == "search":
            found = search_endpoint(
                SearchRequest(
                    query=request.question,
                    user_group_id=request.user_group_id,
                    document_group_id=request.document_group_id,
                    filenames=request.filenames,
                    top_k=request.top_k,
                ),
                principal=principal,
            )
            answer = _format_search_results(found.results)
            citations = [r.citation for r in found.results]
            faithfulness, trace_id = None, found.trace_id
        else:
            ask_response = ask(
                AskRequest(
                    question=request.question,
                    history=history,
                    user_group_id=request.user_group_id,
                    document_group_id=request.document_group_id,
                    filenames=request.filenames,
                    top_k=request.top_k,
                ),
                principal=principal,
            )
            answer, citations = ask_response.answer, ask_response.citations
            faithfulness, trace_id = ask_response.faithfulness, ask_response.trace_id
            reasoning = ask_response.reasoning

    _persist_turn(
        session_id,
        request,
        trace_id=trace_id,
        answer=answer,
        citations=[c.model_dump(mode="json") for c in citations],
        faithfulness=faithfulness,
        reasoning=reasoning,
    )

    cost = get_trace_cost(trace_id)
    return SessionMessageResponse(
        answer=answer,
        citations=citations,
        faithfulness=faithfulness,
        trace_id=trace_id,
        prompt_tokens=cost["prompt_tokens"],
        completion_tokens=cost["completion_tokens"],
        cost_usd=cost["cost_usd"],
        mode=request.mode,
        iterations=iterations,
        tool_calls_made=tool_calls_made,
        tool_errors=tool_errors,
    )


@router.post("/sessions/{session_id}/messages/stream")
def post_session_message_stream(
    session_id: str,
    request: SessionMessageRequest,
    principal: Principal = Depends(get_current_principal),
):
    """Token-streamed counterpart of POST /sessions/{id}/messages: relays
    /ask/stream's server-sent events unchanged, and persists the turn (user
    question + final assistant answer) just BEFORE forwarding the terminal
    `done` event - so a client that refetches the session as soon as it sees
    `done` always finds the turn already saved. If the stream ends in an
    error, or the client disconnects mid-stream, nothing is persisted.

    Unlike the JSON endpoint, `request.mode` is ignored: this is always the
    standard /ask pipeline, delivered as a stream.
    """
    _owned_session_or_404(session_id, principal)
    history = _session_history(session_id)

    # Everything up to the first token (query rewrite, retrieval, rerank,
    # table lookup, and the access-control chain - which raises a normal
    # HTTP error here, before any stream starts) runs synchronously inside
    # ask_stream(), so bind_session_id is safe for this part.
    with bind_session_id(session_id):
        upstream = ask_stream(
            AskRequest(
                question=request.question,
                history=history,
                user_group_id=request.user_group_id,
                document_group_id=request.document_group_id,
                filenames=request.filenames,
                top_k=request.top_k,
            ),
            principal=principal,
        )

    async def relay():
        # The remaining work (generation + faithfulness judge) happens while
        # the body is iterated, in worker threads that copy THIS task's
        # context on each step - so the session id is set once here, as a
        # segment (no token to reset), not via bind_session_id.
        set_session_id_for_segment(session_id)
        parts: list[str] = []
        redacted_message: str | None = None
        async for chunk in upstream.body_iterator:
            text = chunk.decode() if isinstance(chunk, (bytes, bytearray)) else chunk
            done_event = None
            failed = False
            # /ask/stream emits one complete `data: {...}` line per chunk.
            for line in text.splitlines():
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                try:
                    event = json.loads(line[5:].strip())
                except ValueError:
                    continue
                if "delta" in event:
                    parts.append(event["delta"])
                elif event.get("redacted"):
                    redacted_message = event.get("message")
                elif event.get("done"):
                    done_event = event
                elif "error" in event:
                    failed = True

            if done_event is not None and not failed:
                if done_event.get("retract") and done_event.get("corrected_answer"):
                    final_answer = done_event["corrected_answer"]
                elif done_event.get("pii_flagged") and redacted_message:
                    final_answer = redacted_message
                else:
                    final_answer = "".join(parts)
                await run_in_threadpool(
                    _persist_turn,
                    session_id,
                    request,
                    trace_id=done_event["trace_id"],
                    answer=final_answer,
                    citations=done_event.get("citations") or [],
                    faithfulness=done_event.get("faithfulness"),
                    reasoning=None,
                )
            yield text

    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    trace_header = upstream.headers.get("x-trace-id")
    if trace_header:
        headers["X-Trace-Id"] = trace_header
    return StreamingResponse(relay(), media_type="text/event-stream", headers=headers)


@router.get("/sessions/{session_id}/cost", response_model=CostBreakdownResponse)
def get_session_cost_endpoint(
    session_id: str, principal: Principal = Depends(get_current_principal)
):
    query_session = get_session_by_id(session_id)
    if query_session is None or query_session.owner_user_id != principal.id:
        raise HTTPException(status_code=404, detail="Session not found")
    return CostBreakdownResponse(**get_session_cost(session_id))


@router.get("/trace/{trace_id}/cost", response_model=CostBreakdownResponse)
def get_trace_cost_endpoint(
    trace_id: str, principal: Principal = Depends(get_current_principal)
):
    # get_trace_owner derives ownership via whatever QuerySession the
    # trace's CallCost rows are attached to. A trace with no session
    # association at all (a plain /search, /ask, or /ask/agentic call made
    # outside any session, or worker.py ingestion) has no ownership to
    # check, so it's correctly refused here rather than risk serving
    # another user's cost data - see get_trace_owner's docstring.
    owner_user_id = get_trace_owner(trace_id)
    if owner_user_id is None or owner_user_id != principal.id:
        raise HTTPException(status_code=404, detail="Trace not found")
    return CostBreakdownResponse(**get_trace_cost(trace_id))
