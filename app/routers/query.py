\
"""The core retrieval+generation surface: /search (raw retrieval, for
debugging/showing sources), /ask (full RAG: query rewrite -> hybrid
retrieval -> rerank -> optional text-to-SQL over extracted tables ->
grounded generation with citations, gated by an AI-judge faithfulness
check), /ask/stream (token-streamed generation), and /ask/agentic
(model-driven tool-calling alternative to /ask).

Tracing note: every request gets a trace_id (the OpenTelemetry trace id when
tracing is enabled - app.telemetry.new_trace_id - otherwise str(uuid.uuid4())) bound
via app.trace_context for the duration of the request. A logging.Filter
(app.logging_config.TraceIdFilter) stamps that trace_id onto every log
record emitted anywhere in the call graph - including app/retrieval.py,
app/generation.py, and app/openai_client.py - without those modules needing
to accept or forward a trace_id parameter themselves. It's also returned to
the caller in the response body (`trace_id`), so simple JSON clients - and
the /feedback flow, which needs to reference it in a later request - don't
need to read headers.

/search, /ask, and /ask/agentic use `bind_trace_id` (a token-based context
manager) since each runs as a single, uninterrupted synchronous call.
/ask/stream's generator uses `set_trace_id_for_segment` instead: Starlette
dispatches each `yield` of a StreamingResponse body through a freshly copied
async context, so a token captured before one yield can't be reset() after
a later one (this used to crash every /ask/stream request with "Token ...
was created in a different Context" and leave the HTTP response malformed)
and a value set before one yield is invisible after it. See
app.trace_context's docstrings for the full explanation.
"""

import hashlib
import json
import time
import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from prometheus_client import Histogram
from pydantic import BaseModel, Field
from starlette.responses import StreamingResponse

from app.agent import UNABLE_TO_COMPLETE_TEMPLATE, agentic_ask
from app.auth import Principal, get_current_principal
from app import telemetry
from app.cache import get_cached, make_cache_key, set_cached
from app.config import settings
from app import cost_budget
from app.cost_tracking import get_request_cost, reset_request_cost
from app.document_groups import GroupAccessDenied, resolve_query_scope
from app.feedback_store import remember_qa
from app.openai_client import (
    GENERATION_SCHEMA_FAILED_MESSAGE,
    GENERATION_SERVICE_ERROR_MESSAGE,
)
from app.generation import (
    FAITHFULNESS_CHECK_FAILED_MESSAGE,
    NOT_FOUND_MESSAGE,
    answer_question,
    filter_relevant_chunks,
    judge_faithfulness,
)
from app.guardrails import (
    INPUT_PII_REJECTION_MESSAGE,
    OUTPUT_PII_FALLBACK_MESSAGE,
    PII_INPUT_BLOCKED,
    PII_OUTPUT_REDACTED,
    PROMPT_INJECTION_DETECTED,
    looks_like_injection_attempt,
    scan_for_pii,
)
from app.logging_config import get_logger
from app.metrics import FAITHFULNESS_JUDGMENTS, QUERY_LATENCY, record_cost_goodput, record_goodput
from app.openai_client import generate_grounded_answer_stream, rewrite_query
from app.qdrant_store import get_qdrant_client
from app.reranker import rerank
from app.retrieval import expand_to_parent_context, hybrid_search
from app.schemas import (
    AgenticAskRequest,
    AskRequest,
    AskResponse,
    Citation,
    SearchRequest,
    SearchResponse,
    SearchResult,
    TableCitation,
)
from app.tables import answer_from_tables
from app.trace_context import bind_trace_id, set_trace_id_for_segment

logger = get_logger(__name__)
router = APIRouter()

# Sub-latency breakdown of the /ask (and /ask/stream) pipeline:
# QUERY_LATENCY alone only says the whole endpoint got slow, not *which*
# stage - this labeled histogram (mirroring OPENAI_CALL_LATENCY's
# call_type label in app/openai_client.py, and QUERY_LATENCY's own
# endpoint label) makes that diagnosable.
ASK_STAGE_LATENCY = Histogram(
    "paperparser_ask_stage_latency_seconds",
    "Latency of each named stage of the /ask (and /ask/stream) pipeline",
    ["stage"],
)

# How much trailing, not-yet-sent text /ask/stream always keeps buffered
# before flushing to the client (see event_stream below). Comfortably larger
# than any of app.guardrails.scan_for_pii's patterns (email/phone/ssn/credit
# card are all well under this), so a PII match is always fully contained in
# either the held-back tail or the portion already scanned before release -
# never split across a flush boundary.
STREAM_PII_HOLDBACK_CHARS = 80


class AgenticAskResponse(BaseModel):
    """Distinct from AskResponse (which has rewritten_question/table_result
    fields specific to the fixed retrieve-then-optionally-query-tables
    pipeline) since /ask/agentic's model itself plans which tool(s) it
    calls, so the meaningful observability surface here is `iterations` and
    `tool_calls_made`, not a single rewritten query or table_result slot.
    """

    answer: str
    citations: list[Citation]
    iterations: int
    tool_calls_made: list[str]
    faithfulness: Literal["yes", "no", "partially"] | None = None
    # Tool calls that failed during the run (empty on a clean run).
    tool_errors: list[str] = Field(default_factory=list)
    trace_id: str


def _normalize_for_cache(text: str) -> str:
    return "".join(text.strip().lower().split())


def _history_fingerprint(history: list[dict]) -> str | None:
    """A cache key built only from the raw question (ignoring history) can
    serve a WRONG cached answer: two different conversations asking the
    same literal follow-up question ("How about Emily Doe?") rewrite to
    different self-contained questions depending on prior turns, so the
    cached answer for one conversation isn't valid for the other. Returning
    None when history is empty preserves the exact-match cache's value for
    the common case (a standalone question); a short hash otherwise keys
    different conversations apart without blowing up the cache with
    effectively-unique keys per turn.
    """
    if not history:
        return None
    normalized = json.dumps(history, sort_keys=True, default=str)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _citations_payload(citations: list[Citation]) -> list[dict]:
    return [c.model_dump() for c in citations]


@telemetry.traced("access.resolve_scope")
def _resolve_scope_or_error(
    principal: Principal,
    user_group_id: str,
    document_group_id: str,
    filenames: list[str] | None,
) -> None:
    """Runs the ACCESS_CONTROL_DESIGN.md sec.4 access-control chain (via
    app.document_groups.resolve_query_scope) ahead of every retrieval-
    serving endpoint, translating its typed exceptions into the right HTTP
    status - this MUST run before make_cache_key/get_cached on both the hit
    and miss paths (sec.5's "single most important invariant"), which is
    why every caller below calls this first, unconditionally, before
    touching the cache at all.
    """
    telemetry.set_attributes(
        **{
            "enduser.id": principal.id,
            "paperparser.user_group_id": user_group_id,
            "paperparser.document_group_id": document_group_id,
        }
    )
    try:
        return resolve_query_scope(
            principal, user_group_id, document_group_id, filenames
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except GroupAccessDenied as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/search", response_model=SearchResponse)
def search(
    request: SearchRequest,
    principal: Principal = Depends(get_current_principal),
):
    trace_id = telemetry.new_trace_id()
    with bind_trace_id(trace_id, user_id=principal.id):
        start = time.monotonic()
        # Before any work: over budget / kill switch -> 429/503 + Retry-After.
        cost_budget.enforce_budget(principal)
        reset_request_cost()

        pii_types = scan_for_pii(request.query)
        if pii_types:
            PII_INPUT_BLOCKED.inc()
            logger.warning(
                "input_pii_detected",
                extra={
                    "endpoint": "search",
                    "pii_types": pii_types,
                },
            )
            raise HTTPException(
                status_code=400,
                detail={
                    "message": INPUT_PII_REJECTION_MESSAGE,
                    "trace_id": trace_id,
                },
            )

        if looks_like_injection_attempt(request.query):
            PROMPT_INJECTION_DETECTED.inc()
            logger.warning(
                "prompt_injection_heuristic_triggered",
                extra={"endpoint": "search"},
            )

        # Sec.5's single most important invariant: this runs before every
        # cache lookup, on both the hit and miss paths - never inferred
        # from or skipped because of a cache hit.
        scope = _resolve_scope_or_error(
            principal,
            request.user_group_id,
            request.document_group_id,
            request.filenames,
        )

        cache_key = make_cache_key(
            endpoint="search",
            document_group_id=scope.document_group_id,
            content_version=scope.content_version,
            query=_normalize_for_cache(request.query),
            filenames=scope.object_keys,
            top_k=request.top_k,
        )
        cached = get_cached(cache_key)
        telemetry.set_attributes(**{"cache.hit": cached is not None})
        if cached is not None:
            logger.info("search_cache_hit")
            elapsed = time.monotonic() - start
            QUERY_LATENCY.labels(endpoint="search").observe(elapsed)
            record_goodput("search", elapsed)
            record_cost_goodput("search", get_request_cost())
            return SearchResponse(
                results=cached["response"]["results"], trace_id=trace_id
            )
        logger.info("search_cache_miss")

        if not scope.object_keys:
            # An empty resolved set means zero results, explicitly - never
            # "no filter" (ACCESS_CONTROL_DESIGN.md sec.4) - so retrieval
            # skipped entirely rather than passed an empty list, which
            # hybrid search would otherwise treat as unfiltered.
            set_cached(cache_key, {"results": []})
            elapsed = time.monotonic() - start
            QUERY_LATENCY.labels(endpoint="search").observe(elapsed)
            record_goodput("search", elapsed)
            record_cost_goodput("search", get_request_cost())
            return SearchResponse(results=[], trace_id=trace_id)

        client = get_qdrant_client()
        chunks = hybrid_search(
            client,
            settings.qdrant_collection,
            request.query,
            filenames=scope.object_keys,
            document_group_id=scope.document_group_id,
            narrowed=scope.narrowed,
            final_limit=max(
                request.top_k, settings.retrieval_prefetch_limit // 2
            ),
        )
        reranked = rerank(request.query, chunks, top_k=request.top_k)

        results = []
        redacted_count = 0
        for c in reranked:
            text = c.text
            if scan_for_pii(text):
                # Retrieved chunk text comes straight from the source paper,
                # not from the model, but the output guardrail still applies
                # to any content this API returns - redact consistently with
                # /ask's output-guardrail behavior rather than leaving /search
                # as the one endpoint with no output-side check at all.
                redacted_count += 1
                text = OUTPUT_PII_FALLBACK_MESSAGE
            results.append(
                SearchResult(
                    text=text,
                    citation=Citation(
                        filename=c.filename,
                        paper_title=c.paper_title,
                        page_number=c.page_number,
                        chunk_id=c.child_id,
                        score=c.score,
                        language=c.language,
                    ),
                )
            )

        if redacted_count:
            PII_OUTPUT_REDACTED.inc(redacted_count)
            logger.warning(
                "output_pii_detected",
                extra={
                    "endpoint": "search",
                    "redacted_count": redacted_count,
                },
            )

        set_cached(
            cache_key, {"results": [r.model_dump() for r in results]}
        )

        elapsed = time.monotonic() - start
        QUERY_LATENCY.labels(endpoint="search").observe(elapsed)
        record_goodput("search", elapsed)
        record_cost_goodput("search", get_request_cost())

        return SearchResponse(results=results, trace_id=trace_id)


@router.post("/ask", response_model=AskResponse)
def ask(
    request: AskRequest,
    principal: Principal = Depends(get_current_principal),
):
    trace_id = telemetry.new_trace_id()
    with bind_trace_id(trace_id, user_id=principal.id):
        start = time.monotonic()
        # Before any work: over budget / kill switch -> 429/503 + Retry-After.
        cost_budget.enforce_budget(principal)
        reset_request_cost()

        pii_types = scan_for_pii(request.question)
        if pii_types:
            PII_INPUT_BLOCKED.inc()
            logger.warning(
                "input_pii_detected",
                extra={
                    "endpoint": "ask",
                    "pii_types": pii_types,
                },
            )
            return AskResponse(
                answer=INPUT_PII_REJECTION_MESSAGE,
                rewritten_question=request.question,
                citations=[],
                table_result=None,
                faithfulness=None,
                trace_id=trace_id,
            )

        if looks_like_injection_attempt(request.question):
            PROMPT_INJECTION_DETECTED.inc()
            logger.warning(
                "prompt_injection_heuristic_triggered",
                extra={"endpoint": "ask"},
            )

        history = [turn.model_dump() for turn in request.history]

        # Sec.5's single most important invariant: this runs before every
        # cache lookup, on both the hit and miss paths.
        scope = _resolve_scope_or_error(
            principal,
            request.user_group_id,
            request.document_group_id,
            request.filenames,
        )

        # Cache key uses the raw (pre-rewrite) question plus a fingerprint of
        # conversation history (see _history_fingerprint) - None for the
        # common standalone-question case, so exact-match caching still
        # works for it, but a history-dependent follow-up no longer risks a
        # cache hit against an answer computed from a different conversation.
        cache_key = make_cache_key(
            endpoint="ask",
            document_group_id=scope.document_group_id,
            content_version=scope.content_version,
            question=_normalize_for_cache(request.question),
            filenames=scope.object_keys,
            top_k=request.top_k,
            history_fingerprint=_history_fingerprint(history),
        )
        cached = get_cached(cache_key)
        telemetry.set_attributes(**{"cache.hit": cached is not None})
        if cached is not None:
            logger.info("ask_cache_hit")
            payload = cached["response"]
            remember_qa(
                trace_id,
                request.question,
                payload["answer"],
                payload.get("citations"),
            )
            elapsed = time.monotonic() - start
            QUERY_LATENCY.labels(endpoint="ask").observe(elapsed)
            record_goodput("ask", elapsed)
            record_cost_goodput("ask", get_request_cost())
            return AskResponse(
                answer=payload["answer"],
                rewritten_question=payload["rewritten_question"],
                citations=payload["citations"],
                table_result=payload["table_result"],
                faithfulness=payload.get("faithfulness"),
                reasoning=payload.get("reasoning"),
                trace_id=trace_id,
            )

        logger.info("ask_cache_miss")

        if not scope.object_keys:
            # An empty resolved set means zero results, explicitly - never
            # "no filter" (ACCESS_CONTROL_DESIGN.md sec.4) - so retrieval
            # generation are skipped entirely.
            remember_qa(trace_id, request.question, NOT_FOUND_MESSAGE, [])
            elapsed = time.monotonic() - start
            QUERY_LATENCY.labels(endpoint="ask").observe(elapsed)
            record_goodput("ask", elapsed)
            record_cost_goodput("ask", get_request_cost())
            return AskResponse(
                answer=NOT_FOUND_MESSAGE,
                rewritten_question=request.question,
                citations=[],
                table_result=None,
                faithfulness=None,
                trace_id=trace_id,
            )

        t0 = time.monotonic()
        rewritten_question = rewrite_query(history, request.question)
        ASK_STAGE_LATENCY.labels(stage="query_rewrite").observe(
            time.monotonic() - t0
        )

        client = get_qdrant_client()
        t0 = time.monotonic()
        chunks = hybrid_search(
            client,
            settings.qdrant_collection,
            rewritten_question,
            filenames=scope.object_keys,
            document_group_id=scope.document_group_id,
            narrowed=scope.narrowed,
        )
        ASK_STAGE_LATENCY.labels(stage="retrieval").observe(
            time.monotonic() - t0
        )

        t0 = time.monotonic()
        reranked = rerank(
            rewritten_question, chunks, top_k=request.top_k
        )
        ASK_STAGE_LATENCY.labels(stage="rerank").observe(
            time.monotonic() - t0
        )

        t0 = time.monotonic()
        table_answer = answer_from_tables(
            rewritten_question, filenames=scope.object_keys
        )
        ASK_STAGE_LATENCY.labels(stage="table_lookup").observe(
            time.monotonic() - t0
        )

        t0 = time.monotonic()
        answer, citations, table_citation, faithfulness, reasoning = (
            answer_question(rewritten_question, reranked, table_answer)
        )
        ASK_STAGE_LATENCY.labels(stage="generation").observe(
            time.monotonic() - t0
        )

        output_pii_types = scan_for_pii(answer)
        if output_pii_types:
            PII_OUTPUT_REDACTED.inc()
            logger.warning(
                "output_pii_detected",
                extra={
                    "endpoint": "ask",
                    "pii_types": output_pii_types,
                    "severity": "high",
                },
            )
            answer = OUTPUT_PII_FALLBACK_MESSAGE
            # The model's reasoning trace can echo the same context it drew
            # an answer from (including any PII in that context), so it gets
            # the same treatment as the answer itself rather than leaking
            # through a field nobody thought to scan.
            reasoning = ""

        if (
            answer
            not in (
                NOT_FOUND_MESSAGE,
                FAITHFULNESS_CHECK_FAILED_MESSAGE,
                GENERATION_SCHEMA_FAILED_MESSAGE,
                GENERATION_SERVICE_ERROR_MESSAGE,
            )
            and not output_pii_types
        ):
            set_cached(
                cache_key,
                {
                    "answer": answer,
                    "rewritten_question": rewritten_question,
                    "citations": _citations_payload(citations),
                    "table_result": (
                        table_citation.model_dump()
                        if table_citation
                        else None
                    ),
                    "faithfulness": faithfulness,
                    "reasoning": reasoning,
                },
            )

        remember_qa(
            trace_id,
            request.question,
            answer,
            _citations_payload(citations),
        )
        elapsed = time.monotonic() - start
        QUERY_LATENCY.labels(endpoint="ask").observe(elapsed)
        record_goodput("ask", elapsed)
        record_cost_goodput("ask", get_request_cost())

        return AskResponse(
            answer=answer,
            rewritten_question=rewritten_question,
            citations=citations,
            table_result=table_citation,
            faithfulness=faithfulness,
            reasoning=reasoning,
            trace_id=trace_id,
        )


@router.post("/ask/stream")
def ask_stream(
    request: AskRequest,
    principal: Principal = Depends(get_current_principal),
):
    trace_id = telemetry.new_trace_id()
    with bind_trace_id(trace_id, user_id=principal.id):
        start = time.monotonic()
        # Before any work: over budget / kill switch -> 429/503 + Retry-After.
        cost_budget.enforce_budget(principal)

        pii_types = scan_for_pii(request.question)
        if pii_types:
            PII_INPUT_BLOCKED.inc()
            logger.warning(
                "input_pii_detected",
                extra={
                    "endpoint": "ask_stream",
                    "pii_types": pii_types,
                },
            )
            raise HTTPException(
                status_code=400,
                detail={
                    "message": INPUT_PII_REJECTION_MESSAGE,
                    "trace_id": trace_id,
                },
            )

        if looks_like_injection_attempt(request.question):
            PROMPT_INJECTION_DETECTED.inc()
            logger.warning(
                "prompt_injection_heuristic_triggered",
                extra={"endpoint": "ask_stream"},
            )

        history = [turn.model_dump() for turn in request.history]

        # Sec.5's single most important invariant: this runs before every
        # cache lookup, on both the hit and miss paths.
        scope = _resolve_scope_or_error(
            principal,
            request.user_group_id,
            request.document_group_id,
            request.filenames,
        )

        # Shares the "ask" cache namespace with /ask: the underlying RAG answer
        # for a given question/filenames/top_k/history is the same content
        # regardless of whether it's delivered in one shot or streamed.
        cache_key = make_cache_key(
            endpoint="ask",
            document_group_id=scope.document_group_id,
            content_version=scope.content_version,
            question=_normalize_for_cache(request.question),
            filenames=scope.object_keys,
            top_k=request.top_k,
            history_fingerprint=_history_fingerprint(history),
        )
        cached = get_cached(cache_key)
        telemetry.set_attributes(**{"cache.hit": cached is not None})

        if cached is not None:
            logger.info("ask_stream_cache_hit")
            payload = cached["response"]

            def cached_event_stream():
                # NOTE: uses set_trace_id_for_segment, not bind_trace_id - see
                # this module's top-level docstring and app.trace_context for
                # why. This generator has two yields, so trace_id must be
                # re-established after each one, not just set once at the top.
                set_trace_id_for_segment(trace_id, principal.id)
                yield f"data: {json.dumps({'delta': payload['answer']})}\n"

                set_trace_id_for_segment(trace_id, principal.id)
                remember_qa(
                    trace_id,
                    request.question,
                    payload["answer"],
                    payload.get("citations"),
                )
                elapsed = time.monotonic() - start
                QUERY_LATENCY.labels(endpoint="ask_stream").observe(
                    elapsed
                )
                record_goodput("ask_stream", elapsed)
                done_payload = {
                    "done": True,
                    "trace_id": trace_id,
                    "citations": payload["citations"],
                    "table_result": payload.get("table_result"),
                    "faithfulness": payload.get("faithfulness"),
                    "pii_flagged": False,
                    # A cached entry is only ever stored when faithfulness != "no"
                    # (see the set_cached call below in the live-generation
                    # path), so a cache hit can never need a retraction - these
                    # are included anyway so clients always see the same
                    # done-event shape regardless of cache hit/miss.
                    "retract": False,
                    "corrected_answer": None,
                }
                yield f"data: {json.dumps(done_payload)}\n"

            return StreamingResponse(
                cached_event_stream(),
                media_type="text/event-stream",
                headers={"X-Trace-Id": trace_id},
            )

        logger.info("ask_stream_cache_miss")

        t0 = time.monotonic()
        rewritten_question = rewrite_query(history, request.question)
        ASK_STAGE_LATENCY.labels(stage="query_rewrite").observe(
            time.monotonic() - t0
        )

        # An empty resolved set means zero results, explicitly (sec.4) - the
        # event_stream generator below already renders NOT_FOUND_MESSAGE
        # whenever context_blocks is empty, so retrieval/table-lookup are
        # simply skipped rather than ever passed an empty list (which
        # hybrid_search/answer_from_tables would otherwise treat as
        # unfiltered).
        relevant_chunks = []
        table_answer = None

        if scope.object_keys:
            client = get_qdrant_client()
            t0 = time.monotonic()
            chunks = hybrid_search(
                client,
                settings.qdrant_collection,
                rewritten_question,
                filenames=scope.object_keys,
                document_group_id=scope.document_group_id,
                narrowed=scope.narrowed,
            )
            ASK_STAGE_LATENCY.labels(stage="retrieval").observe(
                time.monotonic() - t0
            )

            t0 = time.monotonic()
            reranked = rerank(
                rewritten_question, chunks, top_k=request.top_k
            )
            ASK_STAGE_LATENCY.labels(stage="rerank").observe(
                time.monotonic() - t0
            )

            relevant_chunks = filter_relevant_chunks(reranked)

            t0 = time.monotonic()
            table_answer = answer_from_tables(
                rewritten_question, filenames=scope.object_keys
            )
            ASK_STAGE_LATENCY.labels(stage="table_lookup").observe(
                time.monotonic() - t0
            )

        citations = [
            Citation(
                filename=c.filename,
                paper_title=c.paper_title,
                page_number=c.page_number,
                chunk_id=c.child_id,
                score=c.score,
                language=c.language,
            )
            for c in relevant_chunks
        ]

        # Expanded to each chunk's parent_text, not just its own ~250-token
        # child text (parent/child retrieval) - mirrors
        # app.generation.answer_question's context assembly; citations above
        # stay per-child regardless of which blocks got merged by parent.
        context_blocks = [
            text
            for text, _ in expand_to_parent_context(relevant_chunks)
        ]
        table_citation = None
        if table_answer is not None:
            context_blocks.append(
                f"Structured table query result. Columns: {table_answer.columns}. Rows: {table_answer.rows[:20]}"
            )
            table_citation = TableCitation(
                sql=table_answer.sql,
                columns=table_answer.columns,
                rows=[list(row) for row in table_answer.rows[:50]],
            )

        def event_stream():
            # See module docstring / app.trace_context: this generator's
            # yields are dispatched through Starlette's iterate_in_threadpool,
            # which copies the async context fresh for every `next()` call.
            # set_trace_id_for_segment must therefore be called again at the
            # top of every segment that runs after a yield - the loop body,
            # the post-loop code, and the exception handler - not just once
            # at the top of the function.
            set_trace_id_for_segment(trace_id, principal.id)
            full_answer_parts: list[str] = []
            pending = ""
            pii_types_found: list[str] = []
            try:
                if not context_blocks:
                    full_answer_parts.append(NOT_FOUND_MESSAGE)
                    yield f"data: {json.dumps({'delta': NOT_FOUND_MESSAGE})}\n"
                else:
                    t_gen0 = time.monotonic()
                    for delta in generate_grounded_answer_stream(
                        rewritten_question, context_blocks
                    ):
                        set_trace_id_for_segment(trace_id, principal.id)
                        full_answer_parts.append(delta)
                        pending += delta

                        # Real-time PII redaction (output guardrail):
                        # scan the ENTIRE buffered tail - not just the slice
                        # about to be released - before releasing anything.
                        # A PII pattern can arrive spread across several small
                        # deltas (e.g. "...t bob" then "@example.c" then
                        # "om..."): no single fragment alone matches the email
                        # regex, but the assembled text is a real email, so
                        # scanning only the newly-releasable slice in
                        # isolation would let it slip through in pieces.
                        # Scanning the whole buffer catches a match as soon as
                        # it's fully present, regardless of where in the
                        # Scanning the whole buffer catches a match as soon as it's
                        # fully present, regardless of where in the
                        # buffer it falls, and STREAM_PII_HOLDBACK_CHARS is
                        # comfortably larger than any pattern scan_for_pii
                        # looks for, so a match is always caught while still
                        # fully unsent.
                        found = scan_for_pii(pending)
                        if found:
                            pii_types_found = found
                            break
                        release_len = (
                            len(pending) - STREAM_PII_HOLDBACK_CHARS
                        )
                        if release_len > 0:
                            yield f"data: {json.dumps({'delta': pending[:release_len]})}\n"
                            pending = pending[release_len:]

                    set_trace_id_for_segment(trace_id, principal.id)
                    ASK_STAGE_LATENCY.labels(stage="generation").observe(
                        time.monotonic() - t_gen0
                    )

                if not pii_types_found and pending:
                    found = scan_for_pii(pending)
                    if found:
                        pii_types_found = found
                    else:
                        yield f"data: {json.dumps({'delta': pending})}\n"
                        pending = ""

                full_answer = "".join(full_answer_parts)

                if pii_types_found:
                    PII_OUTPUT_REDACTED.inc()
                    logger.warning(
                        "output_pii_detected_in_stream",
                        extra={
                            "endpoint": "ask_stream",
                            "pii_types": pii_types_found,
                            "severity": "high",
                        },
                    )
                    yield f"data: {json.dumps({'redacted': True, 'message': OUTPUT_PII_FALLBACK_MESSAGE})}\n"

                # Faithfulness judging is still best-effort for the parts of
                # the answer already streamed: unlike PII (a fast local regex
                # check that can run on a small buffered tail with no added
                # latency), verifying faithfulness needs a full LLM call
                # against the *complete* answer, so it can only run after
                # everything has already been sent. It cannot retract tokens
                # already delivered to the transport - that part is a genuine
                # limit of real-time token streaming, not something buffering
                # can fix without eliminating the streaming latency benefit
                # this endpoint exists for. What it CAN do is tell a
                # cooperating client, via the `retract`/`corrected_answer`
                # fields on the final `done` event below, that the answer it
                # just displayed should be discarded and replaced - turning
                # "silently flagged in a log a human might read" into an
                # actionable signal the client can act on immediately.
                faithfulness = None
                if context_blocks and settings.enable_faithfulness_judge and not pii_types_found:
                    try:
                        judgment = judge_faithfulness(
                            full_answer, context_blocks
                        )
                        faithfulness = judgment.get("faithful")
                        FAITHFULNESS_JUDGMENTS.labels(
                            verdict=faithfulness or "unknown"
                        ).inc()
                    except Exception:
                        logger.exception(
                            "faithfulness_judge_call_failed_in_stream"
                        )

                remember_answer = (
                    OUTPUT_PII_FALLBACK_MESSAGE
                    if pii_types_found
                    else full_answer
                )
                remember_qa(
                    trace_id,
                    rewritten_question,
                    remember_answer,
                    _citations_payload(citations),
                )

                if (
                    not pii_types_found
                    and full_answer != NOT_FOUND_MESSAGE
                    and context_blocks
                    and faithfulness != "no"
                ):
                    set_cached(
                        cache_key,
                        {
                            "answer": full_answer,
                            "rewritten_question": rewritten_question,
                            "citations": _citations_payload(citations),
                            "table_result": (
                                table_citation.model_dump()
                                if table_citation
                                else None
                            ),
                            "faithfulness": faithfulness,
                        },
                    )

                elapsed = time.monotonic() - start
                QUERY_LATENCY.labels(endpoint="ask_stream").observe(
                    elapsed
                )
                record_goodput("ask_stream", elapsed)

                retract = faithfulness == "no"
                done_payload = {
                    "done": True,
                    "trace_id": trace_id,
                    "citations": _citations_payload(citations),
                    "table_result": (
                        table_citation.model_dump()
                        if table_citation
                        else None
                    ),
                    "faithfulness": faithfulness,
                    "pii_flagged": bool(pii_types_found),
                    # A cooperating client should discard the tokens it just
                    # displayed and show corrected_answer instead when
                    # retract is true - see the comment above judge_faithfulness's
                    # call for why this can only ever be a post-hoc correction,
                    # not a true withhold-before-display.
                    "retract": retract,
                    "corrected_answer": (
                        FAITHFULNESS_CHECK_FAILED_MESSAGE
                        if retract
                        else None
                    ),
                }
                yield f"data: {json.dumps(done_payload)}\n"
            except Exception:
                set_trace_id_for_segment(trace_id, principal.id)
                logger.exception("ask_stream_generation_failed")
                yield f"data: {json.dumps({'error': 'generation_failed', 'trace_id': trace_id})}\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"X-Trace-Id": trace_id},
        )


@router.post("/ask/agentic", response_model=AgenticAskResponse)
def ask_agentic(
    request: AgenticAskRequest,
    principal: Principal = Depends(get_current_principal),
):
    """Agentic alternative to /ask: instead of always
    calling hybrid_search AND answer_from_tables in a fixed order, the model
    plans which tool(s) it needs via app.agent.agentic_ask, and may iterate.
    Follows the same trace_id/guardrail/cache/stage-latency pattern as /ask,
    just against a separate "ask_agentic" cache namespace since the response
    shape (iterations, tool_calls_made) differs from AskResponse.

    Uses AgenticAskRequest, not AskRequest: agentic_ask already supported a
    max_iterations override that was unreachable through the API when this
    endpoint reused AskRequest (which has no such field, and a top_k field
    that has no meaning here since the model decides how much to retrieve
    per tool call).
    """

    trace_id = telemetry.new_trace_id()
    with bind_trace_id(trace_id, user_id=principal.id):
        start = time.monotonic()
        # Before any work: over budget / kill switch -> 429/503 + Retry-After.
        cost_budget.enforce_budget(principal)
        reset_request_cost()

        pii_types = scan_for_pii(request.question)
        if pii_types:
            PII_INPUT_BLOCKED.inc()
            logger.warning(
                "input_pii_detected",
                extra={
                    "endpoint": "ask_agentic",
                    "pii_types": pii_types,
                },
            )
            return AgenticAskResponse(
                answer=INPUT_PII_REJECTION_MESSAGE,
                citations=[],
                iterations=0,
                tool_calls_made=[],
                faithfulness=None,
                trace_id=trace_id,
            )

        if looks_like_injection_attempt(request.question):
            PROMPT_INJECTION_DETECTED.inc()
            logger.warning(
                "prompt_injection_heuristic_triggered",
                extra={"endpoint": "ask_agentic"},
            )

        history = [turn.model_dump() for turn in request.history]

        # Sec.5's single most important invariant: this runs before every
        # cache lookup, on both the hit and miss paths.
        scope = _resolve_scope_or_error(
            principal,
            request.user_group_id,
            request.document_group_id,
            request.filenames,
        )

        # No top_k (this endpoint doesn't use it - the model decides how
        # much to retrieve per tool call), but DOES include
        # history_fingerprint - closing an existing gap where this
        # endpoint's cache key omitted history even though agentic_ask
        # uses it (ACCESS_CONTROL_DESIGN.md sec.5).
        cache_key = make_cache_key(
            endpoint="ask_agentic",
            document_group_id=scope.document_group_id,
            content_version=scope.content_version,
            question=_normalize_for_cache(request.question),
            filenames=scope.object_keys,
            history_fingerprint=_history_fingerprint(history),
        )
        cached = get_cached(cache_key)
        telemetry.set_attributes(**{"cache.hit": cached is not None})
        if cached is not None:
            logger.info("ask_agentic_cache_hit")
            payload = cached["response"]
            remember_qa(
                trace_id,
                request.question,
                payload["answer"],
                payload.get("citations"),
            )
            elapsed = time.monotonic() - start
            QUERY_LATENCY.labels(endpoint="ask_agentic").observe(elapsed)
            record_goodput("ask_agentic", elapsed)
            record_cost_goodput("ask_agentic", get_request_cost())
            return AgenticAskResponse(
                answer=payload["answer"],
                citations=payload["citations"],
                iterations=payload["iterations"],
                tool_calls_made=payload["tool_calls_made"],
                faithfulness=payload.get("faithfulness"),
                trace_id=trace_id,
            )

        logger.info("ask_agentic_cache_miss")

        if not scope.object_keys:
            # An empty resolved set means zero results, explicitly - never
            # "no filter" (ACCESS_CONTROL_DESIGN.md sec.4) - so retrieval/
            # generation are skipped entirely.
            remember_qa(trace_id, request.question, NOT_FOUND_MESSAGE, [])
            elapsed = time.monotonic() - start
            QUERY_LATENCY.labels(endpoint="ask_agentic").observe(elapsed)
            record_goodput("ask_agentic", elapsed)
            record_cost_goodput("ask_agentic", get_request_cost())
            return AgenticAskResponse(
                answer=NOT_FOUND_MESSAGE,
                citations=[],
                iterations=0,
                tool_calls_made=[],
                faithfulness=None,
                trace_id=trace_id,
            )

        t0 = time.monotonic()
        result = agentic_ask(
            request.question,
            history=history,
            filenames=scope.object_keys,
            document_group_id=scope.document_group_id,
            filenames_narrowed=scope.narrowed,
            max_iterations=request.max_iterations,
        )
        ASK_STAGE_LATENCY.labels(stage="agentic_loop").observe(
            time.monotonic() - t0
        )

        answer = result["answer"]
        citations = result["citations"]
        iterations = result["iterations"]
        tool_calls_made = result["tool_calls_made"]
        faithfulness = result.get("faithfulness")
        tool_errors = result.get("tool_errors", [])

        output_pii_types = scan_for_pii(answer)
        if output_pii_types:
            PII_OUTPUT_REDACTED.inc()
            logger.warning(
                "output_pii_detected",
                extra={
                    "endpoint": "ask_agentic",
                    "pii_types": output_pii_types,
                    "severity": "high",
                },
            )
            answer = OUTPUT_PII_FALLBACK_MESSAGE

        # Not cached: an unfinished agent run (loop hit max_iterations without a
        # final answer) shouldn't be served back as if it were a settled result.
        incomplete = answer == UNABLE_TO_COMPLETE_TEMPLATE.format(
            n=iterations
        )
        if not output_pii_types and not incomplete and not tool_errors:
            set_cached(
                cache_key,
                {
                    "answer": answer,
                    "citations": _citations_payload(citations),
                    "iterations": iterations,
                    "tool_calls_made": tool_calls_made,
                    "faithfulness": faithfulness,
                },
            )

        remember_qa(
            trace_id, request.question, answer, _citations_payload(citations)
        )
        elapsed = time.monotonic() - start
        QUERY_LATENCY.labels(endpoint="ask_agentic").observe(elapsed)
        record_goodput("ask_agentic", elapsed)
        record_cost_goodput("ask_agentic", get_request_cost())

        return AgenticAskResponse(
            answer=answer,
            citations=citations,
            iterations=iterations,
            tool_calls_made=tool_calls_made,
            faithfulness=faithfulness,
            tool_errors=tool_errors,
            trace_id=trace_id,
        )
