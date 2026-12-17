"""Agentic alternative to the fixed /ask pipeline: /ask always calls
hybrid_search AND answer_from_tables, in that fixed order, regardless of
whether the question needs one, both, or neither. Here the model itself plans which of the two tools below (if any)
it needs, can call more than one, and can iterate with a refined query if
its first attempt didn't return enough to answer.

Tool results fed back to the model are, transitively, the exact same kind
of untrusted paper-derived content app.openai_client already has to defend
prompts against (a malicious string in a table cell or a retrieved chunk
could just as easily try to inject instructions here) - so every tool
result is wrapped with app.openai_client's own UNTRUSTED_CONTENT_TAG /
PROMPT_INJECTION_DEFENSE_INSTRUCTION framing instead of inventing a second,
inconsistent defense.

Bounded loop: an agent can otherwise burn through API calls
unboundedly, so `max_iterations` is a hard cap on model round-trips. If
the model keeps requesting tools without ever producing a final answer, the
loop stops and returns a clear "unable to complete" result rather than
looping forever.
"""

import json
import time

from app.config import settings
from app.cost_budget import budget_exhausted_now
from app.cost_tracking import record_cost
from app.generation import FAITHFULNESS_CHECK_FAILED_MESSAGE, judge_faithfulness
from app.knowledge_graph import query_graph
from app import telemetry
from app.logging_config import get_logger
from app.metrics import FAITHFULNESS_JUDGMENTS, MODEL_FALLBACK_USED, OPENAI_CALL_ERRORS, OPENAI_CALL_LATENCY
from app.openai_client import (
    UNTRUSTED_CONTENT_TAG,
    agent_system_prompt,
    check_model_drift,
    get_openai_client,
)
from app.qdrant_store import get_qdrant_client
from app.reranker import rerank
from app.retrieval import expand_to_parent_context, hybrid_search
from app.retry import OPENAI_TRANSIENT_ERRORS
from app.schemas import Citation
from app.tables import answer_from_tables

logger = get_logger(__name__)

UNABLE_TO_COMPLETE_TEMPLATE = "Unable to complete after {n} tool-calling steps."
TOOLS_FAILED_MESSAGE = (
    "I couldn't retrieve any information to answer this because my search tools failed. "
    "Please try again in a moment."
)

SEARCH_PAPERS_TOOL = {
    "type": "function",
    "function": {
        "name": "search_papers",
        "description": (
            "Semantic search over the indexed research papers (hybrid dense+sparse retrieval, "
            "cross-encoder reranked). Use this for questions about concepts, findings, methods, "
            "or anything likely to appear as prose, figures, or descriptions in the papers."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query to run against the paper corpus.",
                },
                "filenames": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional list of filenames to restrict the search to. Omit to search "
                        "all indexed papers."
                    ),
                },
            },
            "required": ["query"],
        },
    },
}

QUERY_TABLES_TOOL = {
    "type": "function",
    "function": {
        "name": "query_tables",
        "description": (
            "Answers questions about structured/tabular data extracted from the papers (e.g. "
            "numeric comparisons, aggregates, or exact values from a results table) by "
            "translating the question into SQL and running it against the extracted-tables "
            "store. Returns null if the question isn't applicable to any known table."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The natural-language question to answer using table data.",
                },
                "filenames": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional list of filenames to restrict the table lookup to. Omit to "
                        "search tables from all indexed papers."
                    ),
                },
            },
            "required": ["question"],
        },
    },
}

QUERY_GRAPH_TOOL = {
    "type": "function",
    "function": {
        "name": "query_graph",
        "description": (
            "Answers cross-paper relationship questions (e.g. 'which papers use method X', 'which "
            "papers evaluate on dataset Y', 'which papers cite Z') using the knowledge-graph layer "
            "extracted at ingestion time - relationships between a paper and the methods, datasets, "
            "tools, models, or metrics it uses/evaluates/compares/extends/cites. Use this instead of "
            "search_papers when the question is about WHICH papers relate to something, not about "
            "what a specific paper says. Returns null if no named entity/relationship is recognized."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The natural-language cross-paper question to answer.",
                },
                "filenames": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional list of filenames to restrict the graph lookup to. Omit to search "
                        "the graph for all indexed papers."
                    ),
                },
            },
            "required": ["question"],
        },
    },
}

TOOLS = [SEARCH_PAPERS_TOOL, QUERY_TABLES_TOOL, QUERY_GRAPH_TOOL]

# Only these roles may be replayed from client-supplied history into the OpenAI
# messages list. Anything else (e.g. "system"/"tool"/"developer") could otherwise
# be used to smuggle a spoofed elevated-trust message in right after our own
# system prompt, so it is coerced down to "user" rather than trusted verbatim.
ALLOWED_HISTORY_ROLES = {"user", "assistant"}

def _wrap_untrusted(content: str) -> str:
    return f"<{UNTRUSTED_CONTENT_TAG}>\n{content}\n</{UNTRUSTED_CONTENT_TAG}>"

SYSTEM_PROMPT = agent_system_prompt()

@telemetry.traced("agent.tool.search_papers")
def _search_papers(
    query: str,
    filenames: list[str] | None,
    document_group_id: str | None = None,
    narrowed: bool = False,
) -> tuple[list[dict], list[Citation]]:
    client = get_qdrant_client()
    scope_kwargs = {}
    if document_group_id:
        # Scope retrieval by the caller's Document Group. This also means a
        # `filenames` list the MODEL chose can only ever narrow within that
        # group - it can't reach files outside it.
        scope_kwargs = {"document_group_id": document_group_id, "narrowed": narrowed}
    chunks = hybrid_search(client, settings.qdrant_collection, query, filenames=filenames, **scope_kwargs)
    reranked = rerank(query, chunks)

    # Expanded to each chunk's parent_text, not just its own ~250-token
    # child text (parent/child retrieval, mirrors
    # app.generation.answer_question) - citations stay per-child even when
    # multiple children share a parent and get merged into one tool result.
    citations: list[Citation] = []
    compact: list[dict] = []
    for text, group in expand_to_parent_context(reranked):
        citations.extend(
            Citation(
                filename=c.filename,
                paper_title=c.paper_title,
                page_number=c.page_number,
                chunk_id=c.child_id,
                score=c.score,
                language=c.language,
            )
            for c in group
        )
        best = max(group, key=lambda c: c.score)
        compact.append({"text": text, "filename": best.filename, "page_number": best.page_number, "score": best.score})
    return compact, citations

@telemetry.traced("agent.tool.query_tables")
def _query_tables(question: str, filenames: list[str] | None) -> dict | None:
    table_answer = answer_from_tables(question, filenames=filenames)
    if table_answer is None:
        return None
    return {
        "sql": table_answer.sql,
        "columns": table_answer.columns,
        "rows": [list(row) for row in table_answer.rows[:50]],
    }

@telemetry.traced("agent.tool.query_graph")
def _query_graph(question: str, filenames: list[str] | None) -> dict | None:
    graph_answer = query_graph(question, filenames=filenames)
    if graph_answer is None:
        return None
    return {
        "target_entity": graph_answer.target_entity,
        "relation": graph_answer.relation,
        "papers": [
            {"filename": m.filename, "paper_title": m.paper_title, "page_number": m.page_number, "relation": m.relation}
            for m in graph_answer.matches
        ],
    }

@telemetry.traced("agent.plan_step")
def _call_model(client, messages: list[dict]):
    """Tries settings.openai_chat_model, then each of
    settings.openai_chat_model_fallbacks in order, on the same
    transient-error classes app.retry treats as retryable - the same
    same-provider failover chain app.openai_client.chat_completion_with_fallback
    applies to the fixed /ask pipeline, kept as a local loop here (rather
    than calling that shared helper directly) so tests can keep injecting a
    fake client via agent.get_openai_client / agentic_ask's client param."""
    models_to_try = [settings.openai_chat_model, *settings.openai_chat_model_fallbacks]
    last_exc: Exception | None = None
    for idx, model in enumerate(models_to_try):
        start = time.monotonic()
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=TOOLS,
                temperature=0.2,
            )
            OPENAI_CALL_LATENCY.labels(call_type="agentic_planning").observe(time.monotonic() - start)
            # Bypasses app.openai_client._timed_call (see this function's own
            # docstring on why), so drift-logging and cost-tracking - both of
            # which live in _timed_call - have to be replicated here, or the
            # agentic planning call is silently invisible to both checks.
            response_model = getattr(response, "model", None)
            if response_model:
                logger.info(
                    "openai_response_model",
                    extra={"call_type": "agentic_planning", "response_model": response_model},
                )
            check_model_drift("agentic_planning", response_model)
            usage = getattr(response, "usage", None)
            if usage is not None:
                record_cost(
                    "agentic_planning",
                    response_model,
                    getattr(usage, "prompt_tokens", 0) or 0,
                    getattr(usage, "completion_tokens", 0) or 0,
                )
            if idx > 0:
                logger.warning(
                    "openai_model_fallback_used",
                    extra={"call_type": "agentic_planning", "fallback_model": model, "primary_model": settings.openai_chat_model},
                )
                MODEL_FALLBACK_USED.labels(call_type="agentic_planning", fallback_model=model).inc()
            return response
        except OPENAI_TRANSIENT_ERRORS as exc:
            OPENAI_CALL_ERRORS.labels(call_type="agentic_planning").inc()
            OPENAI_CALL_LATENCY.labels(call_type="agentic_planning").observe(time.monotonic() - start)
            last_exc = exc
            continue
        except Exception:
            OPENAI_CALL_ERRORS.labels(call_type="agentic_planning").inc()
            OPENAI_CALL_LATENCY.labels(call_type="agentic_planning").observe(time.monotonic() - start)
            raise
    raise last_exc

def _judge_agentic_answer(answer: str, context_blocks: list[str]) -> str | None:
    """Same LLM-as-judge check app.generation.answer_question applies to
    the fixed /ask pipeline, applied here to /ask/agentic's final answer.
    Unlike /ask/stream, the agentic loop's final answer is produced
    synchronously and returned in one piece (no tokens have been sent to a
    caller yet), so - like /ask - an unfaithful verdict can genuinely
    withhold the answer rather than just flag it after the fact."""
    if not context_blocks:
        return None
    try:
        judgment = judge_faithfulness(answer, context_blocks)
    except Exception:
        logger.exception("agentic_faithfulness_judge_call_failed")
        return None
    verdict = judgment.get("faithful")
    FAITHFULNESS_JUDGMENTS.labels(verdict=verdict or "unknown").inc()
    if verdict == "no":
        logger.warning("agentic_answer_failed_faithfulness_check", extra={"explanation": judgment.get("explanation", "")})
    return verdict

def agentic_ask(
    question: str,
    history: list[dict] | None = None,
    filenames: list[str] | None = None,
    max_iterations: int = 4,
    document_group_id: str | None = None,
    filenames_narrowed: bool = False,
) -> dict:
    client = get_openai_client()
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history or []:
        role = turn["role"] if turn.get("role") in ALLOWED_HISTORY_ROLES else "user"
        messages.append({"role": role, "content": turn["content"]})
    messages.append({"role": "user", "content": question})

    citations_by_chunk_id: dict[str, Citation] = {}
    tool_calls_made: list[str] = []
    context_blocks_for_judge: list[str] = []
    # Tool failures are surfaced to the caller (and the model), not just logged.
    tool_errors: list[str] = []

    for iteration in range(1, max_iterations + 1):
        # One question can fan out into several model calls; re-check the budget
        # between steps so it cannot overshoot the limit by a whole run.
        if iteration > 1:
            exceeded = budget_exhausted_now()
            if exceeded is not None:
                logger.warning("agentic_ask_stopped_budget", extra={"scope": exceeded.scope, "iteration": iteration})
                return {
                    "answer": exceeded.message,
                    "citations": list(citations_by_chunk_id.values()),
                    "iterations": iteration - 1,
                    "tool_calls_made": tool_calls_made,
                    "faithfulness": None,
                    "tool_errors": tool_errors,
                }
        response = _call_model(client, messages)
        message = response.choices[0].message
        tool_calls = getattr(message, "tool_calls", None)

        if not tool_calls:
            answer = message.content or ""
            faithfulness = None
            if tool_errors and not context_blocks_for_judge:
                # Every tool that ran failed, so whatever the model wrote is
                # not grounded in anything. Don't pass it off as an answer.
                answer = TOOLS_FAILED_MESSAGE
            elif settings.enable_faithfulness_judge:
                faithfulness = _judge_agentic_answer(answer, context_blocks_for_judge)
                if faithfulness == "no":
                    answer = FAITHFULNESS_CHECK_FAILED_MESSAGE

            logger.info(
                "agentic_ask_completed",
                extra={"iterations": iteration, "tool_calls_made": tool_calls_made, "faithfulness": faithfulness},
            )
            return {
                "answer": answer,
                "citations": list(citations_by_chunk_id.values()),
                "iterations": iteration,
                "tool_calls_made": tool_calls_made,
                "faithfulness": faithfulness,
                "tool_errors": tool_errors,
            }

        messages.append(
            {
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in tool_calls
                ],
            }
        )

        for tool_call in tool_calls:
            name = tool_call.function.name
            tool_calls_made.append(name)
            try:
                args = json.loads(tool_call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = None
            if not isinstance(args, dict):
                logger.warning("agentic_tool_call_arguments_invalid", extra={"tool_name": name})
                err = f"{name} called with invalid arguments"
                tool_errors.append(err)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": _wrap_untrusted(json.dumps({"error": err})),
                    }
                )
                continue

            requested_filenames = args.get("filenames") or filenames

            if name == "search_papers":
                try:
                    compact, new_citations = _search_papers(
                        args.get("query", ""),
                        requested_filenames,
                        document_group_id=document_group_id,
                        narrowed=bool(args.get("filenames")) or filenames_narrowed,
                    )
                    for citation in new_citations:
                        citations_by_chunk_id[citation.chunk_id] = citation
                    context_blocks_for_judge.extend(item["text"] for item in compact)
                    result_payload = compact
                except Exception as exc:
                    logger.exception("agentic_search_papers_tool_failed")
                    err = f"search_papers failed ({type(exc).__name__})"
                    tool_errors.append(err)
                    result_payload = {"error": err}
            elif name == "query_tables":
                try:
                    result_payload = _query_tables(args.get("question", ""), requested_filenames)
                    if result_payload is not None:
                        context_blocks_for_judge.append(
                            f"Structured table query result. Columns: {result_payload['columns']}. "
                            f"Rows: {result_payload['rows']}"
                        )
                except Exception as exc:
                    logger.exception("agentic_query_tables_tool_failed")
                    err = f"query_tables failed ({type(exc).__name__})"
                    tool_errors.append(err)
                    result_payload = {"error": err}
            elif name == "query_graph":
                try:
                    result_payload = _query_graph(args.get("question", ""), requested_filenames)
                    if result_payload is not None:
                        context_blocks_for_judge.append(
                            f"Knowledge-graph query result: papers related to "
                            f"'{result_payload['target_entity']}' via '{result_payload['relation']}': "
                            f"{result_payload['papers']}"
                        )
                except Exception as exc:
                    logger.exception("agentic_query_graph_tool_failed")
                    err = f"query_graph failed ({type(exc).__name__})"
                    tool_errors.append(err)
                    result_payload = {"error": err}
            else:
                logger.warning("agentic_unknown_tool_requested", extra={"tool_name": name})
                err = f"unknown tool: {name}"
                tool_errors.append(err)
                result_payload = {"error": err}

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": _wrap_untrusted(json.dumps(result_payload)),
                }
            )

    logger.warning(
        "agentic_ask_max_iterations_reached",
        extra={"max_iterations": max_iterations, "tool_calls_made": tool_calls_made},
    )
    return {
        "answer": UNABLE_TO_COMPLETE_TEMPLATE.format(n=max_iterations),
        "citations": list(citations_by_chunk_id.values()),
        "iterations": max_iterations,
        "tool_calls_made": tool_calls_made,
        "faithfulness": None,
        "tool_errors": tool_errors,
    }
