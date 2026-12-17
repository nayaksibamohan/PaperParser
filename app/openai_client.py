"""All OpenAI calls used by the pipeline, centralized so retry policy,
model-fallback, concurrency limits, batching, and latency metrics are
applied consistently instead of being duplicated (or missing) at each call
site.

Prompt text itself lives in app.prompts (the "prompt catalog") - this module
renders those templates against runtime values and does the actual API
call/retry/fallback/validation plumbing around them.
"""

import base64
import contextvars
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Literal

from openai import OpenAI
from pydantic import BaseModel, ValidationError
from PIL import Image

from app.config import settings
from app.cost_tracking import record_cost
from app.finetune_data import log_training_example
from app import telemetry
from app.logging_config import get_logger
from app.metrics import (
    MODEL_FALLBACK_USED,
    MODEL_VERSION_DRIFT,
    OPENAI_CALL_ERRORS,
    OPENAI_CALL_LATENCY,
    OPENAI_PROMPT_CACHED_TOKENS,
    OPENAI_PROMPT_TOKENS,
    STREAM_TIME_TO_FIRST_TOKEN,
)
from app.prompts import (
    AGENT_SYSTEM_PROMPT,
    CONTEXTUAL_BLURB,
    ENTITY_EXTRACTION,
    GRAPH_QUERY_PARSE,
    GROUNDED_ANSWER,
    GROUNDED_ANSWER_STREAM,
    PROMPT_INJECTION_DEFENSE_INSTRUCTION,
    QUERY_REWRITE,
    RELATION_EXTRACTION,
    SCHEMA_RETRY_INSTRUCTION,
    TEXT_TO_SQL,
    TEXT_TO_SQL_REPAIR,
    UNTRUSTED_CONTENT_TAG,
    VISION_DESCRIPTION,
    VISION_INJECTION_DEFENSE_INSTRUCTION,
    wrap_untrusted,
)
from app.retry import OPENAI_TRANSIENT_ERRORS, openai_retry

logger = get_logger(__name__)

# Re-exported for backward compatibility: several modules/tests import these
# names from app.openai_client rather than app.prompts, since this is where
# they historically lived before the prompt catalog was extracted.
_wrap_untrusted = wrap_untrusted


class ExtractedEntities(BaseModel):
    tools: list[str] = []
    technologies: list[str] = []
    strategies: list[str] = []


# Kept in sync by hand with app.prompts.RELATION_EXTRACTION/GRAPH_QUERY_PARSE's
# own hardcoded lists (same convention as this file's other prompt/schema
# pairs, e.g. TEXT_TO_SQL's SELECT-only constraint) - a closed vocabulary,
# unlike ExtractedEntities' freeform tools/technologies/strategies, since
# app.knowledge_graph.query_graph filters on this column exactly.
GraphRelation = Literal["uses", "evaluates_on", "compares_to", "extends", "outperforms", "cites"]
GraphEntityType = Literal["method", "dataset", "tool", "model", "metric", "paper"]


class ExtractedRelation(BaseModel):
    relation: GraphRelation
    target_entity: str
    target_entity_type: GraphEntityType


class ExtractedRelations(BaseModel):
    relations: list[ExtractedRelation] = []


class GraphQueryParse(BaseModel):
    target_entity: str = ""
    relation: GraphRelation | None = None


class GroundedAnswer(BaseModel):
    reasoning: str = ""
    answer: str
    used_blocks: list[int] = []


# Shown to the user when generate_grounded_answer can't produce a real answer.
# Two distinct messages because the advice differs: rephrasing helps with a
# malformed model reply, but not with the model service being down. Both are
# also excluded from the response cache (see app.routers.query) so one bad
# moment isn't served back for the next hour.
GENERATION_SCHEMA_FAILED_MESSAGE = (
    "I was unable to generate a well-formed answer from the retrieved context. Please try rephrasing your question."
)
GENERATION_SERVICE_ERROR_MESSAGE = (
    "I couldn't generate an answer because the language-model service returned an error. "
    "Please try again in a moment."
)


@lru_cache(maxsize=1)
def get_openai_client() -> OpenAI:
    if settings.stub_externals:
        # Load-test mode (app.stubs): simulated latency, canned answers.
        from app.http_metrics import STUB_EXTERNALS_ENABLED
        from app.stubs import StubOpenAI

        STUB_EXTERNALS_ENABLED.set(1)
        logger.warning("stub_externals_enabled_openai_calls_are_simulated")
        return StubOpenAI()
    return OpenAI(api_key=settings.openai_api_key, timeout=settings.openai_request_timeout_s)


def _record_prompt_cache_usage(call_type: str, result) -> None:
    """Reads response.usage.prompt_tokens_details.cached_tokens (present on
    chat completion responses when OpenAI's automatic prompt caching
    served part of the prompt from cache) and records it as a metric. The
    fixed-instruction-first, variable-content-last shape of every prompt in
    app.prompts is already cache-friendly by construction; this is what
    makes it possible to see whether that's actually paying off, rather than
    just assuming it. Silently no-ops for response types without usage/
    prompt_tokens_details (e.g. embeddings, or older API versions)."""
    usage = getattr(result, "usage", None)
    if usage is None:
        return
    prompt_tokens = getattr(usage, "prompt_tokens", None)
    details = getattr(usage, "prompt_tokens_details", None)
    cached_tokens = getattr(details, "cached_tokens", None) if details is not None else None
    if prompt_tokens is None or cached_tokens is None:
        return
    OPENAI_PROMPT_TOKENS.labels(call_type=call_type).inc(prompt_tokens)
    OPENAI_PROMPT_CACHED_TOKENS.labels(call_type=call_type).inc(cached_tokens)


def _record_call_cost(call_type: str, model: str, result) -> None:
    """Cost SLOs: reads response.usage (present on both chat completion
    and embeddings responses) and records the approximate USD cost via
    app.cost_tracking. Silently no-ops if usage is absent (e.g. some error
    responses) rather than raising - cost tracking must never break a real
    call."""
    usage = getattr(result, "usage", None)
    if usage is None:
        return
    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
    completion_tokens = getattr(usage, "completion_tokens", 0) or 0
    record_cost(call_type, model, prompt_tokens, completion_tokens)


def check_model_drift(call_type: str, response_model: str) -> None:
    """Model drift detection, the alertable half: logging response.model
    (below) makes drift *detectable after the fact* by a human reading logs,
    but doesn't compare against anything or raise its severity. If
    settings.expected_openai_model_version is configured, a mismatch is
    logged at WARNING (not INFO) and counted in MODEL_VERSION_DRIFT, so it
    can actually be alerted on instead of only ever being discoverable by
    someone thinking to look.

    Shared by app.openai_client._timed_call, app.openai_client's streaming
    _emit, and app.agent._call_model (which bypasses _timed_call - see its
    own docstring - and would otherwise silently skip this check)."""
    expected = settings.expected_openai_model_version
    if not expected or response_model == expected:
        return
    logger.warning(
        "model_version_drift_detected",
        extra={"call_type": call_type, "response_model": response_model, "expected_model_version": expected},
    )
    MODEL_VERSION_DRIFT.labels(call_type=call_type, response_model=response_model).inc()


def _timed_call(call_type: str, fn, *args, **kwargs):
    """One span per model call, named after what the call is for
    ("openai.generation", "openai.faithfulness_judge", ...) rather than the
    HTTP request underneath it."""
    with telemetry.span(
        f"openai.{call_type}",
        kind="client",
        **{
            "gen_ai.system": "openai",
            "gen_ai.operation.name": call_type,
            "gen_ai.request.model": kwargs.get("model"),
        },
    ):
        return _timed_call_untraced(call_type, fn, *args, **kwargs)


def _timed_call_untraced(call_type: str, fn, *args, **kwargs):
    start = time.monotonic()
    try:
        result = fn(*args, **kwargs)
        OPENAI_CALL_LATENCY.labels(call_type=call_type).observe(time.monotonic() - start)
        telemetry.annotate_llm_result(result)
        response_model = getattr(result, "model", None)
        if response_model:
            # A stable requested model name (e.g. "gpt-4o-mini") can silently
            # resolve to a different underlying version behind the scenes;
            # that kind of silent swap can measurably regress answer
            # quality. Logging the actual response.model makes such drift
            # detectable after the fact instead of invisible.
            logger.info(
                "openai_response_model",
                extra={"call_type": call_type, "response_model": response_model},
            )
            check_model_drift(call_type, response_model)
            _record_call_cost(call_type, response_model, result)
            _record_prompt_cache_usage(call_type, result)
        return result
    except Exception:
        OPENAI_CALL_ERRORS.labels(call_type=call_type).inc()
        OPENAI_CALL_LATENCY.labels(call_type=call_type).observe(time.monotonic() - start)
        raise


@openai_retry()
def _create_chat_completion(call_type: str, model: str, **kwargs):
    client = get_openai_client()
    return _timed_call(call_type, client.chat.completions.create, model=model, **kwargs)


def chat_completion_with_fallback(call_type: str, **kwargs):
    """Tries settings.openai_chat_model first (with its own full
    app.retry.openai_retry backoff budget), then each model in
    settings.openai_chat_model_fallbacks in order, only on the same
    transient-error classes app.retry already treats as retryable. This is a
    same-provider failover chain (the core job of a model gateway),
    not a multi-provider gateway - see app.config.settings' documented
    rationale for why a second SDK/provider integration was out of scope.
    """
    models_to_try = [settings.openai_chat_model, *settings.openai_chat_model_fallbacks]
    last_exc = None
    for idx, model in enumerate(models_to_try):
        try:
            response = _create_chat_completion(call_type, model, **kwargs)
            if idx > 0:
                logger.warning(
                    "openai_model_fallback_used",
                    extra={"call_type": call_type, "fallback_model": model, "primary_model": settings.openai_chat_model},
                )
                MODEL_FALLBACK_USED.labels(call_type=call_type, fallback_model=model).inc()
            return response
        except OPENAI_TRANSIENT_ERRORS as exc:
            last_exc = exc
            continue
    raise last_exc


def run_concurrently(fn, items: list, max_workers: int | None = None) -> list:
    """Runs fn(item) over items on a bounded thread pool, preserving order.

    OpenAI calls (vision/entity-extraction/contextual-blurb) are network
    bound, so a modest thread pool cuts per-paper ingestion latency roughly
    linearly with worker count without needing async everywhere.

    Each task runs inside its own copy of the CALLING thread's contextvars
    Context (one copy per item, not one shared between them - a single
    Context object raises RuntimeError("already entered") if two threads
    genuinely overlap inside Context.run() at once, which real network-bound
    calls like these do) rather than the fresh, empty context a
    ThreadPoolExecutor thread otherwise starts with. Without this,
    app.trace_context's trace_id_var (bound by worker.py's bind_trace_id
    around the whole per-document ingestion call) would silently read back
    as unset inside every pool thread, leaving every log line these calls
    emit with no trace_id.
    """
    workers = max_workers or settings.max_concurrent_openai_calls
    if not items:
        return []
    contexts = [contextvars.copy_context() for _ in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda ctx_item: ctx_item[0].run(fn, ctx_item[1]), zip(contexts, items)))


# Native output sizes of OpenAI's embedding models. The API's `dimensions`
# parameter (text-embedding-3-* only) is sent only when an index version
# wants something other than the model's native size.
_NATIVE_EMBEDDING_DIMS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


def embedding_dimensions_param(model: str, dim: int | None) -> int | None:
    """The `dimensions` argument to pass for `model` producing `dim`-wide
    vectors, or None when the model's native size already is `dim` (or the
    model doesn't support shortening)."""
    if dim is None or not model.startswith("text-embedding-3"):
        return None
    return None if _NATIVE_EMBEDDING_DIMS.get(model) == dim else dim


@openai_retry()
def _create_embeddings_batch(texts: list[str], model: str | None = None, dimensions: int | None = None) -> list[list[float]]:
    client = get_openai_client()
    kwargs = {"model": model or settings.openai_embedding_model, "input": texts}
    if dimensions is not None:
        kwargs["dimensions"] = dimensions
    response = _timed_call("embedding", client.embeddings.create, **kwargs)
    return [item.embedding for item in response.data]


def batch_embed_texts(texts: list[str], model: str | None = None, dimensions: int | None = None) -> list[list[float]]:
    """Embeds a list of chunk texts using batched OpenAI calls.

    The original implementation issued one embeddings.create call per chunk;
    batching cuts request count (and therefore both latency and per-request
    overhead cost) by up to `openai_embedding_batch_size`x.

    `model`/`dimensions` default to the configured embedding model. They are
    passed explicitly when working against a specific index version (a query
    must be embedded with the model that built the index it searches).
    """
    if not texts:
        return []
    batch_size = settings.openai_embedding_batch_size
    embeddings = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        if model is None and dimensions is None:
            embeddings.extend(_create_embeddings_batch(batch))
        else:
            embeddings.extend(_create_embeddings_batch(batch, model=model, dimensions=dimensions))
    return embeddings


def describe_image_with_vision(pil_image: Image.Image, image_name: str) -> str:
    """Converts a PIL image to base64 and asks a vision model for a detailed
    textual description so charts/diagrams/tables become searchable text."""
    logger.info("describing_image", extra={"image_name": image_name})

    buffered = io.BytesIO()
    img_format = pil_image.format if pil_image.format else "PNG"
    pil_image.save(buffered, format=img_format)
    base64_image = base64.b64encode(buffered.getvalue()).decode("utf-8")
    mime_type = f"image/{img_format.lower()}"

    prompt = VISION_DESCRIPTION.render(defense=VISION_INJECTION_DEFENSE_INSTRUCTION)
    try:
        response = chat_completion_with_fallback(
            "vision",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{base64_image}"}},
                    ],
                }
            ],
            max_completion_tokens=1000,
            # Precise transcription of axis labels/numeric data points is a
            # factual-extraction task like the others below, not a creative
            # one - pinned to 0 for the same reason entity extraction is.
            temperature=0,
        )
        return response.choices[0].message.content
    except OPENAI_TRANSIENT_ERRORS:
        logger.exception("vision_description_failed_after_retries_and_fallback", extra={"image_name": image_name})
        return "[Error extracting details from image file]"
    except Exception:
        logger.exception("vision_description_failed", extra={"image_name": image_name})
        return "[Error extracting details from image file]"


def extract_technical_entities(text: str) -> dict:
    """Extracts tools/technologies/strategies mentioned in a chunk, used as
    filterable payload metadata in Qdrant."""
    prompt = ENTITY_EXTRACTION.render(defense=PROMPT_INJECTION_DEFENSE_INSTRUCTION)
    default = {"tools": [], "technologies": [], "strategies": []}
    messages = [{"role": "user", "content": f"{prompt}\n\nContent:\n{wrap_untrusted(text)}"}]
    for attempt in (1, 2):
        try:
            response = chat_completion_with_fallback(
                "entity_extraction",
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0,
            )
            raw = response.choices[0].message.content
            validated = ExtractedEntities.model_validate(json.loads(raw))
            result = validated.model_dump()
            log_training_example("entity_extraction", text, json.dumps(result))
            return result
        except (json.JSONDecodeError, ValidationError) as exc:
            logger.warning(
                "entity_extraction_schema_invalid", extra={"attempt": attempt, "error": str(exc)}
            )
            if attempt == 1:
                messages.append({"role": "user", "content": SCHEMA_RETRY_INSTRUCTION})
                continue
        except OPENAI_TRANSIENT_ERRORS:
            # All retries (per model) and all fallback models have already
            # been exhausted by chat_completion_with_fallback by the time
            # this is raised - nothing left to retry, so fall through to the
            # safe default rather than looping again ourselves.
            logger.exception("entity_extraction_failed_after_retries_and_fallback")
            return default
        except Exception:
            logger.exception("entity_extraction_failed")
            return default
    return default


def extract_relations_from_chunk(text: str) -> list[dict]:
    """Extracts (relation, target_entity) pairs from a parent chunk for the
    knowledge-graph layer (app.knowledge_graph) - the paper itself is always
    the implicit subject. Same structured-output pattern as
    extract_technical_entities (JSON mode, Pydantic validation, one retry on
    a schema-invalid response, safe empty-list default on exhausted
    retries/fallback), applied per-parent-chunk rather than per-child-chunk
    to keep ingestion LLM-call volume from doubling.
    """
    prompt = RELATION_EXTRACTION.render(defense=PROMPT_INJECTION_DEFENSE_INSTRUCTION, chunk=wrap_untrusted(text))
    messages = [{"role": "user", "content": prompt}]
    for attempt in (1, 2):
        try:
            response = chat_completion_with_fallback(
                "relation_extraction",
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0,
            )
            raw = response.choices[0].message.content
            validated = ExtractedRelations.model_validate(json.loads(raw))
            result = [r.model_dump() for r in validated.relations]
            log_training_example("relation_extraction", text, json.dumps(result))
            return result
        except (json.JSONDecodeError, ValidationError) as exc:
            logger.warning(
                "relation_extraction_schema_invalid", extra={"attempt": attempt, "error": str(exc)}
            )
            if attempt == 1:
                messages.append({"role": "user", "content": SCHEMA_RETRY_INSTRUCTION})
                continue
        except OPENAI_TRANSIENT_ERRORS:
            logger.exception("relation_extraction_failed_after_retries_and_fallback")
            return []
        except Exception:
            logger.exception("relation_extraction_failed")
            return []
    return []


def parse_graph_query(question: str) -> dict:
    """Parses a natural-language cross-paper question into the fixed
    {target_entity, relation} shape app.knowledge_graph.query_graph filters
    on - the graph-layer analog of generate_sql_for_question, but the output
    shape is fixed rather than arbitrary SQL, so there's no repair-and-retry
    loop: an invalid/empty response just means "no match", same as
    text-to-SQL's NOT_APPLICABLE sentinel.
    """
    prompt = GRAPH_QUERY_PARSE.render(defense=PROMPT_INJECTION_DEFENSE_INSTRUCTION, question=question)
    default = {"target_entity": "", "relation": None}
    try:
        response = chat_completion_with_fallback(
            "graph_query_parse",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0,
        )
        raw = response.choices[0].message.content
        validated = GraphQueryParse.model_validate(json.loads(raw))
        return validated.model_dump()
    except (json.JSONDecodeError, ValidationError) as exc:
        logger.warning("graph_query_parse_invalid", extra={"error": str(exc)})
        return default
    except OPENAI_TRANSIENT_ERRORS:
        logger.exception("graph_query_parse_failed_after_retries_and_fallback")
        return default
    except Exception:
        logger.exception("graph_query_parse_failed")
        return default


def generate_contextual_blurb(document_excerpt: str, chunk_text: str) -> str:
    """Anthropic-style "contextual retrieval": generates a short (50-100
    token) blurb situating an isolated chunk within the wider document, so
    the chunk remains meaningful after embedding on its own."""
    prompt = CONTEXTUAL_BLURB.render(
        defense=PROMPT_INJECTION_DEFENSE_INSTRUCTION,
        document=wrap_untrusted(document_excerpt),
        chunk=wrap_untrusted(chunk_text),
    )
    try:
        response = chat_completion_with_fallback(
            "contextual_blurb",
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=150,
            temperature=0.2,
        )
        return response.choices[0].message.content.strip()
    except Exception:
        logger.exception("contextual_blurb_failed")
        return ""


def rewrite_query(history: list[dict], latest_question: str) -> str:
    """Rewrites a follow-up question into a self-contained query using prior
    conversation turns, so retrieval doesn't run on an ambiguous fragment
    like "How about Emily Doe?".

    Conversation history can itself contain paper-derived content (a prior
    assistant turn quoting/citing a paper), so it's wrapped as untrusted
    content just like any other paper-derived text fed into a prompt.
    """
    if not history:
        return latest_question
    convo = "\n".join(f"{turn['role']}: {turn['content']}" for turn in history)
    prompt = QUERY_REWRITE.render(
        defense=PROMPT_INJECTION_DEFENSE_INSTRUCTION,
        conversation=wrap_untrusted(convo),
        latest_question=latest_question,
    )
    try:
        response = chat_completion_with_fallback(
            "query_rewrite",
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=200,
            temperature=0,
        )
        rewritten = response.choices[0].message.content.strip()
        return rewritten or latest_question
    except Exception:
        logger.exception("query_rewrite_failed")
        return latest_question


def generate_grounded_answer(question: str, context_blocks: list[str]) -> dict:
    """Generates the final answer strictly from the supplied context, asking
    the model to reason step by step about which blocks are relevant before
    answering (chain-of-thought) and to say so explicitly when the
    context is insufficient instead of hallucinating - this is the
    "generation" half of RAG, which the original pipeline never
    implemented."""
    numbered_context = "\n\n".join(f"[{i + 1}] {block}" for i, block in enumerate(context_blocks))
    prompt = GROUNDED_ANSWER.render(
        defense=PROMPT_INJECTION_DEFENSE_INSTRUCTION,
        context=wrap_untrusted(numbered_context),
        question=question,
    )
    # "error" marks a result as a failure rather than a real answer, so callers
    # (app.generation.answer_question) don't attach citations to it, run the
    # faithfulness judge on an error message, or cache it.
    messages = [{"role": "user", "content": prompt}]
    for attempt in (1, 2):
        try:
            response = chat_completion_with_fallback(
                "generation",
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.2,
            )
        except Exception as exc:
            # chat_completion_with_fallback has already spent its own retry
            # budget on every configured model for transient errors, and a
            # non-transient one (bad request, auth, ...) would just repeat -
            # so retrying here would only double the wait. This used to be
            # swallowed with no log at all, which made an outage or a bad
            # API key look identical to "the model gave a bad answer".
            logger.exception(
                "grounded_answer_generation_call_failed",
                extra={"attempt": attempt, "error_type": type(exc).__name__},
            )
            return {
                "reasoning": "",
                "answer": GENERATION_SERVICE_ERROR_MESSAGE,
                "used_blocks": [],
                "error": type(exc).__name__,
            }
        try:
            raw = response.choices[0].message.content
            validated = GroundedAnswer.model_validate(json.loads(raw))
            return validated.model_dump()
        except (json.JSONDecodeError, ValidationError, TypeError, AttributeError, IndexError) as exc:
            logger.warning(
                "grounded_answer_schema_invalid",
                extra={"attempt": attempt, "error_type": type(exc).__name__, "error": str(exc)},
            )
            if attempt == 1:
                messages.append({"role": "user", "content": SCHEMA_RETRY_INSTRUCTION})
                continue
    logger.error("grounded_answer_schema_invalid_after_retry")
    return {
        "reasoning": "",
        "answer": GENERATION_SCHEMA_FAILED_MESSAGE,
        "used_blocks": [],
        "error": "schema_invalid",
    }


def _generate_grounded_answer_stream(question: str, context_blocks: list[str]):
    """streaming counterpart to generate_grounded_answer, used by
    /ask/stream. Plain text, not JSON mode, since SSE deltas need raw text
    chunks as they arrive rather than one JSON blob assembled at the end -
    this is why it can't just reuse generate_grounded_answer's schema-
    validated call directly.

    Gets the same model-fallback chain as every other function in this
    module - the one place the original streaming code hardcoded a single
    model with no retry/fallback at all. Fallback is only attempted before
    any content has reached the caller (by peeking the stream's first chunk
    before committing to a model): once real content has been yielded, a
    later failure can't be safely retried against a different model without
    risking duplicated/garbled output, so it surfaces as a hard error
    instead (handled by api.py's own try/except around the whole generator).
    """
    numbered_context = "\n\n".join(f"[{i + 1}] {block}" for i, block in enumerate(context_blocks))
    prompt = GROUNDED_ANSWER_STREAM.render(
        defense=PROMPT_INJECTION_DEFENSE_INSTRUCTION,
        context=wrap_untrusted(numbered_context),
        question=question,
    )
    messages = [{"role": "user", "content": prompt}]

    models_to_try = [settings.openai_chat_model, *settings.openai_chat_model_fallbacks]
    stream = model = first_chunk = None
    last_exc = None
    for idx, candidate_model in enumerate(models_to_try):
        try:
            candidate_stream = get_openai_client().chat.completions.create(
                model=candidate_model,
                messages=messages,
                temperature=0.2,
                stream=True,
                stream_options={"include_usage": True},
            )
            candidate_first_chunk = next(candidate_stream, None)
        except OPENAI_TRANSIENT_ERRORS as exc:
            last_exc = exc
            continue

        if idx > 0:
            logger.warning(
                "openai_model_fallback_used",
                extra={
                    "call_type": "generation_stream",
                    "fallback_model": candidate_model,
                    "primary_model": settings.openai_chat_model,
                },
            )
            MODEL_FALLBACK_USED.labels(call_type="generation_stream", fallback_model=candidate_model).inc()
        stream, model, first_chunk = candidate_stream, candidate_model, candidate_first_chunk
        break

    if stream is None:
        raise last_exc

    logged_model = False

    def _emit(chunk):
        nonlocal logged_model
        response_model = getattr(chunk, "model", None) or model
        if not logged_model:
            logger.info(
                "openai_response_model",
                extra={"call_type": "generation_stream", "response_model": response_model},
            )
            check_model_drift("generation_stream", response_model)
            logged_model = True
        usage = getattr(chunk, "usage", None)
        if usage is not None:
            record_cost(
                "generation_stream",
                response_model,
                getattr(usage, "prompt_tokens", 0) or 0,
                getattr(usage, "completion_tokens", 0) or 0,
            )
        if not chunk.choices:
            return None
        return chunk.choices[0].delta.content

    if first_chunk is not None:
        delta = _emit(first_chunk)
        if delta:
            yield delta
    for chunk in stream:
        delta = _emit(chunk)
        if delta:
            yield delta


def generate_grounded_answer_stream(question: str, context_blocks: list[str]):
    """Traced/measured wrapper around the streaming generator.

    Uses a *detached* span (see app.telemetry.start_detached_span): Starlette
    runs each next() of a streamed response in a fresh copy of the context, so
    a span made current here could not be reliably detached again. Records the
    time to first token - the pause the user actually perceives - both on the
    span and as a metric."""
    handle = telemetry.start_detached_span(
        "openai.generation_stream",
        kind="client",
        **{"gen_ai.system": "openai", "gen_ai.operation.name": "generation_stream"},
    )
    started = time.monotonic()
    first_token_s = None
    error = None
    try:
        for delta in _generate_grounded_answer_stream(question, context_blocks):
            if first_token_s is None:
                first_token_s = time.monotonic() - started
                STREAM_TIME_TO_FIRST_TOKEN.observe(first_token_s)
            yield delta
    except GeneratorExit:
        raise  # the client went away; not an error
    except Exception as exc:
        error = exc
        raise
    finally:
        telemetry.end_span(handle, error, **{"time_to_first_token_s": first_token_s})


def generate_sql_for_question(question: str, table_schemas: str) -> str:
    """Text-to-SQL: translates a natural-language question into a read-only
    SQL query against the extracted-tables store, or NOT_APPLICABLE if the
    question isn't about tabular data."""
    prompt = TEXT_TO_SQL.render(
        defense=PROMPT_INJECTION_DEFENSE_INSTRUCTION,
        schemas=wrap_untrusted(table_schemas),
        question=question,
    )
    try:
        response = chat_completion_with_fallback(
            "text_to_sql",
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=300,
            temperature=0,
        )
        sql = response.choices[0].message.content.strip().strip("`")
        log_training_example("text_to_sql", f"{table_schemas}\n\n{question}", sql)
        return sql
    except Exception:
        logger.exception("text_to_sql_generation_failed")
        return "NOT_APPLICABLE"


def repair_sql_for_question(question: str, table_schemas: str, previous_sql: str, rejection_reason: str) -> str:
    """Second attempt at text-to-SQL after the first query was rejected by
    app.tables._validate_sql (e.g. used a forbidden keyword or wasn't a bare
    SELECT), feeding the rejection reason back so the model can self-correct
    instead of the question silently returning no table answer at all."""
    prompt = TEXT_TO_SQL_REPAIR.render(
        defense=PROMPT_INJECTION_DEFENSE_INSTRUCTION,
        schemas=wrap_untrusted(table_schemas),
        question=question,
        previous_sql=previous_sql,
        rejection_reason=rejection_reason,
    )
    try:
        response = chat_completion_with_fallback(
            "text_to_sql_repair",
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=300,
            temperature=0,
        )
        sql = response.choices[0].message.content.strip().strip("`")
        log_training_example("text_to_sql", f"{table_schemas}\n\n{question}", sql)
        return sql
    except Exception:
        logger.exception("text_to_sql_repair_failed")
        return "NOT_APPLICABLE"


def agent_system_prompt() -> str:
    return AGENT_SYSTEM_PROMPT.render(defense=PROMPT_INJECTION_DEFENSE_INSTRUCTION, tag=UNTRUSTED_CONTENT_TAG)
