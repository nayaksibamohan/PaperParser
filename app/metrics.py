"""Prometheus metrics for the ingestion worker and the query API.

Exposed so an operator can alert on ingestion failure rate, OpenAI latency/
cost drivers, and query latency in production - none of that was observable
before (the original worker only had print() statements).

SLO_TARGETS / record_goodput turn latency into a hard, per-endpoint
requirement and measure "goodput" against it: a raw latency histogram only tells you the
distribution, not whether requests are meeting a target. Goodput is the
alertable ratio (met/total) built from GOODPUT_REQUESTS' two label values.
The target constants are starting points (see app.config.Settings'
slo_*_target_s fields) - tune them against real traffic.
"""
from prometheus_client import Counter, Histogram, start_http_server

from app.config import settings
from app.logging_config import get_logger

logger = get_logger(__name__)

PAPERS_PROCESSED = Counter(
    "paperparser_papers_processed_total", "Papers processed by the ingestion worker", ["status"]
)
CHUNKS_INDEXED = Counter(
    "paperparser_chunks_indexed_total", "Chunks upserted into the vector store"
)
INGESTION_LATENCY = Histogram(
    "paperparser_ingestion_latency_seconds", "End-to-end latency to ingest one paper"
)
OPENAI_CALL_LATENCY = Histogram(
    "paperparser_openai_call_latency_seconds", "Latency of individual OpenAI calls", ["call_type"]
)
OPENAI_CALL_ERRORS = Counter(
    "paperparser_openai_call_errors_total", "OpenAI calls that failed after retries", ["call_type"]
)
QUERY_LATENCY = Histogram(
    "paperparser_query_latency_seconds", "Latency of a /ask or /search request", ["endpoint"]
)
SQS_MESSAGES_FAILED = Counter(
    "paperparser_sqs_messages_failed_total", "SQS messages that failed processing and were returned to the queue"
)
OPENAI_PROMPT_TOKENS = Counter(
    "paperparser_openai_prompt_tokens_total",
    "Total prompt tokens sent to OpenAI chat completions (denominator for prompt-cache hit rate)",
    ["call_type"],
)
OPENAI_PROMPT_CACHED_TOKENS = Counter(
    "paperparser_openai_prompt_cached_tokens_total",
    "Prompt tokens served from OpenAI's automatic prompt cache - hit rate = this / OPENAI_PROMPT_TOKENS",
    ["call_type"],
)
MODEL_FALLBACK_USED = Counter(
    "paperparser_model_fallback_used_total",
    "Chat completions served by a fallback model after the primary model failed",
    ["call_type", "fallback_model"],
)
FAITHFULNESS_JUDGMENTS = Counter(
    "paperparser_faithfulness_judgments_total",
    "AI-judge faithfulness verdicts for generated answers (LLM-as-judge)",
    ["verdict"],
)
NON_ENGLISH_PAPERS_DETECTED = Counter(
    "paperparser_non_english_papers_detected_total",
    "Papers whose detected language was not English",
    ["language"],
)
GOODPUT_REQUESTS = Counter(
    "paperparser_goodput_requests_total",
    "Requests labeled by whether they completed within their endpoint's SLO target",
    ["endpoint", "met_slo"],
)
OPENAI_COST_USD = Counter(
    "paperparser_openai_cost_usd_total",
    "Approximate USD cost of OpenAI calls (feeds the cost SLOs), computed from token usage against a pricing table",
    ["call_type", "model"],
)
OPENAI_COST_UNKNOWN_MODEL = Counter(
    "paperparser_openai_cost_unknown_model_total",
    "OpenAI calls whose model wasn't found in app.cost_tracking's pricing table, so no cost could be attributed",
    ["model"],
)
COST_GOODPUT_REQUESTS = Counter(
    "paperparser_cost_goodput_requests_total",
    "Requests labeled by whether their total OpenAI cost stayed within the endpoint's cost SLO target",
    ["endpoint", "met_slo"],
)
MODEL_VERSION_DRIFT = Counter(
    "paperparser_model_version_drift_total",
    "OpenAI calls whose response.model didn't match settings.expected_openai_model_version "
    "(model drift detection) - alertable, unlike the always-on openai_response_model log line",
    ["call_type", "response_model"],
)
DOCUMENT_VERSIONS_SUPERSEDED = Counter(
    "paperparser_document_versions_superseded_total",
    "Older document versions retired because a near-duplicate, newer upload landed in the same Document Group",
)
TABLE_QUALITY_FLAGGED = Counter(
    "paperparser_table_quality_flagged_total",
    "Extracted markdown tables flagged as low-confidence (data-quality validation) - "
    "still registered (data isn't dropped), just surfaced for review",
    ["reason"],
)

SLO_TARGETS_SECONDS = {
    "search": settings.slo_search_target_s,
    "ask": settings.slo_ask_target_s,
    "ask_stream": settings.slo_ask_stream_target_s,
    "ask_agentic": settings.slo_ask_agentic_target_s,
}

# /ask/stream is deliberately absent: its cost can't be gated per-request for
# the same reason trace_id propagation needed special handling there (see
# app.cost_tracking's module docstring) - its OpenAI calls still count
# towards OPENAI_COST_USD globally, just not this per-request comparison.
COST_SLO_TARGETS_USD = {
    "search": settings.slo_search_max_cost_usd,
    "ask": settings.slo_ask_max_cost_usd,
    "ask_agentic": settings.slo_ask_agentic_max_cost_usd,
}


def record_goodput(endpoint: str, elapsed_seconds: float) -> None:
    target = SLO_TARGETS_SECONDS.get(endpoint)
    if target is None:
        return
    GOODPUT_REQUESTS.labels(endpoint=endpoint, met_slo=str(elapsed_seconds <= target).lower()).inc()


def record_cost_goodput(endpoint: str, cost_usd: float) -> None:
    target = COST_SLO_TARGETS_USD.get(endpoint)
    if target is None:
        return
    COST_GOODPUT_REQUESTS.labels(endpoint=endpoint, met_slo=str(cost_usd <= target).lower()).inc()


_server_started = False


def start_metrics_server(port: int) -> None:
    global _server_started
    if _server_started:
        return
    start_http_server(port)
    _server_started = True
    logger.info("metrics_server_started", extra={"port": port})
