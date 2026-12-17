"""
Centralized configuration. Every value is read from the environment so the
same code runs unmodified against LocalStack+single-node Qdrant in dev and
real AWS+managed Qdrant in production - only the environment changes.
"""

import os
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

def _bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")

def _int(name: str, default: int) -> int:
    val = os.environ.get(name)
    return int(val) if val else default

def _float(name: str, default: float) -> float:
    val = os.environ.get(name)
    return float(val) if val else default

def _csv(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    val = os.environ.get(name)
    if not val:
        return default
    return tuple(part.strip() for part in val.split(",") if part.strip())

def _secret(name: str, default: str = "") -> str:
    """Reads a secret the way Docker/Kubernetes deliver one: if `<NAME>_FILE`
    is set it names a file holding just the secret (e.g. /run/secrets/jwt), and
    that wins; otherwise the plain `<NAME>` environment variable is used.

    Why prefer the file form: an environment variable is visible in `docker
    inspect`, in /proc/<pid>/environ, and in most crash dumps and debug
    endpoints; a mounted file is not copied into any of those. A named file that
    cannot be read is a hard error rather than a silent fallback to "" - a typo
    in the path must not quietly start the service without its secret."""
    path = os.environ.get(f"{name}_FILE")
    if path:
        try:
            return Path(path).read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise RuntimeError(f"{name}_FILE points to {path!r}, which cannot be read: {exc}") from exc
    return os.environ.get(name, default)

# Environments where convenience defaults (a well-known database password, an
# ephemeral JWT key) are acceptable. Anything else - "staging", "production" -
# is strict: app.security_config refuses to start on a weak or missing secret.
_DEV_ENVS = ("dev", "development", "local", "test")

def _app_env() -> str:
    return os.environ.get("APP_ENV", "dev").strip().lower() or "dev"

@dataclass(frozen=True)
class Settings:
    # --- OpenAI ---
    # Model choice rationale, weighed axis by axis:
    # - data privacy: papers are sent to a third-party API either way (no
    #   self-hosted option was in scope), so this axis doesn't favor either
    #   choice here - it would if PII-bearing papers were ever a requirement.
    # - performance: gpt-4o-mini / text-embedding-3-small are chosen over a
    #   larger/more expensive tier because entity extraction, contextual
    #   blurbs, query rewriting, and text-to-SQL are all narrow, format-driven tasks
    #   with a small, well-specified output space - a frontier model's extra
    #   reasoning capability isn't the bottleneck for them.
    # - functionality: both models expose JSON mode, function/tool calling
    #   (used by app.agent), and are available via the same account/SDK as
    #   the embedding model, avoiding a second provider integration.
    # - cost/latency: mini-tier pricing matters directly here since these
    #   calls run once per chunk during ingestion (extract_technical_entities,
    #   generate_contextual_blurb) - a frontier-tier model would multiply
    #   ingestion cost roughly linearly with paper volume for no accuracy
    #   benefit on these particular subtasks.
    # - control: a single OpenAI-family fallback chain (openai_chat_model /
    #   openai_chat_model_fallbacks) is used rather than a second provider,
    #   trading resilience-to-provider-outage for not taking on a second
    #   SDK/auth/billing integration - a real limitation, not an oversight
    #   (see app.openai_client.chat_completion_with_fallback's docstring).
    openai_api_key: str = field(default_factory=lambda: _secret("OPENAI_API_KEY"))
    openai_embedding_model: str = field(default_factory=lambda: os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))
    openai_embedding_dim: int = field(default_factory=lambda: _int("OPENAI_EMBEDDING_DIM", 1536))
    openai_vision_model: str = field(default_factory=lambda: os.environ.get("OPENAI_VISION_MODEL", "gpt-4o-mini"))
    openai_chat_model: str = field(default_factory=lambda: os.environ.get("OPENAI_CHAT_MODEL", "gpt-4o-mini"))
    # Comma-separated list of model names tried in order if openai_chat_model
    # raises after all retries in app.retry are exhausted (rate limit,
    # connection error, or persistent 5xx) - a same-provider failover chain,
    # not a multi-provider gateway (see rationale above).
    openai_chat_model_fallbacks: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            m.strip() for m in os.environ.get("OPENAI_CHAT_MODEL_FALLBACKS", "gpt-3.5-turbo").split(",") if m.strip()
        )
    )
    openai_embedding_batch_size: int = field(default_factory=lambda: _int("OPENAI_EMBEDDING_BATCH_SIZE", 100))
    openai_max_retries: int = field(default_factory=lambda: _int("OPENAI_MAX_RETRIES", 5))
    openai_request_timeout_s: float = field(default_factory=lambda: _float("OPENAI_REQUEST_TIMEOUT_S", 60.0))
    # Gates app.generation.answer_question's post-generation faithfulness
    # check (app.generation.judge_faithfulness). Doubles LLM calls per
    # answered question (the inherent cost of an LLM judge), so it's
    # a toggle rather than unconditional.
    enable_faithfulness_judge: bool = field(default_factory=lambda: _bool("ENABLE_FAITHFULNESS_JUDGE", True))
    # Model drift detection: if set, every OpenAI chat-completion response's
    # actual response.model is compared against this and a mismatch is
    # logged at WARNING + counted in app.metrics.MODEL_VERSION_DRIFT instead
    # of only ever being logged at INFO with nothing to alert on. Left unset
    # by default since there's no "correct" version to pin to until an
    # operator has actually observed one and decided to pin it.
    expected_openai_model_version: str | None = field(
        default_factory=lambda: os.environ.get("EXPECTED_OPENAI_MODEL_VERSION") or None
    )

    # --- Concurrency ---
    max_concurrent_openai_calls: int = field(default_factory=lambda: _int("MAX_CONCURRENT_OPENAI_CALLS", 5))

    # --- AWS / S3 / SQS ---
    # Leave AWS_ENDPOINT_URL unset (empty) to talk to real AWS instead of LocalStack.
    aws_endpoint_url: str = field(default_factory=lambda: os.environ.get("AWS_ENDPOINT_URL", "http://localhost:4566"))
    aws_region: str = field(default_factory=lambda: os.environ.get("AWS_REGION", "us-east-1"))
    # Only set for LocalStack. In real AWS, leave these unset and rely on the
    # standard boto3 credential chain (IAM role, env vars, profile, etc).
    aws_access_key_id: str | None = field(default_factory=lambda: os.environ.get("AWS_ACCESS_KEY_ID"))
    aws_secret_access_key: str | None = field(default_factory=lambda: _secret("AWS_SECRET_ACCESS_KEY") or None)
    s3_bucket_name: str = field(default_factory=lambda: os.environ.get("S3_BUCKET_NAME", "my-pdf-bucket"))
    sqs_queue_name: str = field(default_factory=lambda: os.environ.get("SQS_QUEUE_NAME", "pdf-processing-queue"))
    sqs_dlq_name: str = field(default_factory=lambda: os.environ.get("SQS_DLQ_NAME", "pdf-processing-dlq"))
    sqs_max_receive_count: int = field(default_factory=lambda: _int("SQS_MAX_RECEIVE_COUNT", 5))
    sqs_wait_time_s: int = field(default_factory=lambda: _int("SQS_WAIT_TIME_S", 20))
    # How long a received message stays hidden from other workers before SQS
    # assumes this worker died and redelivers it. Deliberately SHORT: while a
    # job runs, app.sqs_heartbeat keeps renewing it, so the timeout only
    # decides how fast a CRASHED worker's message is picked up by another.
    sqs_visibility_timeout_s: int = field(default_factory=lambda: _int("SQS_VISIBILITY_TIMEOUT_S", 120))
    # One message at a time by default: a worker finishes a paper before it
    # claims the next, so claimed-but-waiting messages don't sit hidden from
    # idle workers. Larger values still work - every received message gets its
    # own heartbeat from the moment it is received.
    sqs_max_messages: int = field(default_factory=lambda: _int("SQS_MAX_MESSAGES", 1))
    # Heartbeat (app.sqs_heartbeat): renew the lease every INTERVAL seconds,
    # each time extending it to sqs_visibility_timeout_s from now. The interval
    # should be at most a third of the timeout so two renewals can fail before
    # the lease lapses. SQS refuses to keep a message hidden for more than 12 h
    # in total, so the heartbeat stops at MAX_TOTAL (3 h by default).
    sqs_heartbeat_enabled: bool = field(default_factory=lambda: _bool("SQS_HEARTBEAT_ENABLED", True))
    sqs_heartbeat_interval_s: float = field(default_factory=lambda: _float("SQS_HEARTBEAT_INTERVAL_S", 40.0))
    sqs_heartbeat_max_total_s: float = field(default_factory=lambda: _float("SQS_HEARTBEAT_MAX_TOTAL_S", 10800.0))
    # After a failed attempt the message is made visible again after
    # min(base * 2**(receive_count - 1), max) seconds instead of whatever is
    # left of the lease, so a flapping dependency isn't hammered 5 times in a row.
    sqs_retry_backoff_base_s: int = field(default_factory=lambda: _int("SQS_RETRY_BACKOFF_BASE_S", 30))
    sqs_retry_backoff_max_s: int = field(default_factory=lambda: _int("SQS_RETRY_BACKOFF_MAX_S", 600))
    # How often the worker publishes the main-queue / dead-letter-queue depth
    # as gauges (0 disables).
    sqs_depth_metrics_interval_s: float = field(default_factory=lambda: _float("SQS_DEPTH_METRICS_INTERVAL_S", 30.0))

    # --- Cleanup outbox (app.outbox) ---
    # Cross-store cleanup (vectors, S3 object, tables, graph, dedup signature)
    # owed after a delete/supersede is recorded in Postgres in the same
    # transaction as the status change and applied by a background runner.
    outbox_runner_enabled: bool = field(default_factory=lambda: _bool("OUTBOX_RUNNER_ENABLED", True))
    outbox_poll_interval_s: float = field(default_factory=lambda: _float("OUTBOX_POLL_INTERVAL_S", 10.0))
    outbox_batch_size: int = field(default_factory=lambda: _int("OUTBOX_BATCH_SIZE", 20))
    # A claimed entry that is neither finished nor failed within this many
    # seconds (the claimer crashed) becomes claimable again.
    outbox_lease_s: int = field(default_factory=lambda: _int("OUTBOX_LEASE_S", 300))
    outbox_max_attempts: int = field(default_factory=lambda: _int("OUTBOX_MAX_ATTEMPTS", 10))
    outbox_backoff_base_s: int = field(default_factory=lambda: _int("OUTBOX_BACKOFF_BASE_S", 15))
    outbox_backoff_max_s: int = field(default_factory=lambda: _int("OUTBOX_BACKOFF_MAX_S", 900))

    # --- Reconciliation (app.reconcile) ---
    # How often a worker runs the cross-store consistency check (0 disables
    # the automatic run; `python -m app.reconcile` still works).
    reconcile_interval_s: float = field(default_factory=lambda: _float("RECONCILE_INTERVAL_S", 3600.0))
    # Repairs are opt-in: the automatic run only reports.
    reconcile_auto_repair: bool = field(default_factory=lambda: _bool("RECONCILE_AUTO_REPAIR", False))
    # An object found in S3 with no Document row is only reported once it is
    # older than this: a fresh upload legitimately has no row until its S3
    # event has been processed.
    reconcile_grace_s: float = field(default_factory=lambda: _float("RECONCILE_GRACE_S", 3600.0))

    # --- Qdrant ---
    qdrant_url: str = field(default_factory=lambda: os.environ.get("QDRANT_URL", "http://localhost:6333"))
    qdrant_api_key: str = field(default_factory=lambda: _secret("QDRANT_API_KEY"))
    qdrant_collection: str = field(default_factory=lambda: os.environ.get("QDRANT_COLLECTION", "research_papers"))
    qdrant_id_namespace: str = field(default_factory=lambda: os.environ.get("QDRANT_ID_NAMESPACE", "8f14e45f-ceea-467a-8c76-4d3d1a5e9f01"))
    # A newly-embedded paper's points are upserted here first and verified
    # (retrieved back by id) before being promoted to qdrant_collection - see
    # app.qdrant_store.promote_points - so a partial/corrupted write never
    # reaches the collection /ask and /search actually query. Empty means
    # "derive it from the production collection name" (see
    # app.qdrant_store.staging_collection_name) rather than hardcoding a
    # second name here that could drift from qdrant_collection.
    qdrant_staging_collection: str = field(default_factory=lambda: os.environ.get("QDRANT_STAGING_COLLECTION", ""))
    # settings.qdrant_collection is the *alias* the application talks about
    # (app.index_registry resolves it to a versioned physical collection such
    # as research_papers__v2 - see docs/runbooks/reindex.md). The sparse model
    # used to be hard-coded in app.retrieval; it is now a per-index-version
    # property (index_versions.sparse_model), and this is the default a new
    # version starts from.
    qdrant_sparse_model: str = field(default_factory=lambda: os.environ.get("SPARSE_MODEL", "prithivida/Splade_PP_en_v1"))
    # How long a process may reuse its resolution of "which physical
    # collection is live, and which others must also receive writes" before
    # re-checking Qdrant's aliases + the index_versions table. This bounds how
    # long API replicas keep serving from the previous index after a switch
    # (they keep querying the OLD collection with the OLD model - consistent,
    # just not yet new) and how long a worker may miss a newly registered
    # candidate index (the verify step repairs anything missed).
    index_resolution_ttl_s: float = field(default_factory=lambda: _float("INDEX_RESOLUTION_TTL_S", 5.0))
    # Opt-in: build one HNSW graph per document group instead of one global
    # graph (Qdrant's recommended multitenancy layout: m=0 + payload_m).
    # Faster and better-recalling for many small groups - but a search that
    # does NOT filter on document_group_id (e.g. an eval script filtering by
    # filename only) then has no graph and degrades to a full scan, so it is
    # off by default. Only applies to collections created after it is set.
    qdrant_per_tenant_hnsw: bool = field(default_factory=lambda: _bool("QDRANT_PER_TENANT_HNSW", False))
    # --- Reindex (app.reindex) ---
    reindex_batch_size: int = field(default_factory=lambda: _int("REINDEX_BATCH_SIZE", 128))
    # A candidate index passes the retrieval-eval gate if each average metric
    # (precision / recall / MRR) is at least the live index's minus this.
    reindex_eval_tolerance: float = field(default_factory=lambda: _float("REINDEX_EVAL_TOLERANCE", 0.02))

    # --- Chunking ---
    chunk_parent_tokens: int = field(default_factory=lambda: _int("CHUNK_PARENT_TOKENS", 1000))
    chunk_parent_overlap: int = field(default_factory=lambda: _int("CHUNK_PARENT_OVERLAP", 100))
    chunk_child_tokens: int = field(default_factory=lambda: _int("CHUNK_CHILD_TOKENS", 250))
    chunk_child_overlap: int = field(default_factory=lambda: _int("CHUNK_CHILD_OVERLAP", 30))
    contextual_retrieval_enabled: bool = field(default_factory=lambda: _bool("CONTEXTUAL_RETRIEVAL_ENABLED", True))
    # Knowledge-graph enrichment: extracts (relation, target_entity) pairs
    # per parent chunk during ingestion (app.knowledge_graph) for cross-paper
    # questions like "which papers use method X" - one extra LLM call per
    # parent chunk, so a toggle rather than unconditional, matching
    # contextual_retrieval_enabled's own rationale above.
    knowledge_graph_enabled: bool = field(default_factory=lambda: _bool("KNOWLEDGE_GRAPH_ENABLED", True))

    # --- Retrieval / reranking ---
    retrieval_prefetch_limit: int = field(default_factory=lambda: _int("RETRIEVAL_PREFETCH_LIMIT", 20))
    retrieval_final_limit: int = field(default_factory=lambda: _int("RETRIEVAL_FINAL_LIMIT", 10))
    rerank_model: str = field(default_factory=lambda: os.environ.get("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
    rerank_top_k: int = field(default_factory=lambda: _int("RERANK_TOP_K", 5))
    # Dynamic int8 quantization of the cross-encoder's linear layers (a
    # standard inference optimization) - runs the same model, just faster on CPU, since
    # reranking sits in the hot path of every /search and /ask request.
    rerank_quantize: bool = field(default_factory=lambda: _bool("RERANK_QUANTIZE", True))
    # Minimum normalized (0-1) cross-encoder relevance score a chunk must
    # clear to be treated as "actually relevant" rather than just the
    # least-irrelevant thing in the collection. Below this, /ask returns a
    # "not found" answer instead of generating from weak context. 0.75 is a
    # reasonable starting point for ms-marco-MiniLM-style cross-encoders
    # (well-matched pairs cluster near 1.0, mismatched pairs near 0.0) but
    # should be tuned against eval/evaluate_retrieval.py on your own corpus.
    relevance_score_threshold: float = field(default_factory=lambda: _float("RELEVANCE_SCORE_THRESHOLD", 0.75))

    # --- Tables / text-to-SQL ---
    # LLM-generated SQL runs as this Postgres role (SET LOCAL ROLE inside a
    # READ ONLY transaction). It must have NO privileges on any table - the
    # only data the query can see is the typed CTEs app.tables builds from
    # rows the caller is already authorized for. Created by
    # scripts/postgres_paper_stores.sql (run once as a superuser);
    # if it is missing, table queries fail closed (never run as the app role).
    table_sql_sandbox_role: str = field(
        default_factory=lambda: os.environ.get("TABLE_SQL_SANDBOX_ROLE", "paperparser_sql_sandbox")
    )
    table_sql_timeout_ms: int = field(default_factory=lambda: _int("TABLE_SQL_TIMEOUT_MS", 5000))
    table_sql_max_rows: int = field(default_factory=lambda: _int("TABLE_SQL_MAX_ROWS", 500))

    # --- Duplicate detection (app.dedup) ---
    # Near-duplicate threshold on estimated Jaccard similarity of 5-word shingles.
    dedup_similarity_threshold: float = field(default_factory=lambda: _float("DEDUP_SIMILARITY_THRESHOLD", 0.9))

    # --- Eval-set growth (LLM-synthesized Q&A pairs) ---
    # After a successful ingest, worker.py samples a few of the paper's own
    # chunks and asks an LLM to synthesize (question, expected-answer) pairs
    # from them, appending to eval/eval_dataset.json - so the eval set grows
    # automatically as papers are ingested instead of staying a fixed,
    # hand-written seed set.
    auto_synthesize_eval_set: bool = field(default_factory=lambda: _bool("AUTO_SYNTHESIZE_EVAL_SET", True))
    eval_synthesis_samples_per_paper: int = field(default_factory=lambda: _int("EVAL_SYNTHESIS_SAMPLES_PER_PAPER", 3))

    # --- Cost/latency SLOs (goodput) ---
    # A request "meets its SLO" if total latency is under these targets;
    # app.metrics.record_goodput tracks the met/missed ratio per endpoint so
    # it's an alertable ratio, not just an unlabeled histogram. Starting
    # points only - tune against real traffic (see app.metrics docstring).
    slo_search_target_s: float = field(default_factory=lambda: _float("SLO_SEARCH_TARGET_S", 3.0))
    slo_ask_target_s: float = field(default_factory=lambda: _float("SLO_ASK_TARGET_S", 8.0))
    slo_ask_stream_target_s: float = field(default_factory=lambda: _float("SLO_ASK_STREAM_TARGET_S", 8.0))
    slo_ask_agentic_target_s: float = field(default_factory=lambda: _float("SLO_ASK_AGENTIC_TARGET_S", 12.0))
    # Cost half of the SLO definition (app.cost_tracking computes the actual
    # per-request cost from token usage against a pricing table; these are
    # the targets it's compared against). /ask/stream has no cost SLO - see
    # app.cost_tracking's module docstring for why.
    slo_search_max_cost_usd: float = field(default_factory=lambda: _float("SLO_SEARCH_MAX_COST_USD", 0.01))
    slo_ask_max_cost_usd: float = field(default_factory=lambda: _float("SLO_ASK_MAX_COST_USD", 0.02))
    slo_ask_agentic_max_cost_usd: float = field(default_factory=lambda: _float("SLO_ASK_AGENTIC_MAX_COST_USD", 0.05))

    # --- Rate limiting (per-key usage limits) ---
    # 0 disables rate limiting. Applied per API key (or globally, if no
    # PAPERPARSER_API_KEY auth is configured) by app.rate_limit.
    api_rate_limit_per_minute: int = field(default_factory=lambda: _int("API_RATE_LIMIT_PER_MINUTE", 60))

    # --- Shared state (Redis) ---
    # Everything that must be the SAME across API replicas lives here: the
    # response cache, the rate-limit counters and the feedback Q&A store
    # (POST /feedback can land on a different replica than the /ask it rates).
    # Empty = no Redis: each process keeps its own in-memory copy, which is
    # fine for ONE replica and wrong for several (the cache hit rate drops by
    # 1/N and the rate limit becomes N x the configured value) - the API logs a
    # warning at startup in that case.
    # May embed a password (redis://:pw@host), so it can come from REDIS_URL_FILE too.
    redis_url: str = field(default_factory=lambda: _secret("REDIS_URL"))
    # Redis sits in the hot path of every request, so it gets a short leash:
    # a slow Redis must cost a request milliseconds, not seconds.
    redis_socket_timeout_s: float = field(default_factory=lambda: _float("REDIS_SOCKET_TIMEOUT_S", 0.25))
    redis_max_connections: int = field(default_factory=lambda: _int("REDIS_MAX_CONNECTIONS", 50))
    # Circuit breaker: after this many CONSECUTIVE Redis failures the process
    # stops calling Redis for the cooldown, instead of paying the socket
    # timeout on every request while it is down. During the cooldown the cache
    # behaves as a miss and the rate limiter falls back to a per-process count.
    redis_breaker_failures: int = field(default_factory=lambda: _int("REDIS_BREAKER_FAILURES", 3))
    redis_breaker_cooldown_s: float = field(default_factory=lambda: _float("REDIS_BREAKER_COOLDOWN_S", 5.0))
    # Namespace for every key, so several environments can share one Redis.
    redis_key_prefix: str = field(default_factory=lambda: os.environ.get("REDIS_KEY_PREFIX", "pp"))
    # How long a process trusts its copy of the shared cache "epoch" (bumped
    # whenever the live index changes, see app.cache.clear_response_cache).
    # This bounds how long a replica can serve answers from the previous index
    # after another replica noticed the switch.
    cache_epoch_ttl_s: float = field(default_factory=lambda: _float("CACHE_EPOCH_TTL_S", 1.0))

    # --- Concurrency limits (per API process) ---
    # Size of the thread pool that runs the blocking `def` endpoints. Starlette's
    # default is 40; every in-flight /ask holds one thread for its whole
    # LLM-bound life (seconds), so 40 is reached long before the CPU is busy.
    # Raising it is safe ONLY together with the CPU bulkhead below and a DB pool
    # large enough for the threads that touch Postgres. 0 = leave the default.
    api_threadpool_size: int = field(default_factory=lambda: _int("API_THREADPOOL_SIZE", 128))
    # Max threads allowed inside CPU-bound model inference at once (cross-encoder
    # rerank, SPLADE sparse embedding) per process. More threads than cores only
    # adds context switching and makes every request slower. 0 = os.cpu_count().
    cpu_concurrency: int = field(default_factory=lambda: _int("CPU_CONCURRENCY", 0))
    # How long a request may wait for a CPU slot before it is shed with a 503
    # rather than queueing behind everyone (0 = wait forever).
    cpu_bulkhead_timeout_s: float = field(default_factory=lambda: _float("CPU_BULKHEAD_TIMEOUT_S", 20.0))

    # --- Postgres connection pool (per process) ---
    # Total connections the fleet can open = (pool_size + max_overflow) x
    # (API replicas + worker replicas); keep that below Postgres's
    # max_connections (100 by default) or put PgBouncer in front.
    db_pool_size: int = field(default_factory=lambda: _int("DB_POOL_SIZE", 10))
    db_max_overflow: int = field(default_factory=lambda: _int("DB_MAX_OVERFLOW", 10))
    db_pool_timeout_s: float = field(default_factory=lambda: _float("DB_POOL_TIMEOUT_S", 10.0))
    # Recycle connections older than this, so a Postgres/proxy idle-timeout
    # never leaves the pool holding sockets the server already closed.
    db_pool_recycle_s: int = field(default_factory=lambda: _int("DB_POOL_RECYCLE_S", 1800))

    # --- Observability ---
    log_level: str = field(default_factory=lambda: os.environ.get("LOG_LEVEL", "INFO"))
    log_json: bool = field(default_factory=lambda: _bool("LOG_JSON", True))
    metrics_port: int = field(default_factory=lambda: _int("METRICS_PORT", 9100))
    enable_metrics_server: bool = field(default_factory=lambda: _bool("ENABLE_METRICS_SERVER", True))

    # --- Tracing (app.telemetry) ---
    # Off unless asked for: with no collector reachable, exporting only logs
    # warnings. docker-compose.yml turns it on and points it at Tempo.
    otel_enabled: bool = field(default_factory=lambda: _bool("OTEL_ENABLED", False))
    otel_service_name: str = field(default_factory=lambda: os.environ.get("OTEL_SERVICE_NAME", "paperparser"))
    # Base URL of an OTLP/HTTP receiver ("/v1/traces" is appended).
    otel_exporter_endpoint: str = field(
        default_factory=lambda: os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
    )
    # Fraction of *new* traces kept (a trace that continues an already-sampled
    # upload is always kept). 1.0 is right for a small system; lower it under
    # real traffic.
    otel_sample_ratio: float = field(default_factory=lambda: _float("OTEL_SAMPLE_RATIO", 1.0))

    # --- Load-test stand-in for OpenAI (app.stubs) ---
    # Replaces every OpenAI call with a simulated one so a load test measures
    # this service, not the model provider (and costs nothing). NEVER set this
    # in production: answers are canned.
    stub_externals: bool = field(default_factory=lambda: _bool("STUB_EXTERNALS", False))
    stub_chat_latency_ms: float = field(default_factory=lambda: _float("STUB_CHAT_LATENCY_MS", 1200.0))
    stub_embedding_latency_ms: float = field(default_factory=lambda: _float("STUB_EMBEDDING_LATENCY_MS", 80.0))
    stub_stream_ttft_ms: float = field(default_factory=lambda: _float("STUB_STREAM_TTFT_MS", 400.0))
    stub_stream_token_ms: float = field(default_factory=lambda: _float("STUB_STREAM_TOKEN_MS", 15.0))
    stub_latency_jitter: float = field(default_factory=lambda: _float("STUB_LATENCY_JITTER", 0.3))
    stub_answer_tokens: int = field(default_factory=lambda: _int("STUB_ANSWER_TOKENS", 80))

    # --- API ---
    api_host: str = field(default_factory=lambda: os.environ.get("API_HOST", "0.0.0.0"))
    api_port: int = field(default_factory=lambda: _int("API_PORT", 8000))
    api_key: str | None = field(default_factory=lambda: _secret("PAPERPARSER_API_KEY") or None)
    # Origin the React frontend dev server runs on (vite default) - only
    # matters for local development, since in production the built frontend
    # is served by this same FastAPI app (same origin, no CORS needed).
    frontend_origin: str = field(default_factory=lambda: os.environ.get("FRONTEND_ORIGIN", "http://localhost:5173"))

    # --- Auth / persistence (users, documents, query sessions, per-call cost -
    # the new UI module's backing store) ---
    # PostgreSQL connection details. The defaults below are placeholders for
    # a not-yet-configured Postgres instance on this same machine (see
    # scripts/postgres_schema.sql for the DDL to run against it once it
    # exists) - override via the environment with real values for any other
    # deployment.
    postgres_host: str = field(default_factory=lambda: os.environ.get("POSTGRES_HOST", "localhost"))
    postgres_port: int = field(default_factory=lambda: _int("POSTGRES_PORT", 5432))
    postgres_db: str = field(default_factory=lambda: os.environ.get("POSTGRES_DB", "paperparser"))
    postgres_user: str = field(default_factory=lambda: os.environ.get("POSTGRES_USER", "paperparser_app"))
    # The well-known "changeme" fallback exists ONLY so a fresh local checkout
    # still connects; in any non-dev APP_ENV the default is empty and
    # app.security_config.validate_secrets() refuses to start without a real one.
    postgres_password: str = field(
        default_factory=lambda: _secret("POSTGRES_PASSWORD", "changeme" if _app_env() in _DEV_ENVS else "")
    )
    jwt_secret_key: str = field(default_factory=lambda: _secret("JWT_SECRET_KEY"))
    # dev | test | staging | production. Drives how strict startup validation is.
    app_env: str = field(default_factory=_app_env)
    # Dev-only escape hatch. With no JWT_SECRET_KEY each process would sign with
    # its own random key, so a token issued by one replica is rejected by the
    # others - the API therefore REFUSES TO START without a real secret unless
    # this is explicitly true (single local process, tokens lost on restart).
    allow_ephemeral_jwt_secret: bool = field(default_factory=lambda: _bool("ALLOW_EPHEMERAL_JWT_SECRET", False))
    # Short on purpose: an access token is stateless, so the only ways to end one
    # early are the Redis revocation list (app.token_revocation) or waiting for
    # `exp`. The refresh token below is what keeps a user signed in.
    jwt_access_token_expire_minutes: int = field(default_factory=lambda: _int("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", 15))

    # --- Sessions: rotating refresh token (app.refresh_tokens) ---
    # Sliding lifetime of one refresh token, and the hard cap on a whole
    # session ("family") no matter how often it is rotated.
    refresh_token_expire_days: int = field(default_factory=lambda: _int("REFRESH_TOKEN_EXPIRE_DAYS", 14))
    refresh_token_family_max_days: int = field(default_factory=lambda: _int("REFRESH_TOKEN_FAMILY_MAX_DAYS", 30))
    # Re-presenting a token that was rotated away less than this long ago is
    # treated as a benign race (two tabs refreshing at once) and just refused;
    # later than this it is treated as theft and revokes the whole session.
    refresh_reuse_grace_s: int = field(default_factory=lambda: _int("REFRESH_REUSE_GRACE_S", 10))
    # Rotated-away tokens are kept this long so a replay can still be recognised.
    refresh_used_retention_s: int = field(default_factory=lambda: _int("REFRESH_USED_RETENTION_S", 86400))
    refresh_cookie_name: str = field(default_factory=lambda: os.environ.get("REFRESH_COOKIE_NAME", "pp_refresh"))
    # The cookie is only sent to paths under this one. It must match the URL
    # prefix the BROWSER uses for /auth/*: "/auth" when the SPA calls the API
    # directly, "/api/auth" when it goes through the web container's /api proxy.
    refresh_cookie_path: str = field(default_factory=lambda: os.environ.get("REFRESH_COOKIE_PATH", "/auth"))
    refresh_cookie_samesite: str = field(default_factory=lambda: os.environ.get("REFRESH_COOKIE_SAMESITE", "strict").lower())
    # Defaults to Secure when the frontend is served over https. (Some browsers
    # refuse Secure cookies on plain-http localhost, so dev stays non-Secure.)
    refresh_cookie_secure: bool = field(
        default_factory=lambda: _bool(
            "REFRESH_COOKIE_SECURE", os.environ.get("FRONTEND_ORIGIN", "http://localhost:5173").startswith("https://")
        )
    )
    # How many reverse proxies sit between the internet and this process; only
    # then is X-Forwarded-For trusted to find the caller's IP (see
    # app.client_ip). 0 = use the TCP peer, which can't be spoofed.
    trusted_proxy_count: int = field(default_factory=lambda: _int("TRUSTED_PROXY_COUNT", 0))

    # --- Login throttling (app.login_throttle) ---
    # Failed sign-ins allowed per window, counted per account and per client IP.
    login_max_failures_per_email: int = field(default_factory=lambda: _int("LOGIN_MAX_FAILURES_PER_EMAIL", 10))
    login_max_failures_per_ip: int = field(default_factory=lambda: _int("LOGIN_MAX_FAILURES_PER_IP", 30))
    login_failure_window_s: int = field(default_factory=lambda: _int("LOGIN_FAILURE_WINDOW_S", 900))

    # --- CORS ---
    # Only what the SPA actually uses. (Was "*" for both, which with
    # allow_credentials=True invites every future header/verb to be exposed.)
    cors_allow_methods: tuple[str, ...] = field(
        default_factory=lambda: _csv("CORS_ALLOW_METHODS", ("GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"))
    )
    cors_allow_headers: tuple[str, ...] = field(
        default_factory=lambda: _csv("CORS_ALLOW_HEADERS", ("Authorization", "Content-Type"))
    )

    # --- Upload validation (app.upload_validation, app.upload_limits) ---
    max_upload_bytes: int = field(default_factory=lambda: _int("MAX_UPLOAD_BYTES", 50 * 1024 * 1024))
    # Each page costs OCR + embedding + several LLM calls during ingestion.
    max_pdf_pages: int = field(default_factory=lambda: _int("MAX_PDF_PAGES", 300))
    # Per-user quotas; 0 disables. Admins are exempt.
    user_max_uploads_per_day: int = field(default_factory=lambda: _int("USER_MAX_UPLOADS_PER_DAY", 50))
    user_max_storage_bytes: int = field(default_factory=lambda: _int("USER_MAX_STORAGE_BYTES", 5 * 1024**3))
    # Optional ClamAV (clamd) scan of every upload; empty host = no scan.
    clamav_host: str = field(default_factory=lambda: os.environ.get("CLAMAV_HOST", ""))
    clamav_port: int = field(default_factory=lambda: _int("CLAMAV_PORT", 3310))
    clamav_timeout_s: float = field(default_factory=lambda: _float("CLAMAV_TIMEOUT_S", 30.0))
    # If the scanner is configured but unreachable: reject uploads (False, the
    # safe choice) or accept them unscanned (True).
    clamav_fail_open: bool = field(default_factory=lambda: _bool("CLAMAV_FAIL_OPEN", False))

    # --- LLM spend budgets (app.cost_budget) ---
    # USD per user per UTC day / month. 0 disables that limit.
    user_daily_budget_usd: float = field(default_factory=lambda: _float("USER_DAILY_BUDGET_USD", 10.0))
    user_monthly_budget_usd: float = field(default_factory=lambda: _float("USER_MONTHLY_BUDGET_USD", 100.0))
    # Fleet-wide daily ceiling across every user; 0 disables.
    global_daily_budget_usd: float = field(default_factory=lambda: _float("GLOBAL_DAILY_BUDGET_USD", 0.0))
    # Static kill switch: refuse every LLM-backed request. (A runtime switch
    # shared by all replicas lives in Redis - see PUT /admin/llm-kill-switch.)
    llm_kill_switch: bool = field(default_factory=lambda: _bool("LLM_KILL_SWITCH", False))

    @property
    def app_db_url(self) -> str:
        """SQLAlchemy connection URL for the PostgreSQL-backed persistence
        layer (app/db.py) - assembled here so every caller (app/db.py, the
        one-off migration scripts) shares one place that knows how to build
        it, and so postgres_user/postgres_password are never interpolated
        unescaped (a literal '@' or ':' in either would otherwise corrupt
        the URL)."""
        user = urllib.parse.quote_plus(self.postgres_user)
        password = urllib.parse.quote_plus(self.postgres_password)
        return f"postgresql+psycopg2://{user}:{password}@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"

    @property
    def use_localstack(self) -> bool:
        return bool(self.aws_endpoint_url)

    @property
    def is_dev_env(self) -> bool:
        return self.app_env in _DEV_ENVS

settings = Settings()
