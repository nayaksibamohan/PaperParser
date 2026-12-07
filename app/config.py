"""
Centralized configuration. Every value is read from the environment so the
same code runs unmodified against LocalStack+single-node Qdrant in dev and
real AWS+managed Qdrant in production - only the environment changes.
"""

import os
import urllib.parse
from dataclasses import dataclass, field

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
    openai_api_key: str = field(default_factory=lambda: os.environ.get("OPENAI_API_KEY", ""))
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
    aws_secret_access_key: str | None = field(default_factory=lambda: os.environ.get("AWS_SECRET_ACCESS_KEY"))
    s3_bucket_name: str = field(default_factory=lambda: os.environ.get("S3_BUCKET_NAME", "my-pdf-bucket"))
    sqs_queue_name: str = field(default_factory=lambda: os.environ.get("SQS_QUEUE_NAME", "pdf-processing-queue"))
    sqs_dlq_name: str = field(default_factory=lambda: os.environ.get("SQS_DLQ_NAME", "pdf-processing-dlq"))
    sqs_max_receive_count: int = field(default_factory=lambda: _int("SQS_MAX_RECEIVE_COUNT", 5))
    sqs_wait_time_s: int = field(default_factory=lambda: _int("SQS_WAIT_TIME_S", 20))
    sqs_visibility_timeout_s: int = field(default_factory=lambda: _int("SQS_VISIBILITY_TIMEOUT_S", 900))
    sqs_max_messages: int = field(default_factory=lambda: _int("SQS_MAX_MESSAGES", 5))

    # --- Qdrant ---
    qdrant_url: str = field(default_factory=lambda: os.environ.get("QDRANT_URL", "http://localhost:6333"))
    qdrant_api_key: str = field(default_factory=lambda: os.environ.get("QDRANT_API_KEY", ""))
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
    duckdb_path: str = field(default_factory=lambda: os.environ.get("DUCKDB_PATH", "./data/tables.duckdb"))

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

    # --- Observability ---
    log_level: str = field(default_factory=lambda: os.environ.get("LOG_LEVEL", "INFO"))
    log_json: bool = field(default_factory=lambda: _bool("LOG_JSON", True))
    metrics_port: int = field(default_factory=lambda: _int("METRICS_PORT", 9100))
    enable_metrics_server: bool = field(default_factory=lambda: _bool("ENABLE_METRICS_SERVER", True))

    # --- API ---
    api_host: str = field(default_factory=lambda: os.environ.get("API_HOST", "0.0.0.0"))
    api_port: int = field(default_factory=lambda: _int("API_PORT", 8000))
    api_key: str | None = field(default_factory=lambda: os.environ.get("PAPERPARSER_API_KEY"))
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
    postgres_password: str = field(default_factory=lambda: os.environ.get("POSTGRES_PASSWORD", "changeme"))
    jwt_secret_key: str = field(default_factory=lambda: os.environ.get("JWT_SECRET_KEY", ""))
    jwt_access_token_expire_minutes: int = field(default_factory=lambda: _int("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", 60))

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

settings = Settings()
