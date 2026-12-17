"""Ingestion worker: S3 upload -> SQS notification -> parse -> chunk ->
embed -> index into Qdrant (+ structured tables, knowledge-graph edges and
duplicate-detection signatures into Postgres).

Compared to the original version, this is:
- Idempotent: existing points for a filename are deleted before the fresh
  set is upserted, so retries/reloads never duplicate chunks.
- Resilient: transient OpenAI/Qdrant errors are retried with backoff
  (app.retry); a message that repeatedly fails is left on the queue so
  SQS's redrive policy moves it to a dead-letter queue after
  SQS_MAX_RECEIVE_COUNT attempts, instead of looping forever.
- Batched: embeddings are generated in batched calls instead of one
  OpenAI request per chunk; vision/entity/context-blurb calls run on a
  bounded thread pool instead of serially.
- Observable: structured JSON logs + Prometheus metrics instead of
  print() statements.
"""

import io
import json
import time
import uuid
from datetime import datetime, timezone

from app import outbox, reconcile, telemetry
from app.aws_clients import build_s3_client, build_sqs_client
from app.background import PeriodicTask
from app.chunking import create_hierarchical_chunks
from app.config import settings
from app.db import init_db, verify_security_schema
from app.dedup import DUPLICATE_PAPERS_DETECTED, claim_signature_or_find_duplicate, delete_signature
from app.doc_status import (
    STATUS_CHUNKING,
    STATUS_DELETED,
    STATUS_DONE,
    STATUS_DUPLICATE,
    STATUS_EMBEDDING,
    STATUS_FAILED,
    STATUS_INDEXING,
    STATUS_PARSING,
    get_document_by_object_key,
    mark_superseded,
    update_status,
    update_status_if_exists,
)
from app.dlq import get_queue_url, publish_queue_depths
from app.eval_synthesis import synthesize_and_append_for_paper
from app.knowledge_graph import delete_graph_for_paper, extract_relations_for_paper, register_relations_for_paper
from app.language import detect_language
from app.logging_config import get_logger
from app.metrics import (
    CHUNKS_INDEXED,
    DOCUMENT_VERSIONS_SUPERSEDED,
    INGESTION_LATENCY,
    INGESTION_QUEUE_WAIT,
    INGESTION_STAGE_LATENCY,
    NON_ENGLISH_PAPERS_DETECTED,
    PAPERS_PROCESSED,
    SQS_MESSAGES_FAILED,
    start_metrics_server,
)
from app.index_registry import bootstrap_serving_index, get_write_targets
from app.index_writer import (
    SPARSE_EMBED_BATCH_SIZE,  # noqa: F401 (re-exported; was defined here before app.index_writer)
    delete_points_for_file_everywhere,
    embed_for_targets,
    set_document_group_everywhere,
    write_points_to_targets,
)
from app.pagination import page_at_offset
from app.pdf_pipeline import parse_pdf_bytes
from app.qdrant_store import deterministic_point_id, get_qdrant_client
from app.retrieval import get_sparse_provider
from app.sqs_heartbeat import VisibilityHeartbeat, retry_delay_s, set_visibility
from app.tables import delete_tables_for_paper, extract_markdown_tables, register_tables_for_paper
from app.trace_context import bind_trace_id

logger = get_logger(__name__)

# Sentinel returned by _handle_duplicate (and process_pdf_bytes, via None)
# when a paper is an exact duplicate of one already ingested, so
# _process_record can short-circuit before store_chunks_in_vector_db.
EXACT_DUPLICATE_SKIPPED = "exact_duplicate_skipped"


def _maybe_supersede_prior_version(filename: str, matched_filename: str, similarity: float) -> None:
    """A near-duplicate (not exact) match is treated as a new version of an
    existing paper - e.g. a revised arXiv preprint - so the older version is
    retired instead of both coexisting in the index forever. Scoped to the
    SAME Document Group as the new upload: this only ever compares Documents
    that already share a group, so one caller's upload can never retire
    content across a Document Group boundary it doesn't control.

    A no-op if either Document row can't be found (e.g. a direct-S3-drop
    paper with no Document row), if the two documents aren't in the same
    Document Group, or if the matched document is already in a terminal
    state (see app.doc_status.mark_superseded).
    """
    new_document = get_document_by_object_key(filename)
    old_document = get_document_by_object_key(matched_filename)
    if new_document is None or old_document is None:
        return
    if old_document.document_group_id != new_document.document_group_id:
        return

    # The status change and the cleanup it owes (vectors, tables, graph edges,
    # signature) commit in ONE transaction (app.outbox): a crash right after
    # this call can no longer leave a "superseded" paper that is still
    # searchable. The steps are then applied now, best effort; anything that
    # fails is retried by the outbox runner.
    superseded = mark_superseded(
        matched_filename, superseded_by_document_id=new_document.id, purge_actions=outbox.DERIVED_ACTIONS
    )
    if superseded is None:
        return

    try:
        outbox.process_pending(object_key=matched_filename)
    except Exception:
        logger.exception("outbox_inline_processing_failed", extra={"object_key": matched_filename})
    DOCUMENT_VERSIONS_SUPERSEDED.inc()
    logger.warning(
        "document_version_superseded",
        extra={"old_object_key": matched_filename, "new_object_key": filename, "similarity": similarity},
    )


def _handle_duplicate(filename: str, clean_markdown: str) -> str | None:
    """Detects exact/near duplicates (app.dedup) before the expensive
    chunk/embed/index pipeline runs. Exact duplicates are skipped entirely -
    indexing byte-identical content under a second filename provides zero
    incremental retrieval value and would otherwise let duplicates dominate
    retrieval results, which is exactly what dedup exists to prevent. Near
    duplicates are treated as a new version of the matched paper (see
    _maybe_supersede_prior_version) and are still indexed themselves - the
    user explicitly uploaded this file and it's now the active version.
    """
    # Atomic check-and-register (see app.dedup's Concurrency note): a
    # concurrent upload of the same or near-identical paper always sees this one.
    duplicate = claim_signature_or_find_duplicate(filename, clean_markdown)
    if duplicate is None:
        return None

    logger.warning(
        "duplicate_paper_detected",
        extra={
            "paper_filename": filename,
            "matched_filename": duplicate.matched_filename,
            "similarity": duplicate.similarity,
            "exact": duplicate.exact,
        },
    )
    DUPLICATE_PAPERS_DETECTED.labels(exact="true" if duplicate.exact else "false").inc()

    if duplicate.exact:
        logger.warning(
            "exact_duplicate_skipped",
            extra={"paper_filename": filename, "matched_filename": duplicate.matched_filename},
        )
        return EXACT_DUPLICATE_SKIPPED

    _maybe_supersede_prior_version(filename, duplicate.matched_filename, duplicate.similarity)
    return None


def process_pdf_bytes(pdf_bytes: io.BytesIO, filename: str, model_dict: dict):
    update_status(filename, STATUS_PARSING)
    with telemetry.stage("ingest.parse", INGESTION_STAGE_LATENCY, "parse"):
        parsed = parse_pdf_bytes(pdf_bytes, filename, model_dict)

    with telemetry.stage("ingest.tables", INGESTION_STAGE_LATENCY, "tables"):
        clean_markdown, tables = extract_markdown_tables(
            parsed.markdown,
            lambda offset: page_at_offset(parsed.page_index, offset),
            filename,
        )

    with telemetry.stage("ingest.dedup", INGESTION_STAGE_LATENCY, "dedup"):
        duplicate_outcome = _handle_duplicate(filename, clean_markdown)
    if duplicate_outcome == EXACT_DUPLICATE_SKIPPED:
        return None

    with telemetry.stage("ingest.register_tables", INGESTION_STAGE_LATENCY, "tables"):
        register_tables_for_paper(filename, tables)

    language = detect_language(clean_markdown)
    if language and language != "en":
        logger.warning("non_english_paper_detected", extra={"paper_filename": filename, "language": language})
        NON_ENGLISH_PAPERS_DETECTED.labels(language=language).inc()

    update_status(filename, STATUS_CHUNKING)
    logger.info("chunking_started", extra={"paper_filename": filename})
    with telemetry.stage("ingest.chunk", INGESTION_STAGE_LATENCY, "chunk"):
        parents = create_hierarchical_chunks(clean_markdown, {"filename": filename})
    with telemetry.stage("ingest.relations", INGESTION_STAGE_LATENCY, "relations"):
        relations = extract_relations_for_paper(parents)
    # Registered by _process_record once paper_title is known - not here.
    return {"parents": parents, "language": language, "relations": relations}


def _document_group_id_for(filename: str) -> str:
    """The Document Group this paper belongs to, stamped on every chunk so
    queries can filter by group (app.qdrant_store.TENANT_FIELD). A paper with
    no Document row yet (direct S3 drop) belongs to the default group, same
    as app.doc_status's fallback."""
    document = get_document_by_object_key(filename)
    if document is not None and document.document_group_id:
        return document.document_group_id
    from app.document_groups import get_or_create_default_document_group

    return get_or_create_default_document_group().id


def store_chunks_in_vector_db(
    parents: list, qdrant_client, collection_name: str, filename: str, paper_title: str, language: str | None = None
) -> list[dict]:
    all_children = [
        (parent, child) for parent in parents for child in parent.children
    ]
    if not all_children:
        logger.warning("no_chunks_to_index", extra={"paper_filename": filename})
        return []

    # Every index that must stay current: the live one plus any candidate
    # being built or previous version kept for rollback (app.index_registry).
    # Resolved once, here, so the delete, the embeddings and the writes all
    # agree on the same set.
    targets = get_write_targets(qdrant_client, collection_name)
    delete_points_for_file_everywhere(qdrant_client, collection_name, filename, targets=targets)

    texts = [child.text for _, child in all_children]
    update_status(filename, STATUS_EMBEDDING)
    logger.info(
        "embedding_chunks",
        extra={"paper_filename": filename, "chunk_count": len(texts), "index_count": len(targets)},
    )
    # One set of embeddings per distinct model among the targets (usually
    # one - a second only exists while a candidate with a new model is built).
    with telemetry.stage("ingest.embed", INGESTION_STAGE_LATENCY, "embed", **{"ingest.chunks": len(texts)}):
        vectors = embed_for_targets(texts, targets)

    document_group_id = _document_group_id_for(filename)
    point_ids = []
    payloads = []
    for idx, (parent, child) in enumerate(all_children):
        point_ids.append(deterministic_point_id(filename, f"{parent.chunk_index}:{idx}"))
        payloads.append(
            {
                "chunk_id": child.child_id,
                "parent_id": child.parent_id,
                "child_text": child.text,
                "parent_text": parent.text,
                "paper_title": paper_title,
                "filename": filename,
                "document_group_id": document_group_id,
                "page_number": child.page_number,
                "tools": child.entities.get("tools", []),
                "technologies": child.entities.get("technologies", []),
                "strategies": child.entities.get("strategies", []),
                "language": language,
            }
        )

    update_status(filename, STATUS_INDEXING)
    # Staged, verified, then promoted (app.qdrant_store.promote_points) -
    # rather than upserted straight into the index - so a partial or
    # corrupted write is caught before it reaches what /ask and /search query.
    with telemetry.stage("ingest.index", INGESTION_STAGE_LATENCY, "index", **{"ingest.points": len(point_ids)}):
        write_points_to_targets(qdrant_client, targets, point_ids, payloads, vectors)
    CHUNKS_INDEXED.inc(len(point_ids))
    return payloads


def load_marker_models():
    from marker.models import create_model_dict

    logger.info("preloading_marker_models")
    return create_model_dict()


def delete_paper(object_key: str, qdrant_client) -> None:
    """Handles s3:ObjectRemoved: a deleted source PDF should not leave
    orphaned vectors or structured tables behind. Uses update_status_if_exists,
    not update_status: DELETE /documents/{id} (ACCESS_CONTROL_DESIGN.md
    sec.4) already removed the Qdrant points and the
    Document row itself before deleting the S3 object - the S3 delete
    triggers this exact same event, and update_status's own get-or-create
    fallback would otherwise resurrect an owner-less zombie row for an
    object_key that's supposed to be gone for good. A genuine direct-S3-drop
    deletion (a row that still exists) still gets its status recorded
    normally."""
    logger.info("deleting_paper", extra={"key": object_key})
    delete_points_for_file_everywhere(qdrant_client, settings.qdrant_collection, object_key)
    delete_tables_for_paper(object_key)
    delete_graph_for_paper(object_key)
    delete_signature(object_key)
    PAPERS_PROCESSED.labels(status="deleted").inc()
    update_status_if_exists(object_key, STATUS_DELETED)


def _relabel_if_group_changed(qdrant_client, object_key: str, payloads: list[dict]) -> None:
    """The chunks were stamped with the Document Group read when indexing
    began. POST /documents can claim a row this worker created first (the
    S3 event can beat the API's own INSERT) into its real group while the
    paper is being embedded - leaving the chunks labeled with the default
    group, where a group-filtered search for the real group would never find
    them. Re-reading the group once indexing is done closes that window; the
    API relabels from its side if it claims the row after this check (and
    `reindex verify` audits labels as a last resort)."""
    if not payloads:
        return
    stamped = payloads[0].get("document_group_id")
    document = get_document_by_object_key(object_key)
    if document is None or not stamped or document.document_group_id == stamped:
        return
    logger.warning(
        "document_group_changed_during_indexing",
        extra={"paper_filename": object_key, "stamped": stamped, "current": document.document_group_id},
    )
    set_document_group_everywhere(qdrant_client, settings.qdrant_collection, object_key, document.document_group_id)


def _upload_trace_carrier(record: dict, s3_client) -> dict[str, str]:
    """The trace context POST /documents stored as the object's user metadata
    (see app.routers.documents). S3 -> SQS carries no trace headers, so this
    is how one trace can cover the upload, the queue wait and the indexing.
    A HEAD request, and only when tracing is on. Anything that went wrong or
    is missing (an object dropped straight into the bucket) means "start a
    new trace", never an ingestion failure."""
    if not telemetry.tracing_enabled():
        return {}
    try:
        head = s3_client.head_object(Bucket=record["s3"]["bucket"]["name"], Key=record["s3"]["object"]["key"])
        return dict(head.get("Metadata") or {})
    except Exception:
        logger.debug("trace_context_lookup_failed", exc_info=True)
        return {}


def _queue_wait_seconds(record: dict) -> float | None:
    """Seconds since S3 emitted the event for this record (so it includes
    time spent waiting for a free worker and any earlier failed attempts)."""
    raw = record.get("eventTime")
    if not raw:
        return None
    try:
        emitted = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    if emitted.tzinfo is None:
        emitted = emitted.replace(tzinfo=timezone.utc)
    return max(0.0, (datetime.now(timezone.utc) - emitted).total_seconds())


def _process_record(record: dict, s3_client, qdrant_client, model_dict: dict) -> None:
    """One S3 event record, inside one trace: a continuation of the upload's
    trace when it came through the API, otherwise a new one."""
    event_name = record.get("eventName", "")
    object_key = record["s3"]["object"]["key"]
    is_delete = event_name.startswith("ObjectRemoved")

    wait_s = None if is_delete else _queue_wait_seconds(record)
    if wait_s is not None:
        INGESTION_QUEUE_WAIT.observe(wait_s)

    carrier = {} if is_delete else _upload_trace_carrier(record, s3_client)
    with telemetry.continue_trace(
        carrier,
        "ingest.delete_paper" if is_delete else "ingest.document",
        **{
            "document.object_key": object_key,
            "messaging.system": "aws_sqs",
            "ingest.event": event_name,
            "ingest.queue_wait_s": wait_s,
        },
    ):
        _process_record_inner(record, s3_client, qdrant_client, model_dict)


def _process_record_inner(record: dict, s3_client, qdrant_client, model_dict: dict) -> None:
    """Wrapped in a per-message trace_id (bind_trace_id is safe here, unlike
    /ask/stream's generator - this runs as a single, uninterrupted
    synchronous call, see app.trace_context's docstring) so every OpenAI
    call this triggers (vision descriptions, contextual blurbs, embeddings)
    gets a real trace_id for the first time, and so a caught exception can
    record which object_key it happened to via update_status before
    re-raising for _handle_message's existing retry/DLQ handling."""
    event_name = record.get("eventName", "")
    object_key = record["s3"]["object"]["key"]

    # Ingestion is the biggest LLM spend a user can cause, so every call it makes
    # is charged to the uploader's budget (app.cost_budget) - looked up here
    # because the SQS/S3 event itself says nothing about who uploaded the file.
    owner_user_id = None
    if not event_name.startswith("ObjectRemoved"):
        try:
            document = get_document_by_object_key(object_key)
            owner_user_id = document.owner_user_id if document is not None else None
        except Exception:
            logger.exception("ingest_owner_lookup_failed", extra={"key": object_key})

    with bind_trace_id(telemetry.new_trace_id(), user_id=owner_user_id):
        try:
            if event_name.startswith("ObjectRemoved"):
                delete_paper(object_key, qdrant_client)
                return

            bucket_name = record["s3"]["bucket"]["name"]
            logger.info("processing_object", extra={"bucket": bucket_name, "key": object_key})
            start = time.monotonic()

            with telemetry.stage("ingest.fetch", INGESTION_STAGE_LATENCY, "fetch"):
                s3_response = s3_client.get_object(Bucket=bucket_name, Key=object_key)
                pdf_bytes = s3_response["Body"].read()

            result = process_pdf_bytes(io.BytesIO(pdf_bytes), object_key, model_dict)
            if result is None:
                # Exact duplicate of an already-ingested paper - see _handle_duplicate.
                INGESTION_LATENCY.observe(time.monotonic() - start)
                PAPERS_PROCESSED.labels(status="duplicate_skipped").inc()
                update_status(object_key, STATUS_DUPLICATE)
                logger.info("object_skipped_exact_duplicate", extra={"key": object_key})
                return

            paper_title = object_key.replace(".pdf", "").replace("_", " ")
            payloads = store_chunks_in_vector_db(
                result["parents"], qdrant_client, settings.qdrant_collection, object_key, paper_title, result["language"]
            )
            with telemetry.stage("ingest.finalize", INGESTION_STAGE_LATENCY, "finalize"):
                _relabel_if_group_changed(qdrant_client, object_key, payloads)
                register_relations_for_paper(object_key, paper_title, result["relations"])

            if settings.auto_synthesize_eval_set:
                try:
                    with telemetry.stage("ingest.eval_synthesis", INGESTION_STAGE_LATENCY, "eval_synthesis"):
                        added = synthesize_and_append_for_paper(object_key, paper_title, payloads)
                    if added:
                        logger.info("eval_set_grown_from_ingestion", extra={"paper_filename": object_key, "added": added})
                except Exception:
                    # Eval-set growth is a best-effort side effect of ingestion, not
                    # part of its correctness contract - a failure here shouldn't
                    # fail the whole ingest.
                    logger.exception("eval_set_synthesis_failed", extra={"paper_filename": object_key})

            INGESTION_LATENCY.observe(time.monotonic() - start)
            PAPERS_PROCESSED.labels(status="success").inc()
            update_status(object_key, STATUS_DONE)
            logger.info("object_processed", extra={"key": object_key, "duration_s": time.monotonic() - start})
        except Exception as exc:
            update_status(object_key, STATUS_FAILED, detail=str(exc))
            raise


def _receive_count(message_data: dict) -> int:
    """SQS's ApproximateReceiveCount for this delivery (1 on the first)."""
    try:
        return max(1, int((message_data.get("Attributes") or {}).get("ApproximateReceiveCount", 1)))
    except (TypeError, ValueError):
        return 1


def _start_heartbeat(sqs_client, queue_url: str, message_data: dict) -> VisibilityHeartbeat | None:
    """Starts renewing this message's lease (app.sqs_heartbeat). Called as soon
    as a message is received - not when its turn comes - so a message waiting
    behind others in the same batch stays hidden too."""
    if not settings.sqs_heartbeat_enabled:
        return None
    return VisibilityHeartbeat(
        sqs_client,
        queue_url,
        message_data["ReceiptHandle"],
        timeout_s=settings.sqs_visibility_timeout_s,
        interval_s=settings.sqs_heartbeat_interval_s,
        max_total_s=settings.sqs_heartbeat_max_total_s,
        message_id=message_data.get("MessageId"),
    ).start()


def _handle_message(
    message_data: dict,
    s3_client,
    sqs_client,
    qdrant_client,
    model_dict: dict,
    queue_url: str,
    heartbeat: VisibilityHeartbeat | None = None,
) -> None:
    receipt_handle = message_data["ReceiptHandle"]
    try:
        sqs_body = json.loads(message_data["Body"])
    except json.JSONDecodeError:
        logger.warning("unparseable_message_discarded")
        sqs_client.delete_message(QueueUrl=queue_url, ReceiptHandle=receipt_handle)
        return

    if "Records" not in sqs_body:
        sqs_client.delete_message(QueueUrl=queue_url, ReceiptHandle=receipt_handle)
        return

    try:
        for record in sqs_body["Records"]:
            _process_record(record, s3_client, qdrant_client, model_dict)
    except Exception:
        # Stop renewing FIRST: the message must be allowed to reappear.
        if heartbeat is not None:
            heartbeat.stop()
        logger.exception("message_processing_failed_will_retry_or_dlq")
        PAPERS_PROCESSED.labels(status="failure").inc()
        SQS_MESSAGES_FAILED.inc()
        # Intentionally do not delete the message: SQS redelivers it up to
        # SQS_MAX_RECEIVE_COUNT times, after which the redrive policy moves it
        # to the dead-letter queue (see init-aws.sh) instead of looping forever.
        # Until then, back off exponentially instead of retrying as soon as
        # whatever is left of the lease runs out.
        receive_count = _receive_count(message_data)
        delay_s = retry_delay_s(receive_count, settings.sqs_retry_backoff_base_s, settings.sqs_retry_backoff_max_s)
        set_visibility(sqs_client, queue_url, receipt_handle, delay_s)
        logger.info("message_retry_scheduled", extra={"receive_count": receive_count, "retry_in_s": delay_s})
        return

    # Stop renewing BEFORE deleting, so a renewal can't race the delete.
    if heartbeat is not None:
        heartbeat.stop()
        if heartbeat.lost:
            logger.warning(
                "message_lease_lost_during_processing",
                extra={"message_id": message_data.get("MessageId")},
            )
    try:
        sqs_client.delete_message(QueueUrl=queue_url, ReceiptHandle=receipt_handle)
    except Exception:
        # The paper IS processed. A failed delete just means the message comes
        # back once and is processed again - harmless (the pipeline replaces,
        # never appends), and not worth counting as a failed ingestion.
        logger.exception("message_delete_failed_after_success")
        return
    logger.info("message_completed")


def _start_housekeeping(sqs_client, s3_client, qdrant_client, queue_url: str) -> list[PeriodicTask]:
    """Background loops that must keep running while the main loop is busy in
    a long job: queue-depth gauges, the cleanup outbox, the reconciler."""
    tasks: list[PeriodicTask] = []

    if settings.sqs_depth_metrics_interval_s > 0:
        urls = {"main": queue_url}
        dlq_url = get_queue_url(sqs_client, settings.sqs_dlq_name)
        if dlq_url:
            urls["dlq"] = dlq_url
        else:
            logger.warning("dlq_not_found_depth_metric_disabled", extra={"queue": settings.sqs_dlq_name})
        tasks.append(
            PeriodicTask(
                "queue-depth",
                settings.sqs_depth_metrics_interval_s,
                lambda: publish_queue_depths(sqs_client, urls),
                run_immediately=True,
            )
        )

    if settings.outbox_runner_enabled:
        tasks.append(outbox.make_runner())

    if settings.reconcile_interval_s > 0:
        tasks.append(
            PeriodicTask(
                "reconcile",
                settings.reconcile_interval_s,
                lambda: reconcile.run_exclusive(
                    s3_client=s3_client,
                    qdrant_client=qdrant_client,
                    sqs_client=sqs_client,
                    main_queue_url=queue_url,
                    repair=settings.reconcile_auto_repair,
                ),
            )
        )

    for task in tasks:
        task.start()
    return tasks


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()

    # Same gate as the API: no default DB password / dev-only switches outside dev.
    from app.security_config import validate_secrets

    validate_secrets()

    telemetry.configure_tracing("paperparser-worker")
    from app.http_metrics import STUB_EXTERNALS_ENABLED

    STUB_EXTERNALS_ENABLED.set(1 if settings.stub_externals else 0)
    init_db()
    verify_security_schema()

    s3_client = build_s3_client()
    sqs_client = build_sqs_client()
    queue_url = sqs_client.get_queue_url(QueueName=settings.sqs_queue_name)["QueueUrl"]

    qdrant_client = get_qdrant_client()
    bootstrap_serving_index(qdrant_client)

    if settings.enable_metrics_server:
        start_metrics_server(settings.metrics_port)

    if settings.sqs_heartbeat_enabled and settings.sqs_heartbeat_interval_s * 2 >= settings.sqs_visibility_timeout_s:
        logger.warning(
            "sqs_heartbeat_interval_too_close_to_visibility_timeout",
            extra={
                "interval_s": settings.sqs_heartbeat_interval_s,
                "visibility_timeout_s": settings.sqs_visibility_timeout_s,
            },
        )

    model_dict = load_marker_models()
    # Load (and on first run, download) the SPLADE sparse model at startup
    # rather than in the middle of the first paper's ingestion.
    logger.info("preloading_sparse_model")
    get_sparse_provider()
    housekeeping = _start_housekeeping(sqs_client, s3_client, qdrant_client, queue_url)
    logger.info("worker_started", extra={"queue_url": queue_url})

    try:
        while True:
            try:
                response = sqs_client.receive_message(
                    QueueUrl=queue_url,
                    MaxNumberOfMessages=settings.sqs_max_messages,
                    WaitTimeSeconds=settings.sqs_wait_time_s,
                    VisibilityTimeout=settings.sqs_visibility_timeout_s,
                    AttributeNames=["ApproximateReceiveCount"],
                )
            except Exception:
                logger.exception("sqs_receive_failed")
                time.sleep(5)
                continue

            messages = response.get("Messages", [])
            # Every received message starts renewing its lease immediately.
            heartbeats = {m["MessageId"]: _start_heartbeat(sqs_client, queue_url, m) for m in messages}
            try:
                for message_data in messages:
                    heartbeat = heartbeats[message_data["MessageId"]]
                    try:
                        _handle_message(
                            message_data, s3_client, sqs_client, qdrant_client, model_dict, queue_url, heartbeat
                        )
                    finally:
                        if heartbeat is not None:
                            heartbeat.stop()
            finally:
                for heartbeat in heartbeats.values():
                    if heartbeat is not None:
                        heartbeat.stop()
    finally:
        for task in housekeeping:
            task.stop()


if __name__ == "__main__":
    main()
