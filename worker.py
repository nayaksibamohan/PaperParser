"""Ingestion worker: S3 upload -> SQS notification -> parse -> chunk ->
embed -> index into Qdrant (+ structured tables into DuckDB).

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

from qdrant_client.models import SparseVector

from app.aws_clients import build_s3_client, build_sqs_client
from app.chunking import create_hierarchical_chunks
from app.config import settings
from app.db import init_db
from app.dedup import DUPLICATE_PAPERS_DETECTED, find_duplicate, register_signature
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
from app.eval_synthesis import synthesize_and_append_for_paper
from app.knowledge_graph import delete_graph_for_paper, extract_relations_for_paper, register_relations_for_paper
from app.language import detect_language
from app.logging_config import get_logger
from app.metrics import (
    CHUNKS_INDEXED,
    DOCUMENT_VERSIONS_SUPERSEDED,
    INGESTION_LATENCY,
    NON_ENGLISH_PAPERS_DETECTED,
    PAPERS_PROCESSED,
    SQS_MESSAGES_FAILED,
    start_metrics_server,
)
from app.openai_client import batch_embed_texts
from app.pagination import page_at_offset
from app.pdf_pipeline import parse_pdf_bytes
from app.qdrant_store import (
    build_point,
    delete_points_for_file,
    deterministic_point_id,
    ensure_collection,
    get_qdrant_client,
    promote_points,
    staging_collection_name,
)
from app.retrieval import get_sparse_provider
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

    superseded = mark_superseded(matched_filename, superseded_by_document_id=new_document.id)
    if superseded is None:
        return

    delete_points_for_file(get_qdrant_client(), settings.qdrant_collection, matched_filename)
    delete_tables_for_paper(matched_filename)
    delete_graph_for_paper(matched_filename)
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
    duplicate = find_duplicate(filename, clean_markdown)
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
    parsed = parse_pdf_bytes(pdf_bytes, filename, model_dict)

    clean_markdown, tables = extract_markdown_tables(
        parsed.markdown,
        lambda offset: page_at_offset(parsed.page_index, offset),
        filename,
    )

    if _handle_duplicate(filename, clean_markdown) == EXACT_DUPLICATE_SKIPPED:
        return None

    register_tables_for_paper(filename, tables)

    language = detect_language(clean_markdown)
    if language and language != "en":
        logger.warning("non_english_paper_detected", extra={"paper_filename": filename, "language": language})
        NON_ENGLISH_PAPERS_DETECTED.labels(language=language).inc()

    update_status(filename, STATUS_CHUNKING)
    logger.info("chunking_started", extra={"paper_filename": filename})
    parents = create_hierarchical_chunks(clean_markdown, {"filename": filename})
    register_signature(filename, clean_markdown)
    relations = extract_relations_for_paper(parents)
    # Registered by _process_record once paper_title is known - not here.
    return {"parents": parents, "language": language, "relations": relations}


def store_chunks_in_vector_db(
    parents: list, qdrant_client, collection_name: str, filename: str, paper_title: str, language: str | None = None
) -> list[dict]:
    all_children = [
        (parent, child) for parent in parents for child in parent.children
    ]
    if not all_children:
        logger.warning("no_chunks_to_index", extra={"paper_filename": filename})
        return []

    delete_points_for_file(qdrant_client, collection_name, filename)

    texts = [child.text for _, child in all_children]
    update_status(filename, STATUS_EMBEDDING)
    logger.info("embedding_chunks", extra={"paper_filename": filename, "chunk_count": len(texts)})
    dense_vectors = batch_embed_texts(texts)
    # SPLADE produces a (tokens x 30k-vocab) activation matrix per text, so
    # fastembed's default batch of 256 puts every chunk of a paper in one
    # batch and needs several GB of RAM - enough to get the container
    # OOM-killed with no traceback. Small batches keep peak memory bounded.
    sparse_raw = list(get_sparse_provider().embed(texts, batch_size=SPARSE_EMBED_BATCH_SIZE))

    points = []
    payloads = []
    for idx, ((parent, child), dense_vector, sparse_item) in enumerate(zip(all_children, dense_vectors, sparse_raw)):
        sparse_vector = SparseVector(indices=sparse_item.indices.tolist(), values=sparse_item.values.tolist())
        point_id = deterministic_point_id(filename, f"{parent.chunk_index}:{idx}")
        payload = {
            "chunk_id": child.child_id,
            "parent_id": child.parent_id,
            "child_text": child.text,
            "parent_text": parent.text,
            "paper_title": paper_title,
            "filename": filename,
            "page_number": child.page_number,
            "tools": child.entities.get("tools", []),
            "technologies": child.entities.get("technologies", []),
            "strategies": child.entities.get("strategies", []),
            "language": language,
        }
        points.append(build_point(point_id, dense_vector, sparse_vector, payload))
        payloads.append(payload)

    update_status(filename, STATUS_INDEXING)
    # Staged, verified, then promoted (promoted via app.qdrant_store.promote_points) -
    # rather than upserted straight to collection_name - so a partial or
    # corrupted write is caught before it ever reaches the collection /ask
    # and /search actually query.
    promote_points(qdrant_client, staging_collection_name(collection_name), collection_name, points)
    CHUNKS_INDEXED.inc(len(points))
    return payloads


SPARSE_EMBED_BATCH_SIZE = 8


def load_marker_models():
    from marker.models import create_model_dict

    logger.info("preloading_marker_models")
    return create_model_dict()


def delete_paper(object_key: str, qdrant_client) -> None:
    """Handles s3:ObjectRemoved: a deleted source PDF should not leave
    orphaned vectors or structured tables behind. Uses update_status_if_exists,
    not update_status: DELETE /documents/{id} (ACCESS_CONTROL_DESIGN.md
    sec.4) already removed the Qdrant points, DuckDB tables, and the
    Document row itself before deleting the S3 object - the S3 delete
    triggers this exact same event, and update_status's own get-or-create
    fallback would otherwise resurrect an owner-less zombie row for an
    object_key that's supposed to be gone for good. A genuine direct-S3-drop
    deletion (a row that still exists) still gets its status recorded
    normally."""
    logger.info("deleting_paper", extra={"key": object_key})
    delete_points_for_file(qdrant_client, settings.qdrant_collection, object_key)
    delete_tables_for_paper(object_key)
    delete_graph_for_paper(object_key)
    PAPERS_PROCESSED.labels(status="deleted").inc()
    update_status_if_exists(object_key, STATUS_DELETED)


def _process_record(record: dict, s3_client, qdrant_client, model_dict: dict) -> None:
    """Wrapped in a per-message trace_id (bind_trace_id is safe here, unlike
    /ask/stream's generator - this runs as a single, uninterrupted
    synchronous call, see app.trace_context's docstring) so every OpenAI
    call this triggers (vision descriptions, contextual blurbs, embeddings)
    gets a real trace_id for the first time, and so a caught exception can
    record which object_key it happened to via update_status before
    re-raising for _handle_message's existing retry/DLQ handling."""
    event_name = record.get("eventName", "")
    object_key = record["s3"]["object"]["key"]

    with bind_trace_id(str(uuid.uuid4())):
        try:
            if event_name.startswith("ObjectRemoved"):
                delete_paper(object_key, qdrant_client)
                return

            bucket_name = record["s3"]["bucket"]["name"]
            logger.info("processing_object", extra={"bucket": bucket_name, "key": object_key})
            start = time.monotonic()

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
            register_relations_for_paper(object_key, paper_title, result["relations"])

            if settings.auto_synthesize_eval_set:
                try:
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


def _handle_message(message_data: dict, s3_client, sqs_client, qdrant_client, model_dict: dict, queue_url: str) -> None:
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
        sqs_client.delete_message(QueueUrl=queue_url, ReceiptHandle=receipt_handle)
        logger.info("message_completed")
    except Exception:
        logger.exception("message_processing_failed_will_retry_or_dlq")
        PAPERS_PROCESSED.labels(status="failure").inc()
        SQS_MESSAGES_FAILED.inc()
        # Intentionally do not delete the message: SQS redelivers it up to
        # SQS_MAX_RECEIVE_COUNT times, after which the redrive policy moves it
        # to the dead-letter queue (see init-aws.sh) instead of looping forever.


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()

    init_db()

    s3_client = build_s3_client()
    sqs_client = build_sqs_client()
    queue_url = sqs_client.get_queue_url(QueueName=settings.sqs_queue_name)["QueueUrl"]

    qdrant_client = get_qdrant_client()
    ensure_collection(qdrant_client, settings.qdrant_collection)

    if settings.enable_metrics_server:
        start_metrics_server(settings.metrics_port)

    model_dict = load_marker_models()
    # Load (and on first run, download) the SPLADE sparse model at startup
    # rather than in the middle of the first paper's ingestion.
    logger.info("preloading_sparse_model")
    get_sparse_provider()
    logger.info("worker_started", extra={"queue_url": queue_url})

    while True:
        try:
            response = sqs_client.receive_message(
                QueueUrl=queue_url,
                MaxNumberOfMessages=settings.sqs_max_messages,
                WaitTimeSeconds=settings.sqs_wait_time_s,
                VisibilityTimeout=settings.sqs_visibility_timeout_s,
            )
        except Exception:
            logger.exception("sqs_receive_failed")
            time.sleep(5)
            continue

        for message_data in response.get("Messages", []):
            _handle_message(message_data, s3_client, sqs_client, qdrant_client, model_dict, queue_url)


if __name__ == "__main__":
    main()
