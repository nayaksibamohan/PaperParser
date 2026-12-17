"""User feedback capture, feeding a data flywheel that grows the eval
set from real production Q&A.

The client submits feedback in a separate, later request that only carries
a trace_id - not the original question/answer - so a bounded in-memory
store (reusing app.cache's LRU/TTL mechanism) remembers trace_id ->
(question, answer) for a limited window after a successful /ask (or
/ask/stream) call. record_feedback looks the pair up by trace_id and writes
the combined record to a JSON-lines file for later analysis.

iter_negative_feedback (below) is the actual "data flywheel" consumer: manual
inspection of production data is high-value, so eval/review_feedback.py reads thumbs-down records back out for a
human to triage into eval_dataset.json corrections or finetune_data.json
candidates.

record_feedback also runs an AUTOMATIC half of that flywheel (the same data
synthesis idea, applied to feedback rather than fresh ingestion): a "down"
rating with a comment is treated as a human-supplied correction and is
immediately (a) logged as a finetune training example
(kind="feedback_correction") and (b) appended to eval_dataset.json as a new
query, grounded in the *actual* citations returned alongside the original
answer (remembered via remember_qa's citations parameter) - not a guessed
page range. Without this, "closes the loop" was true only in the sense that
a human could run eval/review_feedback.py and manually decide to act on
each record; nothing acted on feedback automatically.
"""

import json
import os
import time
from pathlib import Path

from app.cache import LRUTTLCache, SharedTTLStore
from app.eval_synthesis import append_to_eval_dataset
from app.finetune_data import log_training_example
from app.logging_config import get_logger

logger = get_logger(__name__)

FEEDBACK_LOG_PATH = os.environ.get("FEEDBACK_LOG_PATH", "./data/feedback.jsonl")

_QA_STORE_MAX_SIZE = int(os.environ.get("FEEDBACK_QA_STORE_MAX_SIZE", "1000"))
_QA_STORE_TTL_SECONDS = int(os.environ.get("FEEDBACK_QA_STORE_TTL_SECONDS", str(24 * 3600)))

# Shared through Redis when configured: POST /feedback is a separate request
# from the /ask it rates and, behind a load balancer, usually lands on a
# DIFFERENT replica - with a per-process store most feedback would be answered
# "unknown trace_id" (404) as soon as there is more than one replica. Without
# Redis this is the same in-process LRU as before.
_qa_store = SharedTTLStore(
    "qa",
    LRUTTLCache(max_size=_QA_STORE_MAX_SIZE, ttl_seconds=_QA_STORE_TTL_SECONDS),
    _QA_STORE_TTL_SECONDS,
)


def remember_qa(trace_id: str, question: str, answer: str, citations: list[dict] | None = None) -> None:
    """Called at the end of a successful /ask (or /ask/stream, /ask/agentic)
    response so a later POST /feedback for this trace_id can be logged
    alongside the original Q&A. Citations (plain dicts, e.g. from
    Citation.model_dump()) are stored too so a later negative-feedback
    correction can be grounded in the actual filename/page number the
    answer was drawn from, not a guess - see flywheel_from_negative_feedback.
    """
    record = {"question": question, "answer": answer}
    if citations:
        record["citations"] = citations
    _qa_store.set(trace_id, record)


def lookup_qa(trace_id: str) -> dict | None:
    """Used by POST /feedback to decide whether trace_id is known (200) or
    unknown/expired (404) before recording anything."""
    return _qa_store.get(trace_id)


def record_feedback(trace_id: str, rating: str, comment: str | None = None) -> None:
    qa = _qa_store.get(trace_id)
    if qa is None:
        logger.warning("feedback_for_unknown_trace_id", extra={"trace_id": trace_id})
    record = {
        "trace_id": trace_id,
        "rating": rating,
        "comment": comment,
        "question": qa["question"] if qa else None,
        "answer": qa["answer"] if qa else None,
        "timestamp": time.time(),
    }

    path = Path(FEEDBACK_LOG_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")

    logger.info("feedback_recorded", extra={"trace_id": trace_id, "rating": rating, "known_trace": qa is not None})

    if rating == "down" and comment and qa and qa.get("question"):
        flywheel_from_negative_feedback(trace_id, qa, comment)


def flywheel_from_negative_feedback(trace_id: str, qa: dict, comment: str) -> None:
    """Automatic half of the data flywheel: a thumbs-down with a
    human-written correction is immediately usable as (a) a finetune
    training example and (b) a new eval_dataset.json entry, grounded in the
    citations actually returned with the original answer. Best-effort: a
    failure here must never break the /feedback response itself, since the
    feedback was already durably recorded above by the time this runs.
    """
    question = qa["question"]
    try:
        log_training_example("feedback_correction", question, comment)
    except Exception:
        logger.exception("feedback_flywheel_finetune_logging_failed", extra={"trace_id": trace_id})

    try:
        pages_by_filename: dict[str, set[int]] = {}
        for citation in qa.get("citations") or []:
            filename = citation.get("filename")
            page_number = citation.get("page_number")
            if filename and page_number is not None:
                pages_by_filename.setdefault(filename, set()).add(page_number)

        if not pages_by_filename:
            logger.info(
                "feedback_flywheel_eval_entry_skipped_no_citations",
                extra={"trace_id": trace_id, "reason": "No filename/page_number on the remembered answer"},
            )
            return

        new_entries = [
            {
                "query": question,
                "filename": filename,
                "relevant_pages": sorted(pages),
                "expected_answer_summary": comment,
                "source": "feedback_correction",
            }
            for filename, pages in pages_by_filename.items()
        ]
        added = append_to_eval_dataset(new_entries)
        logger.info("feedback_flywheel_eval_dataset_grown", extra={"trace_id": trace_id, "added": added})
    except Exception:
        logger.exception("feedback_flywheel_eval_dataset_growth_failed", extra={"trace_id": trace_id})


def iter_all_feedback(path: str | None = None) -> list[dict]:
    """Reads every recorded feedback line back from FEEDBACK_LOG_PATH (or an
    override, mainly for testing). Returns [] if the file doesn't exist yet
    rather than raising, since "no feedback recorded yet" is an expected
    state, not an error.
    """
    file_path = Path(path or FEEDBACK_LOG_PATH)
    if not file_path.exists():
        return []
    records = []
    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("skipping_malformed_feedback_line")
    return records


def iter_negative_feedback(path: str | None = None) -> list[dict]:
    """Records with rating == "down" and a known question - the
    concrete signal that is the strongest evidence something
    went wrong, and therefore the most useful subset for a human to review
    as candidates for eval-set corrections or finetune examples.
    """
    return [r for r in iter_all_feedback(path) if r.get("rating") == "down" and r.get("question")]
