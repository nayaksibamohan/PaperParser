"""Dead-letter queue tooling: see what is stuck, replay it, or give up on it.

A message lands in the DLQ after `SQS_MAX_RECEIVE_COUNT` failed attempts
(redrive policy, see init-aws.sh). Before this module the only trace of why was
the Document row's status_detail and the logs, and the only way to retry was
to re-upload the file. Now:

    python -m app.dlq status
    python -m app.dlq list [--limit 20]
    python -m app.dlq replay [--object-key KEY] [--limit N]
    python -m app.dlq purge  [--object-key KEY] [--limit N] --yes

and the same operations as admin endpoints (GET/POST /admin/dlq...).

Notes on how SQS behaves, because it shapes the code:

* There is no "peek". Reading a message hides it for a while (here
  `hold_s`), after which it reappears. Listing therefore briefly hides what it
  lists - harmless for a DLQ nobody is consuming.
* Replay is send-then-delete, never the reverse: if the process dies between
  the two, the message exists twice (processed twice, which the idempotent
  worker tolerates) instead of zero times.
* A receive that returns nothing does not prove the queue is empty (SQS
  samples servers), so scans stop after a couple of consecutive empty polls
  and are capped by `max_scan`.
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from botocore.exceptions import ClientError

from app.aws_clients import build_sqs_client
from app.config import settings
from app.logging_config import get_logger
from app.metrics import DLQ_MESSAGES_PURGED, DLQ_MESSAGES_REPLAYED, SQS_QUEUE_MESSAGES

logger = get_logger(__name__)

DEFAULT_HOLD_S = 60
DEFAULT_MAX_SCAN = 1000
_MAX_EMPTY_POLLS = 2


@dataclass
class DlqMessage:
    message_id: str
    receipt_handle: str
    body: str
    receive_count: int = 0
    sent_at: str | None = None
    object_keys: list[str] = field(default_factory=list)
    event_names: list[str] = field(default_factory=list)
    unparseable: bool = False

    @property
    def created_keys(self) -> list[str]:
        """Object keys of ObjectCreated records (the ones that mean "ingest this")."""
        return [
            key for key, event in zip(self.object_keys, self.event_names) if event.startswith("ObjectCreated")
        ]

    def public(self) -> dict:
        data = asdict(self)
        data.pop("receipt_handle")
        data.pop("body")
        return data


@dataclass
class DlqResult:
    matched: int = 0
    done: int = 0
    skipped: int = 0
    errors: list[str] = field(default_factory=list)
    object_keys: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Queue lookup / depth
# ---------------------------------------------------------------------------


def get_queue_url(sqs_client, queue_name: str) -> str | None:
    try:
        return sqs_client.get_queue_url(QueueName=queue_name)["QueueUrl"]
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in ("AWS.SimpleQueueService.NonExistentQueue", "QueueDoesNotExist"):
            return None
        raise


def queue_depths(sqs_client, queue_url: str) -> dict[str, int]:
    attributes = sqs_client.get_queue_attributes(
        QueueUrl=queue_url,
        AttributeNames=[
            "ApproximateNumberOfMessages",
            "ApproximateNumberOfMessagesNotVisible",
            "ApproximateNumberOfMessagesDelayed",
        ],
    ).get("Attributes", {})
    return {
        "visible": int(attributes.get("ApproximateNumberOfMessages", 0)),
        "in_flight": int(attributes.get("ApproximateNumberOfMessagesNotVisible", 0)),
        "delayed": int(attributes.get("ApproximateNumberOfMessagesDelayed", 0)),
    }


def publish_queue_depths(sqs_client, queue_urls: dict[str, str]) -> dict[str, dict[str, int]]:
    """Sets the paperparser_sqs_queue_messages gauges for each {"main": url,
    "dlq": url} entry. Never raises - a metrics refresh must not stop the
    worker. The alert to build on it: dlq/visible > 0."""
    depths: dict[str, dict[str, int]] = {}
    for name, url in queue_urls.items():
        try:
            depths[name] = queue_depths(sqs_client, url)
        except Exception as exc:
            logger.warning("queue_depth_refresh_failed", extra={"queue": name, "error": repr(exc)})
            continue
        for state, value in depths[name].items():
            SQS_QUEUE_MESSAGES.labels(queue=name, state=state).set(value)
    return depths


# ---------------------------------------------------------------------------
# Reading the DLQ
# ---------------------------------------------------------------------------


def parse_message(raw: dict) -> DlqMessage:
    attributes = raw.get("Attributes", {}) or {}
    sent_at = None
    if attributes.get("SentTimestamp"):
        sent_at = datetime.fromtimestamp(int(attributes["SentTimestamp"]) / 1000, tz=timezone.utc).isoformat()
    message = DlqMessage(
        message_id=raw["MessageId"],
        receipt_handle=raw["ReceiptHandle"],
        body=raw.get("Body", ""),
        receive_count=int(attributes.get("ApproximateReceiveCount", 0) or 0),
        sent_at=sent_at,
    )
    try:
        records = json.loads(message.body).get("Records", [])
        for record in records:
            message.object_keys.append(record["s3"]["object"]["key"])
            message.event_names.append(record.get("eventName", ""))
    except (ValueError, KeyError, TypeError, AttributeError):
        message.unparseable = True
    return message


def _drain(sqs_client, dlq_url: str, *, hold_s: int, max_scan: int):
    """Yields each DLQ message once. Every message yielded stays hidden for
    `hold_s` (callers delete it, or release it with release()). A message the
    caller released mid-scan can be received again; those repeats are not
    yielded and are made visible again when the scan ends."""
    seen: set[str] = set()
    repeats: list[dict] = []
    empty_polls = 0
    scanned = 0
    try:
        while scanned < max_scan and empty_polls < _MAX_EMPTY_POLLS:
            response = sqs_client.receive_message(
                QueueUrl=dlq_url,
                MaxNumberOfMessages=min(10, max_scan - scanned),
                VisibilityTimeout=hold_s,
                WaitTimeSeconds=1,
                AttributeNames=["All"],
            )
            messages = response.get("Messages", [])
            repeats.extend(m for m in messages if m["MessageId"] in seen)
            batch = [m for m in messages if m["MessageId"] not in seen]
            if not batch:
                empty_polls += 1
                continue
            empty_polls = 0
            for raw in batch:
                seen.add(raw["MessageId"])
                scanned += 1
                yield parse_message(raw)
    finally:
        for raw in repeats:
            _release(sqs_client, dlq_url, parse_message(raw))


def _release(sqs_client, dlq_url: str, message: DlqMessage) -> None:
    """Make a message we looked at but did not act on visible again now."""
    try:
        sqs_client.change_message_visibility(
            QueueUrl=dlq_url, ReceiptHandle=message.receipt_handle, VisibilityTimeout=0
        )
    except Exception as exc:
        logger.warning("dlq_release_failed", extra={"message_id": message.message_id, "error": repr(exc)})


def peek(sqs_client, dlq_url: str, limit: int = 20, hold_s: int = 30) -> list[DlqMessage]:
    """The first `limit` DLQ messages, released straight away so they are
    visible to the next listing/replay."""
    messages: list[DlqMessage] = []
    for message in _drain(sqs_client, dlq_url, hold_s=hold_s, max_scan=limit):
        messages.append(message)
    for message in messages:
        _release(sqs_client, dlq_url, message)
    return messages


def _matches(message: DlqMessage, object_key: str | None) -> bool:
    return object_key is None or object_key in message.object_keys


# ---------------------------------------------------------------------------
# Replay / purge
# ---------------------------------------------------------------------------


def replay(
    sqs_client,
    main_url: str,
    dlq_url: str,
    *,
    object_key: str | None = None,
    limit: int | None = None,
    hold_s: int = DEFAULT_HOLD_S,
    max_scan: int = DEFAULT_MAX_SCAN,
) -> DlqResult:
    """Moves matching DLQ messages back to the main queue (send, then delete)."""
    from app.doc_status import STATUS_UPLOADED, update_status_if_exists

    result = DlqResult()
    unmatched: list[DlqMessage] = []
    for message in _drain(sqs_client, dlq_url, hold_s=hold_s, max_scan=max_scan):
        if not _matches(message, object_key) or (limit is not None and result.matched >= limit):
            unmatched.append(message)
            result.skipped += 1
            continue
        result.matched += 1
        try:
            sqs_client.send_message(QueueUrl=main_url, MessageBody=message.body)
        except Exception as exc:
            result.errors.append(f"{message.message_id}: send failed: {exc!r}")
            _release(sqs_client, dlq_url, message)
            continue
        try:
            sqs_client.delete_message(QueueUrl=dlq_url, ReceiptHandle=message.receipt_handle)
        except Exception as exc:
            # Sent but not removed: it will be replayed twice. Idempotent
            # pipeline, so say so and move on.
            result.errors.append(f"{message.message_id}: sent but delete from DLQ failed: {exc!r}")
        result.done += 1
        DLQ_MESSAGES_REPLAYED.inc()
        for key in message.created_keys:
            result.object_keys.append(key)
            try:
                update_status_if_exists(key, STATUS_UPLOADED, detail="Re-queued from the dead-letter queue")
            except Exception:
                logger.exception("dlq_replay_status_update_failed", extra={"object_key": key})
        logger.info(
            "dlq_message_replayed",
            extra={"message_id": message.message_id, "object_keys": message.object_keys},
        )
    for message in unmatched:
        _release(sqs_client, dlq_url, message)
    return result


def purge(
    sqs_client,
    dlq_url: str,
    *,
    object_key: str | None = None,
    limit: int | None = None,
    hold_s: int = DEFAULT_HOLD_S,
    max_scan: int = DEFAULT_MAX_SCAN,
) -> DlqResult:
    """Deletes matching DLQ messages for good - the decision "this paper is
    not going to be ingested". Documents that were still waiting on the
    message are marked failed (never one that already finished)."""
    from app.doc_status import (
        STATUS_DELETED,
        STATUS_DONE,
        STATUS_DUPLICATE,
        STATUS_FAILED,
        STATUS_SUPERSEDED,
        get_document_by_object_key,
        update_status_if_exists,
    )

    finished = {STATUS_DONE, STATUS_DELETED, STATUS_DUPLICATE, STATUS_SUPERSEDED}
    result = DlqResult()
    unmatched: list[DlqMessage] = []
    for message in _drain(sqs_client, dlq_url, hold_s=hold_s, max_scan=max_scan):
        if not _matches(message, object_key) or (limit is not None and result.matched >= limit):
            unmatched.append(message)
            result.skipped += 1
            continue
        result.matched += 1
        try:
            sqs_client.delete_message(QueueUrl=dlq_url, ReceiptHandle=message.receipt_handle)
        except Exception as exc:
            result.errors.append(f"{message.message_id}: delete failed: {exc!r}")
            _release(sqs_client, dlq_url, message)
            continue
        result.done += 1
        DLQ_MESSAGES_PURGED.inc()
        for key in message.created_keys:
            result.object_keys.append(key)
            try:
                document = get_document_by_object_key(key)
                if document is not None and document.status not in finished:
                    update_status_if_exists(
                        key, STATUS_FAILED, detail="Abandoned: removed from the dead-letter queue by an administrator"
                    )
            except Exception:
                logger.exception("dlq_purge_status_update_failed", extra={"object_key": key})
        logger.warning(
            "dlq_message_purged", extra={"message_id": message.message_id, "object_keys": message.object_keys}
        )
    for message in unmatched:
        _release(sqs_client, dlq_url, message)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _urls(sqs_client) -> tuple[str, str]:
    main_url = get_queue_url(sqs_client, settings.sqs_queue_name)
    dlq_url = get_queue_url(sqs_client, settings.sqs_dlq_name)
    if main_url is None or dlq_url is None:
        raise SystemExit(
            f"queue not found (main={settings.sqs_queue_name!r} -> {main_url}, dlq={settings.sqs_dlq_name!r} -> {dlq_url})"
        )
    return main_url, dlq_url


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m app.dlq", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="main queue and dead-letter queue depth")
    p = sub.add_parser("list", help="show what is in the dead-letter queue")
    p.add_argument("--limit", type=int, default=20)
    for name, helptext in (("replay", "move messages back to the main queue"), ("purge", "delete messages for good")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--object-key", default=None, help="only messages for this S3 object key")
        p.add_argument("--limit", type=int, default=None, help="act on at most this many messages")
        if name == "purge":
            p.add_argument("--yes", action="store_true", help="required: purge is not reversible")
    return parser


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv()
    args = build_parser().parse_args(argv)
    sqs_client = build_sqs_client()
    main_url, dlq_url = _urls(sqs_client)

    if args.command == "status":
        print(json.dumps({"main": queue_depths(sqs_client, main_url), "dlq": queue_depths(sqs_client, dlq_url)}, indent=2))
        return 0
    if args.command == "list":
        messages = peek(sqs_client, dlq_url, limit=args.limit)
        print(json.dumps([m.public() for m in messages], indent=2))
        return 0
    if args.command == "purge" and not args.yes:
        print("purge permanently deletes messages; re-run with --yes to confirm", file=sys.stderr)
        return 2
    if args.command == "replay":
        result = replay(sqs_client, main_url, dlq_url, object_key=args.object_key, limit=args.limit)
    else:
        result = purge(sqs_client, dlq_url, object_key=args.object_key, limit=args.limit)
    print(json.dumps(asdict(result), indent=2))
    return 1 if result.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
