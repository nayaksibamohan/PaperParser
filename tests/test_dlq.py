"""app.dlq: inspecting, replaying and purging the dead-letter queue, against an
in-memory stand-in for SQS."""

import itertools
import json

import pytest
from botocore.exceptions import ClientError

from app import dlq
from app.doc_status import (
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_UPLOADED,
    create_document,
    get_document_by_object_key,
    update_status,
)
from app.document_groups import create_document_group
from app.metrics import DLQ_MESSAGES_PURGED, DLQ_MESSAGES_REPLAYED, SQS_QUEUE_MESSAGES
from tests.conftest import reset_app_db

MAIN, DLQ = "url-main", "url-dlq"


class FakeSqs:
    """Just enough SQS: visible messages, in-flight messages (hidden until
    released or deleted) and queue attribute counts. Visibility timeouts are
    not simulated - a received message stays hidden until released."""

    def __init__(self):
        self.visible = {MAIN: [], DLQ: []}
        self.inflight = {}  # receipt handle -> (queue url, message)
        self.fail_send = False
        self._ids = itertools.count(1)
        self.names = {"pdf-processing-queue": MAIN, "pdf-processing-dlq": DLQ}

    # -- test helpers
    def put(self, queue, body, receive_count=5):
        n = next(self._ids)
        self.visible[queue].append(
            {
                "MessageId": f"id-{n}",
                "Body": body,
                "Attributes": {"ApproximateReceiveCount": str(receive_count), "SentTimestamp": "1700000000000"},
            }
        )

    def bodies(self, queue):
        return [m["Body"] for m in self.visible[queue]]

    # -- the SQS API used by app.dlq
    def get_queue_url(self, QueueName):
        if QueueName not in self.names:
            raise ClientError({"Error": {"Code": "AWS.SimpleQueueService.NonExistentQueue", "Message": ""}}, "GetQueueUrl")
        return {"QueueUrl": self.names[QueueName]}

    def receive_message(self, QueueUrl, MaxNumberOfMessages=1, **kwargs):
        taken, self.visible[QueueUrl] = self.visible[QueueUrl][:MaxNumberOfMessages], self.visible[QueueUrl][MaxNumberOfMessages:]
        out = []
        for message in taken:
            receipt = f"rh-{message['MessageId']}-{next(self._ids)}"
            self.inflight[receipt] = (QueueUrl, message)
            out.append({**message, "ReceiptHandle": receipt})
        return {"Messages": out}

    def send_message(self, QueueUrl, MessageBody):
        if self.fail_send:
            raise ConnectionError("sqs down")
        self.put(QueueUrl, MessageBody, receive_count=0)

    def delete_message(self, QueueUrl, ReceiptHandle):
        self.inflight.pop(ReceiptHandle)

    def change_message_visibility(self, QueueUrl, ReceiptHandle, VisibilityTimeout):
        if VisibilityTimeout == 0 and ReceiptHandle in self.inflight:
            queue, message = self.inflight.pop(ReceiptHandle)
            self.visible[queue].append(message)

    def get_queue_attributes(self, QueueUrl, AttributeNames):
        hidden = sum(1 for url, _ in self.inflight.values() if url == QueueUrl)
        return {
            "Attributes": {
                "ApproximateNumberOfMessages": str(len(self.visible[QueueUrl])),
                "ApproximateNumberOfMessagesNotVisible": str(hidden),
                "ApproximateNumberOfMessagesDelayed": "0",
            }
        }


def s3_event(key, event="ObjectCreated:Put") -> str:
    return json.dumps({"Records": [{"eventName": event, "s3": {"bucket": {"name": "b"}, "object": {"key": key}}}]})


@pytest.fixture
def sqs():
    reset_app_db()
    return FakeSqs()


def _failed_document(key):
    group = create_document_group(f"g-{key}", None, None, created_by="user-1")
    create_document(key, key, "user-1", document_group_id=group.id)
    update_status(key, STATUS_FAILED, detail="boom")


def test_parse_message_extracts_what_an_operator_needs():
    message = dlq.parse_message(
        {
            "MessageId": "m",
            "ReceiptHandle": "r",
            "Body": s3_event("a.pdf"),
            "Attributes": {"ApproximateReceiveCount": "5", "SentTimestamp": "1700000000000"},
        }
    )
    assert message.object_keys == ["a.pdf"]
    assert message.event_names == ["ObjectCreated:Put"]
    assert message.created_keys == ["a.pdf"]
    assert message.receive_count == 5
    assert message.sent_at.startswith("2023-11-14")
    assert "receipt_handle" not in message.public() and "body" not in message.public()


def test_unparseable_bodies_are_flagged_not_fatal():
    message = dlq.parse_message({"MessageId": "m", "ReceiptHandle": "r", "Body": "not json"})
    assert message.unparseable and message.object_keys == []


def test_peek_lists_messages_and_leaves_them_visible(sqs):
    sqs.put(DLQ, s3_event("a.pdf"))
    sqs.put(DLQ, s3_event("b.pdf"))

    messages = dlq.peek(sqs, DLQ, limit=10)

    assert sorted(k for m in messages for k in m.object_keys) == ["a.pdf", "b.pdf"]
    assert len(sqs.visible[DLQ]) == 2 and not sqs.inflight


def test_peek_respects_the_limit(sqs):
    for name in "abcde":
        sqs.put(DLQ, s3_event(f"{name}.pdf"))
    assert len(dlq.peek(sqs, DLQ, limit=3)) == 3
    assert len(sqs.visible[DLQ]) == 5


def test_replay_moves_messages_back_and_requeues_the_documents(sqs):
    _failed_document("a.pdf")
    _failed_document("b.pdf")
    sqs.put(DLQ, s3_event("a.pdf"))
    sqs.put(DLQ, s3_event("b.pdf"))
    before = DLQ_MESSAGES_REPLAYED._value.get()

    result = dlq.replay(sqs, MAIN, DLQ)

    assert result.done == 2 and result.errors == []
    assert sorted(json.loads(b)["Records"][0]["s3"]["object"]["key"] for b in sqs.bodies(MAIN)) == ["a.pdf", "b.pdf"]
    assert sqs.visible[DLQ] == [] and not sqs.inflight
    assert get_document_by_object_key("a.pdf").status == STATUS_UPLOADED
    assert DLQ_MESSAGES_REPLAYED._value.get() == before + 2


def test_replay_can_target_one_paper_and_leaves_the_rest(sqs):
    _failed_document("a.pdf")
    _failed_document("b.pdf")
    sqs.put(DLQ, s3_event("a.pdf"))
    sqs.put(DLQ, s3_event("b.pdf"))

    result = dlq.replay(sqs, MAIN, DLQ, object_key="b.pdf")

    assert result.done == 1 and result.skipped == 1
    assert len(sqs.bodies(MAIN)) == 1 and "b.pdf" in sqs.bodies(MAIN)[0]
    assert len(sqs.visible[DLQ]) == 1 and "a.pdf" in sqs.visible[DLQ][0]["Body"]  # released, not lost
    assert not sqs.inflight
    assert get_document_by_object_key("a.pdf").status == STATUS_FAILED


def test_replay_limit(sqs):
    for name in "abc":
        sqs.put(DLQ, s3_event(f"{name}.pdf"))
    result = dlq.replay(sqs, MAIN, DLQ, limit=2)
    assert result.done == 2 and len(sqs.visible[DLQ]) == 1 and len(sqs.visible[MAIN]) == 2


def test_replay_never_loses_a_message_when_sending_fails(sqs):
    _failed_document("a.pdf")
    sqs.put(DLQ, s3_event("a.pdf"))
    sqs.fail_send = True

    result = dlq.replay(sqs, MAIN, DLQ)

    assert result.done == 0 and len(result.errors) == 1
    assert len(sqs.visible[DLQ]) == 1 and sqs.visible[MAIN] == []
    assert get_document_by_object_key("a.pdf").status == STATUS_FAILED


def test_replay_does_not_touch_the_status_for_removal_events(sqs):
    _failed_document("a.pdf")
    sqs.put(DLQ, s3_event("a.pdf", event="ObjectRemoved:Delete"))

    dlq.replay(sqs, MAIN, DLQ)

    assert len(sqs.visible[MAIN]) == 1
    assert get_document_by_object_key("a.pdf").status == STATUS_FAILED


def test_purge_deletes_and_marks_waiting_documents_failed_but_never_finished_ones(sqs):
    group = create_document_group("g", None, None, created_by="user-1")
    create_document("waiting.pdf", "w", "user-1", document_group_id=group.id)  # still 'uploaded'
    create_document("finished.pdf", "f", "user-1", document_group_id=group.id)
    update_status("finished.pdf", STATUS_DONE)
    sqs.put(DLQ, s3_event("waiting.pdf"))
    sqs.put(DLQ, s3_event("finished.pdf"))
    before = DLQ_MESSAGES_PURGED._value.get()

    result = dlq.purge(sqs, DLQ)

    assert result.done == 2 and sqs.visible[DLQ] == [] and not sqs.inflight
    waiting = get_document_by_object_key("waiting.pdf")
    assert waiting.status == STATUS_FAILED and "Abandoned" in waiting.status_detail
    assert get_document_by_object_key("finished.pdf").status == STATUS_DONE
    assert DLQ_MESSAGES_PURGED._value.get() == before + 2


def test_purge_with_a_filter_leaves_other_messages(sqs):
    sqs.put(DLQ, s3_event("a.pdf"))
    sqs.put(DLQ, s3_event("b.pdf"))

    result = dlq.purge(sqs, DLQ, object_key="a.pdf")

    assert result.done == 1 and result.skipped == 1
    assert len(sqs.visible[DLQ]) == 1 and "b.pdf" in sqs.visible[DLQ][0]["Body"]


def test_queue_depths_and_the_gauges(sqs):
    sqs.put(DLQ, s3_event("a.pdf"))
    sqs.put(DLQ, s3_event("b.pdf"))
    sqs.put(MAIN, s3_event("c.pdf"))

    depths = dlq.publish_queue_depths(sqs, {"main": MAIN, "dlq": DLQ})

    assert depths == {
        "main": {"visible": 1, "in_flight": 0, "delayed": 0},
        "dlq": {"visible": 2, "in_flight": 0, "delayed": 0},
    }
    assert SQS_QUEUE_MESSAGES.labels(queue="dlq", state="visible")._value.get() == 2


def test_publishing_depths_never_raises(sqs, monkeypatch):
    def broken(*a, **k):
        raise ConnectionError("sqs down")

    monkeypatch.setattr(sqs, "get_queue_attributes", broken)
    assert dlq.publish_queue_depths(sqs, {"dlq": DLQ}) == {}


def test_get_queue_url_returns_none_for_a_missing_queue(sqs):
    assert dlq.get_queue_url(sqs, "pdf-processing-dlq") == DLQ
    assert dlq.get_queue_url(sqs, "no-such-queue") is None
