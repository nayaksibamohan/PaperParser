"""app.http_metrics: per-route request counts/latency, saturation gauges, and
(app.stubs) the load-test stand-in for OpenAI."""

import dataclasses
import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from starlette.responses import StreamingResponse

from app import http_metrics, stubs
from app.config import settings
from app.http_metrics import HttpMetricsMiddleware


def _value(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


def _requests(route, status, method="GET"):
    return _value("paperparser_http_requests_total", method=method, route=route, status=str(status))


@pytest.fixture
def client():
    app = FastAPI()
    app.add_middleware(HttpMetricsMiddleware)

    @app.get("/hm/items/{item_id}")
    def get_item(item_id: str):
        return {"id": item_id}

    @app.get("/hm/boom")
    def boom():
        raise RuntimeError("handler bug")

    @app.get("/hm/stream")
    def stream():
        return StreamingResponse(iter([b"a", b"b", b"c"]), media_type="text/plain")

    @app.get("/metrics")
    def metrics():
        return {"scraped": True}

    return TestClient(app, raise_server_exceptions=False)


def test_requests_are_labelled_by_route_template_not_raw_path(client):
    before = _requests("/hm/items/{item_id}", 200)
    for item_id in ("a", "b", "c"):
        assert client.get(f"/hm/items/{item_id}").status_code == 200
    # One series for the template - not one per id (unbounded cardinality).
    assert _requests("/hm/items/{item_id}", 200) == before + 3
    assert _value("paperparser_http_request_duration_seconds_count", method="GET", route="/hm/items/{item_id}") >= 3


def test_unmatched_paths_share_one_label(client):
    before = _requests("unmatched", 404)
    client.get("/hm/nope-1")
    client.get("/hm/nope-2")
    assert _requests("unmatched", 404) == before + 2


def test_an_exception_before_any_response_counts_as_500(client):
    before = _requests("/hm/boom", 500)
    assert client.get("/hm/boom").status_code == 500
    assert _requests("/hm/boom", 500) == before + 1


def test_streaming_responses_are_counted_with_their_status(client):
    before = _requests("/hm/stream", 200)
    assert client.get("/hm/stream").text == "abc"
    assert _requests("/hm/stream", 200) == before + 1


def test_the_metrics_endpoint_is_not_measured_and_in_flight_returns_to_zero(client):
    before = _requests("/metrics", 200)
    assert client.get("/metrics").json() == {"scraped": True}
    assert _requests("/metrics", 200) == before
    client.get("/hm/items/x")
    assert _value("paperparser_http_requests_in_flight") == 0


def test_threadpool_saturation_is_sampled(client):
    client.get("/hm/items/x")
    assert _value("paperparser_threadpool_total_tokens") > 0
    assert _value("paperparser_threadpool_borrowed_tokens") >= 0


def test_db_pool_gauges_sum_over_engines(monkeypatch):
    from app import db

    class Pool:
        def __init__(self, out, size, overflow):
            self._out, self._size, self._max_overflow = out, size, overflow

        def checkedout(self):
            return self._out

        def size(self):
            return self._size

    engines = {"a": SimpleNamespace(pool=Pool(3, 5, 10)), "b": SimpleNamespace(pool=Pool(1, 5, 10))}
    monkeypatch.setattr(db, "_engines", engines)
    assert _value("paperparser_db_pool_checked_out") == 4
    assert _value("paperparser_db_pool_capacity") == 30


# --------------------------------------------------------------------------- #
# app.stubs
# --------------------------------------------------------------------------- #


@pytest.fixture
def fast_stub(monkeypatch):
    monkeypatch.setattr(
        stubs,
        "settings",
        dataclasses.replace(
            settings,
            stub_chat_latency_ms=0.0,
            stub_embedding_latency_ms=0.0,
            stub_stream_ttft_ms=0.0,
            stub_stream_token_ms=0.0,
            stub_answer_tokens=12,
        ),
    )
    return stubs.StubOpenAI()


def _chat(client, prompt, **kwargs):
    return client.chat.completions.create(
        model="gpt-4o-mini", messages=[{"role": "user", "content": prompt}], **kwargs
    )


def test_stub_grounded_answer_passes_the_real_schema(fast_stub):
    from app.openai_client import GroundedAnswer
    from app.prompts import GROUNDED_ANSWER

    prompt = GROUNDED_ANSWER.render(defense="d", context="[1] some context", question="What is X?")
    response = _chat(fast_stub, prompt, response_format={"type": "json_object"})
    parsed = GroundedAnswer.model_validate(json.loads(response.choices[0].message.content))
    assert parsed.used_blocks == [1] and parsed.answer
    assert response.usage.prompt_tokens > 0 and response.usage.completion_tokens > 0
    assert response.usage.prompt_tokens_details.cached_tokens == 0  # cost/prompt-cache code reads this


def test_stub_judge_relations_and_entities_match_their_prompts(fast_stub):
    from app.prompts import ENTITY_EXTRACTION, FAITHFULNESS_JUDGE, RELATION_EXTRACTION

    judge = FAITHFULNESS_JUDGE.render(defense="d", context="c", answer="a")
    assert json.loads(_chat(fast_stub, judge, response_format={"type": "json_object"}).choices[0].message.content)[
        "faithful"
    ] == "yes"

    relations = RELATION_EXTRACTION.render(defense="d", chunk="text")
    body = json.loads(_chat(fast_stub, relations, response_format={"type": "json_object"}).choices[0].message.content)
    assert body["relations"][0]["relation"] == "uses"

    entities = ENTITY_EXTRACTION.render(defense="d")
    body = json.loads(_chat(fast_stub, entities, response_format={"type": "json_object"}).choices[0].message.content)
    assert set(body) == {"tools", "technologies", "strategies"}


def test_stub_query_rewrite_returns_the_latest_question(fast_stub):
    from app.prompts import QUERY_REWRITE

    prompt = QUERY_REWRITE.render(defense="d", conversation="user: hi", latest_question="How big is the model?")
    assert _chat(fast_stub, prompt).choices[0].message.content == "How big is the model?"


def test_stub_stream_has_content_deltas_then_a_usage_only_chunk(fast_stub):
    chunks = list(_chat(fast_stub, "q", stream=True, stream_options={"include_usage": True}))
    *content, final = chunks
    assert all(c.choices and c.choices[0].delta.content for c in content)
    assert final.choices == [] and final.usage.completion_tokens > 0  # exactly what _emit expects


def test_stub_embeddings_are_deterministic_unit_vectors_of_the_requested_size(fast_stub):
    first = fast_stub.embeddings.create(model="text-embedding-3-small", input=["alpha", "beta"], dimensions=64)
    again = fast_stub.embeddings.create(model="text-embedding-3-small", input=["alpha"], dimensions=64)
    assert first.data[0].embedding == again.data[0].embedding  # same text, same vector
    assert first.data[0].embedding != first.data[1].embedding
    assert len(first.data[0].embedding) == 64
    assert abs(sum(x * x for x in first.data[0].embedding) - 1.0) < 1e-9
    assert len(fast_stub.embeddings.create(model="text-embedding-3-small", input=["x"]).data[0].embedding) == 1536
