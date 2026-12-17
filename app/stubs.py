"""A stand-in for the OpenAI client, used only for load testing
(STUB_EXTERNALS=true - see docker-compose.loadtest.yml).

Why it exists: a load test through the real OpenAI API measures OpenAI's
latency and costs real money, and its rate limits end the test long before
this service's own limits are reached. What we want to find is where
*PaperParser* runs out - the thread pool, the Postgres pool, the CPU spent on
sparse embedding and reranking, Qdrant - so the model call is replaced by a
sleep with a realistic latency distribution, and everything else (hybrid
retrieval, the cross-encoder reranker, Postgres, caching, auth, streaming)
runs for real.

Fidelity, by design:
- Latency: normally distributed around a configurable mean (STUB_*_MS) with
  jitter, like a real provider; streamed answers have a time-to-first-token
  and a per-token delay.
- Usage: `usage` is filled in (≈4 characters per token) so the cost and
  prompt-cache metrics, and the cost SLOs, behave as in production.
- Shapes: every call type the pipeline makes gets a response that passes its
  own validation (grounded answer, faithfulness verdict, entities,
  relations, ...).
- Embeddings are deterministic pseudo-random unit vectors derived from the
  text, so the same text always embeds the same way (indexing and querying
  agree) but similarity is meaningless. Lexical (SPLADE) retrieval and the
  reranker still find relevant text; load-test queries are written from the
  corpus so they do.

None of this is ever used unless the setting is on, and the process says so
loudly at start-up and in the `paperparser_stub_externals_enabled` gauge.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from types import SimpleNamespace

from app.config import settings

_NATIVE_EMBEDDING_DIMS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}

_FILLER = (
    "the proposed approach reports consistent improvements over the baseline across the evaluated "
    "benchmarks while keeping inference cost comparable and the ablation study attributes most of the "
    "gain to the retrieval component rather than to model scale"
).split()

_LAST_INPUT_RE = re.compile(r"Last user input:\s*(.+)\s*$", re.DOTALL)


def _tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _sleep_ms(mean_ms: float) -> None:
    if mean_ms <= 0:
        return
    jitter = max(0.0, settings.stub_latency_jitter)
    delay = max(0.0, random.gauss(mean_ms, mean_ms * jitter)) / 1000.0
    time.sleep(delay)


def _prompt_text(messages: list[dict]) -> str:
    return "\n".join(str(m.get("content", "")) for m in messages or [])


def _answer_words(count: int) -> list[str]:
    return [_FILLER[i % len(_FILLER)] for i in range(count)]


def _json_for(prompt: str) -> dict:
    """The JSON body a real model would return for whichever pipeline step
    produced `prompt`, recognised by wording unique to each template."""
    if "strict faithfulness judge" in prompt:
        return {"faithful": "yes", "explanation": "Stub judge: every claim is treated as supported."}
    if '"used_blocks"' in prompt:
        return {
            "reasoning": "Stub: block 1 is the most relevant.",
            "answer": "According to the retrieved context [1], " + " ".join(_answer_words(settings.stub_answer_tokens)) + ".",
            "used_blocks": [1],
        }
    if '"relations"' in prompt:
        return {"relations": [{"relation": "uses", "target_entity": "stub method", "target_entity_type": "method"}]}
    if '"strategies"' in prompt:
        return {"tools": ["stub tool"], "technologies": ["stub technology"], "strategies": ["stub strategy"]}
    if '"target_entity"' in prompt:
        return {"target_entity": "stub method", "relation": None}
    return {}


def _text_for(prompt: str) -> str:
    match = _LAST_INPUT_RE.search(prompt)
    if match:  # query rewrite: "return it unchanged" is a legitimate answer
        return match.group(1).strip()
    if "NOT_APPLICABLE" in prompt:
        return "NOT_APPLICABLE"
    return "Stub description of the supplied content."


def _chat_response(model: str, content: str, prompt: str):
    usage = SimpleNamespace(
        prompt_tokens=_tokens(prompt),
        completion_tokens=_tokens(content),
        prompt_tokens_details=SimpleNamespace(cached_tokens=0),
    )
    message = SimpleNamespace(content=content, tool_calls=None, role="assistant")
    return SimpleNamespace(model=model, usage=usage, choices=[SimpleNamespace(message=message, finish_reason="stop")])


def _stream(model: str, prompt: str):
    """Chunks shaped like openai's streaming events: content deltas, then a
    final chunk with `usage` and no choices (stream_options.include_usage)."""
    _sleep_ms(settings.stub_stream_ttft_ms)
    words = ["According to the retrieved context [1], "] + [w + " " for w in _answer_words(settings.stub_answer_tokens)]
    emitted = ""
    for index, word in enumerate(words):
        if index:
            _sleep_ms(settings.stub_stream_token_ms)
        emitted += word
        delta = SimpleNamespace(content=word)
        yield SimpleNamespace(model=model, usage=None, choices=[SimpleNamespace(delta=delta, finish_reason=None)])
    usage = SimpleNamespace(
        prompt_tokens=_tokens(prompt),
        completion_tokens=_tokens(emitted),
        prompt_tokens_details=SimpleNamespace(cached_tokens=0),
    )
    yield SimpleNamespace(model=model, usage=usage, choices=[])


class _Completions:
    def create(self, **kwargs):
        model = kwargs.get("model", settings.openai_chat_model)
        prompt = _prompt_text(kwargs.get("messages"))
        if kwargs.get("stream"):
            return _stream(model, prompt)
        is_json = (kwargs.get("response_format") or {}).get("type") == "json_object"
        body = _json_for(prompt) if is_json else None
        # A judge call is a short classification; a generation writes an answer.
        scale = 0.5 if is_json and "faithful" in body else 1.0
        _sleep_ms(settings.stub_chat_latency_ms * scale)
        content = json.dumps(body) if is_json else _text_for(prompt)
        return _chat_response(model, content, prompt)


class _Embeddings:
    @staticmethod
    def _vector(text: str, dims: int) -> list[float]:
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8", "ignore")).digest()[:8], "big")
        rng = random.Random(seed)
        raw = [rng.gauss(0.0, 1.0) for _ in range(dims)]
        norm = sum(x * x for x in raw) ** 0.5 or 1.0
        return [x / norm for x in raw]

    def create(self, **kwargs):
        model = kwargs.get("model") or settings.openai_embedding_model
        inputs = kwargs.get("input") or []
        if isinstance(inputs, str):
            inputs = [inputs]
        dims = kwargs.get("dimensions") or _NATIVE_EMBEDDING_DIMS.get(model, 1536)
        _sleep_ms(settings.stub_embedding_latency_ms)
        data = [SimpleNamespace(embedding=self._vector(text, dims), index=i) for i, text in enumerate(inputs)]
        usage = SimpleNamespace(prompt_tokens=sum(_tokens(t) for t in inputs), completion_tokens=0, total_tokens=0)
        return SimpleNamespace(model=model, data=data, usage=usage)


class StubOpenAI:
    """Just enough of openai.OpenAI for this code base: chat.completions.create
    and embeddings.create."""

    def __init__(self):
        self.chat = SimpleNamespace(completions=_Completions())
        self.embeddings = _Embeddings()
