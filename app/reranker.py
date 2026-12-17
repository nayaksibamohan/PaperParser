"""Cross-encoder reranking stage, applied after RRF fusion narrows the
candidate pool. RRF alone only fuses two first-stage rankings; a
cross-encoder jointly scores (query, chunk) pairs directly and is
consistently more precise at this second stage, at the cost of being far
too slow to run over the whole collection.

The cross-encoder's raw output is an unbounded logit, not a percentage, so
it isn't directly comparable to a "75%" threshold. We pass it through a
sigmoid to get a 0-1 relevance score - ms-marco-style cross-encoders are
trained on a binary relevant/not-relevant objective, so this is the
standard way to read their output as a relevance probability. That
normalized score is what generation.answer_question thresholds against to
decide whether to answer or say "not found".

RERANK_MODEL (settings.rerank_model) is swappable for a smaller cross-encoder
if per-request rerank latency needs to come down further; settings.rerank_quantize
(default on) additionally applies dynamic int8 quantization
to the loaded model's linear layers, which speeds up CPU
inference (the common case here - reranking has no GPU dependency elsewhere
in this pipeline) with typically negligible accuracy impact for a
classification-style cross-encoder head.
"""

import math
import time
from functools import lru_cache

from prometheus_client import Histogram
from sentence_transformers import CrossEncoder

from app.concurrency import cpu_bulkhead
from app.config import settings
from app import telemetry
from app.logging_config import get_logger
from app.retrieval import RetrievedChunk

logger = get_logger(__name__)

RERANK_LATENCY = Histogram(
    "paperparser_rerank_latency_seconds", "Latency of the cross-encoder rerank() call"
)

RERANK_MODEL_LOAD_LATENCY = Histogram(
    "paperparser_rerank_model_load_seconds", "One-time latency to load the cross-encoder model"
)


def _maybe_quantize(model: CrossEncoder) -> CrossEncoder:
    if not settings.rerank_quantize:
        return model
    try:
        import torch

        if str(getattr(model, "device", "cpu")) != "cpu":
            # Dynamic quantization (torch.quantization.quantize_dynamic) only
            # supports CPU execution; skip it if the model landed on a GPU.
            return model
        # Quantize the Linear layers in place instead of assigning a new
        # module to model.model. In sentence-transformers 5.x CrossEncoder is
        # itself an nn.Module pipeline and `model.model = ...` replaces the
        # wrapper module its forward() calls, so the raw HF model receives the
        # tokenizer's BatchEncoding as input_ids and predict() crashes with
        # "TypeError: list indices must be integers or slices, not tuple".
        # In-place quantization leaves that structure intact; it also works on
        # 3.x, where CrossEncoder is a plain class holding the HF model.
        target = model if isinstance(model, torch.nn.Module) else model.model
        torch.quantization.quantize_dynamic(target, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
        logger.info("reranker_model_quantized", extra={"model": settings.rerank_model})
    except Exception:
        # Quantization is a best-effort speed optimization; if the installed
        # torch/transformers version doesn't support it cleanly, fall back
        # to the unquantized model rather than breaking reranking entirely.
        logger.exception("reranker_quantization_failed_falling_back_to_unquantized")
    return model


def _load_working_model(model_id: str) -> CrossEncoder:
    """Loads the cross-encoder, quantizes it, then runs one tiny predict() to
    prove the result actually works. Quantization swaps out model.model, and
    with some sentence-transformers/transformers version combinations the
    swapped model loads fine but crashes on the first real predict() call
    (TypeError in modeling_bert), which used to surface as a 500 on the
    user's first question. If the check fails, reload without quantization:
    slower on CPU, but correct."""
    model = _maybe_quantize(CrossEncoder(model_id))
    if not settings.rerank_quantize:
        return model
    try:
        model.predict([("warm-up query", "warm-up passage")])
    except Exception:
        logger.exception("reranker_quantized_model_failed_check_reloading_unquantized")
        model = CrossEncoder(model_id)
    return model


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    logger.info("loading_reranker_model", extra={"model": settings.rerank_model})
    start = time.monotonic()
    model = _load_working_model(settings.rerank_model)
    RERANK_MODEL_LOAD_LATENCY.observe(time.monotonic() - start)
    return model


def load_reranker_model(model_id: str) -> CrossEncoder:
    """Loads a specific reranker model/checkpoint outside the get_reranker()
    singleton, for comparing two candidates side by side (see
    eval/evaluate_comparative.py) without
    mutating the global settings.rerank_model the live /search and /ask
    handlers depend on. model_id can be a Hugging Face hub id (like
    settings.rerank_model normally is) or a local checkpoint directory
    (e.g. one produced by eval/finetune_reranker.py) - CrossEncoder() treats
    both identically, so no separate loading path is needed for a finetuned
    checkpoint.
    """
    return _load_working_model(model_id)


def _sigmoid(x: float) -> float:
    # Numerically stable form; avoids OverflowError from math.exp on
    # extreme logits in either direction.
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@telemetry.traced("rerank")
def rerank_with_model(
    model: CrossEncoder, query: str, candidates: list[RetrievedChunk], top_k: int | None = None
) -> list[RetrievedChunk]:
    """Scoring logic shared by rerank() (the live singleton path) and
    eval/evaluate_comparative.py (which loads two distinct models via
    load_reranker_model and can't use the get_reranker() singleton for
    either of them)."""
    if not candidates:
        return []
    top_k = top_k or settings.rerank_top_k
    telemetry.set_attributes(**{"rerank.candidates": len(candidates), "rerank.top_k": top_k})
    pairs = [(query, candidate.text) for candidate in candidates]
    # CPU-bound: only as many of these at once as there are cores (see
    # app.concurrency). The latency histogram times the inference itself, not
    # the wait for a slot - that has its own metric.
    with cpu_bulkhead("rerank"):
        start = time.monotonic()
        raw_scores = model.predict(pairs)
        RERANK_LATENCY.observe(time.monotonic() - start)

    scored_candidates = sorted(zip(candidates, raw_scores), key=lambda pair: pair[1], reverse=True)
    reranked = []
    for chunk, raw_score in scored_candidates[:top_k]:
        chunk.score = _sigmoid(float(raw_score))
        reranked.append(chunk)
    return reranked


def rerank(query: str, candidates: list[RetrievedChunk], top_k: int | None = None) -> list[RetrievedChunk]:
    return rerank_with_model(get_reranker(), query, candidates, top_k)
