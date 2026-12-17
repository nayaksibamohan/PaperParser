"""Assembles retrieved context (+ optional structured table result) into a
grounded answer with citations. This is the "generator" half of RAG that
the original project never implemented - test-query.py only ever printed
raw retrieved chunks.

Chunks are also gated on a minimum relevance score (app.reranker normalizes
the cross-encoder score to 0-1) before they're allowed into the prompt at
all: retrieval/reranking always return the *best available* candidates even
when nothing in the collection is actually relevant, so without this gate
an off-topic question would still get "context" and rely purely on the LLM
choosing to say "I don't know". This makes that a deterministic check
instead of a hope.

judge_faithfulness (LLM-as-judge) is called on every generated answer
when settings.enable_faithfulness_judge is set (default True): a "no"
verdict replaces the answer with a clear "could not be verified" message
rather than serving a self-reported-faithful-but-actually-unfaithful answer,
closing the gap where the judge existed but was never wired into the live
request path.

answer_question returns a 5-tuple ending in `reasoning`: the model's own
chain-of-thought about which context blocks it used, requested via
app.prompts.GROUNDED_ANSWER and captured structurally (not just prompted
for and then discarded) so it's actually inspectable rather than only ever
existing inside the model's own hidden generation process.

judge_comparative is a separate AI-as-judge call for A/B-testing two
candidate answers to the same question head-to-head - see
eval/evaluate_comparative.py - as opposed to judge_faithfulness's pointwise
"is this one answer OK" check.
"""
import json

from app.config import settings
from app import telemetry
from app.logging_config import get_logger
from app.metrics import FAITHFULNESS_JUDGMENTS
from app.openai_client import chat_completion_with_fallback, generate_grounded_answer
from app.prompts import (
    COMPARATIVE_JUDGE,
    FAITHFULNESS_JUDGE,
    PROMPT_INJECTION_DEFENSE_INSTRUCTION,
    wrap_untrusted,
)
from app.retrieval import RetrievedChunk
from app.schemas import Citation, TableCitation
from app.tables import TableAnswer

logger = get_logger(__name__)

NOT_FOUND_MESSAGE = "I don't have enough relevant information in the indexed papers to answer this question."
FAITHFULNESS_CHECK_FAILED_MESSAGE = (
    "The generated answer could not be verified as faithful to the source material, so it has "
    "been withheld. Please review the citations below to check the source directly."
)


def filter_relevant_chunks(chunks: list[RetrievedChunk], relevance_threshold: float | None = None) -> list[RetrievedChunk]:
    """Shared relevance-threshold gate: retrieval/reranking always
    return the *best available* candidates even when nothing in the
    collection is actually relevant, so this makes "is it actually relevant"
    a deterministic check instead of a hope. Used by both answer_question
    (below) and api.py's /ask/stream handler, which previously duplicated
    this exact logic inline instead of sharing it."""
    threshold = settings.relevance_score_threshold if relevance_threshold is None else relevance_threshold
    relevant = [c for c in chunks if c.score >= threshold]
    dropped_count = len(chunks) - len(relevant)
    if dropped_count:
        logger.info(
            "chunks_dropped_below_relevance_threshold",
            extra={"dropped_count": dropped_count, "kept_count": len(relevant), "threshold": threshold},
        )
    return relevant


@telemetry.traced("generation.answer")
def answer_question(
    question: str,
    chunks: list[RetrievedChunk],
    table_answer: TableAnswer | None,
    relevance_threshold: float | None = None,
):
    relevant_chunks = filter_relevant_chunks(chunks, relevance_threshold)
    telemetry.set_attributes(
        **{"generation.chunks_retrieved": len(chunks), "generation.chunks_relevant": len(relevant_chunks)}
    )

    context_blocks: list[str] = []
    block_sources: list[Citation] = []

    for chunk in relevant_chunks:
        context_blocks.append(chunk.text)
        block_sources.append(
            Citation(
                filename=chunk.filename,
                paper_title=chunk.paper_title,
                page_number=chunk.page_number,
                chunk_id=chunk.child_id,
                score=chunk.score,
                language=chunk.language,
            )
        )

    table_citation = None
    if table_answer is not None:
        table_summary = (
            f"Structured table query result. Columns: {table_answer.columns}. "
            f"Rows: {table_answer.rows[:20]}"
        )
        context_blocks.append(table_summary)
        table_citation = TableCitation(
            sql=table_answer.sql,
            columns=table_answer.columns,
            rows=[list(row) for row in table_answer.rows[:50]],
        )

    if not context_blocks:
        return NOT_FOUND_MESSAGE, [], table_citation, None, ""

    result = generate_grounded_answer(question, context_blocks)
    if result.get("error"):
        # A failure message, not an answer: no citations (nothing was actually
        # drawn from those blocks) and no faithfulness judge (it would only
        # grade the error text, and could replace it with a misleading
        # "could not be verified as faithful" message).
        logger.warning("grounded_generation_failed", extra={"error": result["error"]})
        return result.get("answer", ""), [], table_citation, None, ""
    answer = result.get("answer", "")
    reasoning = result.get("reasoning", "")
    used_blocks = result.get("used_blocks", [])

    used_citations = [block_sources[i - 1] for i in used_blocks if 1 <= i <= len(block_sources)]
    if not used_citations:
        used_citations = block_sources

    faithfulness = None
    if settings.enable_faithfulness_judge:
        faithfulness = _judge_and_maybe_withhold(question, answer, context_blocks)
        telemetry.set_attributes(**{"generation.faithfulness": faithfulness})
        if faithfulness == "no":
            answer = FAITHFULNESS_CHECK_FAILED_MESSAGE

    return answer, used_citations, table_citation, faithfulness, reasoning


def _judge_and_maybe_withhold(question: str, answer: str, context_blocks: list[str]) -> str | None:
    try:
        judgment = judge_faithfulness(answer, context_blocks)
    except Exception:
        logger.exception("faithfulness_judge_call_failed", extra={"question": question})
        return None

    verdict = judgment.get("faithful")
    FAITHFULNESS_JUDGMENTS.labels(verdict=verdict or "unknown").inc()
    if verdict == "no":
        logger.warning(
            "answer_failed_faithfulness_check",
            extra={"question": question, "explanation": judgment.get("explanation", "")},
        )
    return verdict


def _judge_faithfulness_call(prompt: str):
    return chat_completion_with_fallback(
        "faithfulness_judge",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0,
    )


def judge_faithfulness(answer: str, context_blocks: list[str]) -> dict:
    """LLM-as-judge check for whether `answer` stays grounded in
    `context_blocks`. Uses a classification scale (yes/no/partially) rather
    than a continuous score, because LLM judges are more consistent
    at discrete classification than at estimating a continuous 0-1 quality
    score. Prompt text lives in app.prompts.FAITHFULNESS_JUDGE.

    context_blocks are the same paper-derived chunk text every other prompt
    in the pipeline treats as untrusted (prompt-injection defense) -
    wrapped and defended here too, since this was the one prompt in the
    catalog that fed untrusted content in unwrapped.
    """
    numbered_context = "\n\n".join(f"[{i + 1}] {block}" for i, block in enumerate(context_blocks))
    prompt = FAITHFULNESS_JUDGE.render(
        defense=PROMPT_INJECTION_DEFENSE_INSTRUCTION,
        context=wrap_untrusted(numbered_context),
        answer=answer,
    )

    response = _judge_faithfulness_call(prompt)
    result = json.loads(response.choices[0].message.content)

    if result.get("faithful") not in ("yes", "no", "partially"):
        logger.warning("faithfulness_judge_returned_unexpected_label", extra={"result": result})

    return result


def judge_comparative(question: str, answer_a: str, answer_b: str) -> dict:
    """LLM-as-judge pairwise comparison between two candidate answers
    to the same question, used by eval/evaluate_comparative.py to A/B-test
    two pipeline configurations (e.g. two reranker models) head-to-head
    instead of only ever scoring one configuration in isolation.

    Callers should invoke this twice per comparison with the candidate order
    swapped and only trust a decisive winner if both orders agree - pairwise
    judges are subject to position bias, so a single-order call alone
    isn't reliable evidence of which candidate is actually better.
    """
    prompt = COMPARATIVE_JUDGE.render(
        defense=PROMPT_INJECTION_DEFENSE_INSTRUCTION,
        question=question,
        answer_a=wrap_untrusted(answer_a),
        answer_b=wrap_untrusted(answer_b),
    )
    response = chat_completion_with_fallback(
        "comparative_judge",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    result = json.loads(response.choices[0].message.content)

    if result.get("winner") not in ("a", "b", "tie"):
        logger.warning("comparative_judge_returned_unexpected_label", extra={"result": result})

    return result
