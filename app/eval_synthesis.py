"""AI-powered eval-data synthesis:
generates (question, expected-answer) pairs straight from already-ingested
chunk text, so the eval set can grow automatically instead of staying a
small, fixed, hand-written seed set (reliably detecting a ~10% quality difference
takes on the order of 100 examples - far beyond what a
handful of hand-written queries can support).

This module holds the reusable, testable core (`generate_qa_pairs`,
`synthesize_for_texts`) used by both:
- worker.py, which calls `synthesize_for_texts` on a sample of each newly
  ingested paper's own chunks and appends the result to eval_dataset.json,
  so the eval set grows with every ingestion instead of requiring someone to
  remember to run a separate script.
- eval/synthesize_eval_set.py, a standalone CLI that does the same thing
  retroactively across an entire already-populated Qdrant collection.
"""

import json
import random
from pathlib import Path

from app.config import settings
from app.logging_config import get_logger
from app.openai_client import chat_completion_with_fallback

logger = get_logger(__name__)

_QA_SYNTHESIS_PROMPT = (
    "You are generating evaluation data for a RAG (retrieval-augmented generation) system that "
    "answers questions about research papers. Below is a single chunk of text extracted from one "
    "paper. Write 1 to 2 questions that are fully and unambiguously answerable using ONLY the "
    "information in this chunk - a reader with no other context should be able to answer them from "
    "this text alone. Do not write questions that require information outside this chunk. Also "
    "write a short (1-2 sentence) summary of what the expected answer should contain, grounded "
    "strictly in the chunk.\n\n"
    "Respond with a raw JSON object of exactly this shape: "
    '\'{"qa_pairs": [{"query": string, "expected_answer_summary": string}, ...]}\'.'
)

DEFAULT_EVAL_DATASET_PATH = str(Path(__file__).resolve().parent.parent / "eval" / "eval_dataset.json")


def call_qa_synthesis(prompt: str):
    return chat_completion_with_fallback(
        "eval_qa_synthesis",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.3,
    )


def generate_qa_pairs(chunk_text: str, paper_title: str, page_number: int) -> list[dict]:
    """Pure-ish function: generates eval-dataset-shaped QA pairs from one
    chunk. The caller fills in the real `filename` before appending to
    eval_dataset.json, since a chunk only carries its paper's title."""
    prompt = f"{_QA_SYNTHESIS_PROMPT}\n\nChunk (from paper \"{paper_title}\", page {page_number}):\n{chunk_text}"
    try:
        response = call_qa_synthesis(prompt)
        parsed = json.loads(response.choices[0].message.content)
    except Exception:
        logger.exception("eval_qa_synthesis_failed", extra={"paper_title": paper_title, "page_number": page_number})
        return []

    pairs = []
    for item in parsed.get("qa_pairs", []):
        query = item.get("query")
        summary = item.get("expected_answer_summary")
        if not query or not summary:
            continue
        pairs.append(
            {
                "query": query,
                "expected_answer_summary": summary,
                "filename": paper_title,
                "relevant_pages": [page_number],
            }
        )
    return pairs


def synthesize_for_texts(items: list[tuple[str, str, int]], filename: str | None = None) -> list[dict]:
    """items: list of (chunk_text, paper_title, page_number). Generates QA
    pairs for each and, if `filename` is given, overwrites each pair's
    `filename` field with it (the real source filename, as opposed to the
    human-readable paper_title used only in the prompt)."""
    entries: list[dict] = []
    for chunk_text, paper_title, page_number in items:
        pairs = generate_qa_pairs(chunk_text, paper_title, page_number)
        if filename:
            for pair in pairs:
                pair["filename"] = filename
        entries.extend(pairs)
    return entries


def sample_chunks(chunks: list[dict], samples_per_paper: int, seed: int | None = None) -> list[dict]:
    rng = random.Random(seed)
    return rng.sample(chunks, k=min(samples_per_paper, len(chunks)))


def append_to_eval_dataset(new_entries: list[dict], dataset_path: str = DEFAULT_EVAL_DATASET_PATH) -> int:
    """Appends new_entries to the eval dataset JSON file (read-modify-write).
    Not safe against concurrent writers (multiple worker replicas ingesting
    at once could race on this file) - acceptable for a single-worker dev/
    small-scale deployment; a real multi-replica deployment should route
    this through a proper datastore instead of a shared JSON file.
    """
    if not new_entries:
        return 0
    path = Path(dataset_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    existing.extend(new_entries)
    path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    logger.info(
        "eval_dataset_grown",
        extra={"added": len(new_entries), "total": len(existing), "dataset_path": str(path)},
    )
    return len(new_entries)


def synthesize_and_append_for_paper(filename: str, paper_title: str, chunks: list[dict]) -> int:
    """Convenience wrapper used by worker.py right after a successful
    ingest: samples settings.eval_synthesis_samples_per_paper chunks from
    the paper just indexed and appends synthesized QA pairs for them."""
    if not chunks:
        return 0
    sample = sample_chunks(chunks, settings.eval_synthesis_samples_per_paper)
    items = [(c.get("chunk_text", ""), paper_title, c.get("page_number")) for c in sample]
    new_entries = synthesize_for_texts(items, filename=filename)
    return append_to_eval_dataset(new_entries)
