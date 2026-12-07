"""generation evaluation harness (faithfulness + citation accuracy). Each
pipeline stage gets its own evaluation, with an LLM judge scoring
faithfulness. evaluate_retrieval.py already checks whether the right
chunks come back; this checks the steps after that.

This now calls the exact same app.generation.answer_question production
code path /ask uses (including its own unconditional rerank + built-in
faithfulness judging), rather than a parallel implementation - the
previous version made reranking optional via a `--rerank` flag, but
answer_question's relevance threshold is calibrated for reranked (sigmoid-
normalized) scores, not raw RRF-fusion scores. Without reranking, every
chunk failed the threshold and every query silently produced 0 judged
results by default. Reranking is now unconditional, matching api.py's /ask
handler exactly, so this script can't drift out of sync with production
behavior the way the old parallel implementation did.

Usage:
    python eval/evaluate_generation.py [--dataset eval/eval_dataset.json] [--top-k 5]

Requires live OpenAI + Qdrant credentials to actually run, same as
evaluate_retrieval.py - `--help` works without them.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.generation import answer_question  # noqa: E402
from app.qdrant_store import get_qdrant_client  # noqa: E402
from app.reranker import rerank as rerank_fn  # noqa: E402
from app.retrieval import hybrid_search  # noqa: E402
from app.tables import answer_from_tables  # noqa: E402
from eval.eval_history import append_run, print_trend  # noqa: E402

RUBRIC_PATH = Path(__file__).parent / "rubric.json"


def _load_rubric() -> dict:
    if not RUBRIC_PATH.exists():
        return {}
    return json.loads(RUBRIC_PATH.read_text(encoding="utf-8"))


def evaluate_query(client, entry: dict, top_k: int) -> dict:
    query = entry["query"]
    filenames = [entry["filename"]]
    relevant_pages = set(entry.get("relevant_pages", []))

    chunks = hybrid_search(client, settings.qdrant_collection, query, filenames=filenames)
    chunks = rerank_fn(query, chunks, top_k=top_k)

    table_answer = answer_from_tables(query, filenames=filenames)
    answer, citations, table_citation, faithfulness, reasoning = answer_question(query, chunks, table_answer)

    if not citations:
        citation_accuracy = None
    elif not relevant_pages:
        citation_accuracy = None
    else:
        on_page = sum(1 for c in citations if c.page_number in relevant_pages)
        citation_accuracy = on_page / len(citations)

    return {
        "query": query,
        "answer": answer,
        "reasoning": reasoning,
        "faithful": faithfulness,
        "citation_count": len(citations),
        "citation_accuracy": citation_accuracy,
    }


def main() -> None:
    rubric = _load_rubric()
    faithfulness_metric = rubric.get("metrics", {}).get("generation faithfulness", {})
    citation_metric = rubric.get("metrics", {}).get("citation_accuracy", {})
    # generation faithfulness's rubric minimum acceptable is the qualitative
    # label "yes" (every judged answer should be faithful) - translated here
    # into a literal 100% "yes" rate default, per the rubric's own stated
    # business_meaning (an unfaithful answer is the system's highest-risk
    # failure mode), rather than inventing an untethered numeric default.
    default_min_faithfulness = 1.0 if faithfulness_metric.get("minimum_acceptable") == "yes" else 0.0
    default_min_citation_accuracy = float(citation_metric.get("minimum_acceptable", 0.0))

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(Path(__file__).parent / "eval_dataset.json"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--min-faithfulness-rate",
        type=float,
        default=default_min_faithfulness,
        help=f"Exit non-zero if the fraction of 'yes' judgments falls below this (rubric default: {default_min_faithfulness})",
    )
    parser.add_argument(
        "--min-citation-accuracy",
        type=float,
        default=default_min_citation_accuracy,
        help=f"Exit non-zero if average citation accuracy falls below this (rubric default: {default_min_citation_accuracy})",
    )
    args = parser.parse_args()

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    client = get_qdrant_client()

    results = [evaluate_query(client, entry, args.top_k) for entry in dataset]

    for r in results:
        print(f"Query: {r['query']}")
        if r["reasoning"]:
            print(f" reasoning: {r['reasoning']}")
        print(f" answer: {r['answer']}")
        print(f" faithful={r['faithful']} citations={r['citation_count']} citation_accuracy={r['citation_accuracy']}")

    judged = [r for r in results if r["faithful"] is not None]
    faithful_count = sum(1 for r in judged if r["faithful"] == "yes")
    faithfulness_rate = faithful_count / len(judged) if judged else 0.0
    print(f"Faithfulness rate: {faithfulness_rate:.2f} ({faithful_count}/{len(judged)} judged, {len(results)} total)")

    citation_scored = [r for r in results if r["citation_accuracy"] is not None]
    avg_citation_accuracy = (
        sum(r["citation_accuracy"] for r in citation_scored) / len(citation_scored) if citation_scored else 0.0
    )
    print(f"citation accuracy: {avg_citation_accuracy:.2f} ({len(citation_scored)} queries scored)")

    failed = False
    if faithfulness_rate < args.min_faithfulness_rate:
        print("Faithfulness rate below threshold.", file=sys.stderr)
        failed = True
    if citation_scored and avg_citation_accuracy < args.min_citation_accuracy:
        print("Citation accuracy below threshold.", file=sys.stderr)
        failed = True

    append_run(
        "evaluate_generation",
        {"faithfulness_rate": faithfulness_rate, "avg_citation_accuracy": avg_citation_accuracy},
        not failed,
    )
    print_trend("evaluate_generation")

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
