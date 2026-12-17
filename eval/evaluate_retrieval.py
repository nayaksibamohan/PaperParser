"""Retrieval evaluation harness (context precision / context recall / MRR),
measured on its own so retrieval regressions aren't masked by generation. The original
project had no way to know whether a chunking/reranking change helped or
hurt retrieval quality - this closes that gap.

Relevance judgments are page-based rather than exact-chunk-based (see
eval_dataset.json): a retrieved chunk counts as relevant if its
`page_number` payload falls in the query's `relevant_pages` list. That's a
coarser signal than exact-chunk annotation, but it's checkable without
hand-labeling individual chunk IDs, and page-level attribution is exactly
what app/pdf_pipeline.py now tracks.

Usage:
    python eval/evaluate_retrieval.py [--dataset eval/eval_dataset.json] [--rerank] [--collection NAME]

Grow eval_dataset.json as more papers are ingested - the four seed queries
here only cover sample.pdf and are meant as a template, not full coverage.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.qdrant_store import get_qdrant_client  # noqa: E402
from app.reranker import rerank as rerank_fn  # noqa: E402
from app.retrieval import hybrid_search  # noqa: E402
from eval.eval_history import append_run, print_trend  # noqa: E402

RUBRIC_PATH = Path(__file__).parent / "rubric.json"


def _load_rubric() -> dict:
    if not RUBRIC_PATH.exists():
        return {}
    return json.loads(RUBRIC_PATH.read_text(encoding="utf-8"))


def evaluate_query(client, entry: dict, use_rerank: bool, top_k: int, collection: str | None = None) -> dict:
    """`collection` defaults to the live index (the alias). Pass a specific
    physical collection to score a candidate index before it goes live - it
    is queried with its own embedding models (app.index_registry)."""
    chunks = hybrid_search(
        client, collection or settings.qdrant_collection, entry["query"], filenames=[entry["filename"]]
    )
    if use_rerank:
        chunks = rerank_fn(entry["query"], chunks, top_k=top_k)
    else:
        chunks = chunks[:top_k]

    relevant_pages = set(entry["relevant_pages"])
    retrieved_pages = [c.page_number for c in chunks]

    relevant_retrieved = [p for p in retrieved_pages if p in relevant_pages]
    precision = len(relevant_retrieved) / len(retrieved_pages) if retrieved_pages else 0.0
    recall = len([p for p in retrieved_pages if p in relevant_pages]) / len(relevant_pages) if relevant_pages else 0.0

    mrr = 0.0
    for rank, page in enumerate(retrieved_pages, start=1):
        if page in relevant_pages:
            mrr = 1.0 / rank
            break

    return {
        "query": entry["query"],
        "precision": precision,
        "recall": recall,
        "mrr": mrr,
        "retrieved_pages": retrieved_pages,
        "relevant_pages": sorted(relevant_pages),
    }


def main() -> None:
    rubric = _load_rubric()
    metrics = rubric.get("metrics", {})
    default_min_precision = float(metrics.get("retreival_precision", {}).get("minimum_acceptable", 0.0))
    default_min_recall = float(metrics.get("retrieval_recall", {}).get("minimum_acceptable", 0.0))

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(Path(__file__).parent / "eval_dataset.json"))
    parser.add_argument("--rerank", action="store_true", help="Apply the cross-encoder reranker before scoring")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--collection",
        default=None,
        help="Score this specific collection instead of the live index (e.g. a candidate: research_papers__v2)",
    )
    parser.add_argument(
        "--min-precision",
        type=float,
        default=default_min_precision,
        help=f"Exit non-zero if average precision falls below this (rubric default: {default_min_precision})",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=default_min_recall,
        help=f"Exit non-zero if average recall falls below this (rubric default: {default_min_recall})",
    )
    args = parser.parse_args()

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    client = get_qdrant_client()

    results = [evaluate_query(client, entry, args.rerank, args.top_k, args.collection) for entry in dataset]

    for r in results:
        print(f"Query: {r['query']}")
        print(f"  precision={r['precision']:.2f} recall={r['recall']:.2f} mrr={r['mrr']:.2f}")
        print(f"  retrieved_pages={r['retrieved_pages']} relevant_pages={r['relevant_pages']}")

    avg_precision = sum(r["precision"] for r in results) / len(results)
    avg_recall = sum(r["recall"] for r in results) / len(results)
    avg_mrr = sum(r["mrr"] for r in results) / len(results)
    print(f"Average: precision={avg_precision:.2f} recall={avg_recall:.2f} mrr={avg_mrr:.2f}")

    passed = avg_precision >= args.min_precision and avg_recall >= args.min_recall
    append_run(
        "evaluate_retrieval",
        {"avg_precision": avg_precision, "avg_recall": avg_recall, "avg_mrr": avg_mrr},
        passed,
    )
    print_trend("evaluate_retrieval")

    if not passed:
        print("Retrieval quality below threshold.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
