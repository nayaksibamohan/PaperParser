"""Comparative/pairwise evaluation: A/B-tests two reranker models (or
checkpoints, including a stock vs. finetuned one from eval/finetune_reranker.py)
head-to-head over eval_dataset.json's queries, judged pairwise with an
order-swap check (to cancel out the judge's position bias) rather than only ever
scoring a single fixed configuration in isolation the way
evaluate_retrieval.py/evaluate_generation.py do.

Runs the SAME production code path (app.generation.answer_question) for both
candidates, differing only in which reranker model reranks the retrieved
chunks - so a win for one candidate reflects an actual difference in
downstream answer quality, not an artifact of a parallel reimplementation
drifting out of sync with production.

A comparative win rate is only as trustworthy as the eval set it's measured
against - --min-sample-size warns (does not
fail) when the dataset is too small for the result to mean much yet.

Usage:
    python eval/evaluate_comparative.py --model-b cross-encoder/ms-marco-MiniLM-L-12-v2
    python eval/evaluate_comparative.py --model-a cross-encoder/ms-marco-MiniLM-L-6-v2 --model-b ./data/reranker_finetuned

Requires live OpenAI + Qdrant credentials to actually run, same as
evaluate_generation.py - `--help` works without them.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.generation import answer_question, judge_comparative  # noqa: E402
from app.qdrant_store import get_qdrant_client  # noqa: E402
from app.reranker import load_reranker_model, rerank_with_model  # noqa: E402
from app.retrieval import hybrid_search  # noqa: E402
from app.tables import answer_from_tables  # noqa: E402
from eval.eval_history import append_run, print_trend  # noqa: E402

RUBRIC_PATH = Path(__file__).parent / "rubric.json"


def _answer_with_model(client, model, entry: dict, top_k: int) -> str:
    query = entry["query"]
    filenames = [entry["filename"]]
    chunks = hybrid_search(client, settings.qdrant_collection, query, filenames=filenames)
    reranked = rerank_with_model(model, query, chunks, top_k=top_k)
    table_answer = answer_from_tables(query, filenames=filenames)
    answer, _citations, _table_citation, _faithfulness, _reasoning = answer_question(query, reranked, table_answer)
    return answer


def compare_query(client, model_a, model_b, entry: dict, top_k: int) -> dict:
    query = entry["query"]
    answer_a = _answer_with_model(client, model_a, entry, top_k)
    answer_b = _answer_with_model(client, model_b, entry, top_k)

    # Order-swap check (position-bias mitigation): judge both orders
    # and only trust a decisive winner if they agree; a disagreement is
    # treated as inconclusive rather than arbitrarily trusting whichever
    # order happened to run first.
    forward = judge_comparative(query, answer_a, answer_b)
    backward = judge_comparative(query, answer_b, answer_a)

    forward_winner = {"a": "a", "b": "b", "tie": "tie"}.get(forward.get("winner"), "tie")
    backward_winner = {"a": "b", "b": "a", "tie": "tie"}.get(backward.get("winner"), "tie")

    position_bias_detected = forward_winner != backward_winner
    winner = forward_winner if not position_bias_detected else "tie"

    return {
        "query": query,
        "answer_a": answer_a,
        "answer_b": answer_b,
        "winner": winner,
        "position_bias_detected": position_bias_detected,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(Path(__file__).parent / "eval_dataset.json"))
    parser.add_argument("--model-a", default=settings.rerank_model, help="Reranker model id/path for candidate A")
    parser.add_argument("--model-b", required=True, help="Reranker model id/path for candidate B")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--min-sample-size",
        type=int,
        default=10,
        help=(
            "Warn (not fail) if the eval set has fewer queries than this - a comparative win "
            "rate isn't statistically meaningful on a handful of queries."
        )
    )
    args = parser.parse_args()

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    if len(dataset) < args.min_sample_size:
        print(
            f"WARNING: eval_dataset.json has only {len(dataset)} queries (< --min-sample-size "
            f"{args.min_sample_size}). A comparative win rate on this few queries is not "
            f"statistically meaningful - treat this run as "
            f"directional only. The eval-set-growth mechanisms (AUTO_SYNTHESIZE_EVAL_SET, the "
            f"\"feedback flywheel\") will make this comparison trustworthy over time.",
            file=sys.stderr,
        )

    client = get_qdrant_client()
    model_a = load_reranker_model(args.model_a)
    model_b = load_reranker_model(args.model_b)

    results = [compare_query(client, model_a, model_b, entry, args.top_k) for entry in dataset]

    for r in results:
        flag = " (POSITION BIAS DETECTED - order-swap disagreed, counted as tie)" if r["position_bias_detected"] else ""
        print(f"Query: {r['query']}")
        print(f"  winner={r['winner']}{flag}")

    total = len(results)
    wins_a = sum(1 for r in results if r["winner"] == "a")
    wins_b = sum(1 for r in results if r["winner"] == "b")
    ties = sum(1 for r in results if r["winner"] == "tie")
    win_rate_a = wins_a / total if total else 0.0
    win_rate_b = wins_b / total if total else 0.0

    print(f"\nA ({args.model_a}) wins: {wins_a}/{total} ({win_rate_a:.2f})")
    print(f"B ({args.model_b}) wins: {wins_b}/{total} ({win_rate_b:.2f})")
    print(f"Ties/inconclusive: {ties}/{total}")

    # No pass/fail gate (unlike the other eval scripts) - see rubric.json's
    # comparative_win_rate entry: there is no universal "correct" winner
    # between two arbitrary candidates, so this script never sys.exit(1).
    append_run(
        "evaluate_comparative",
        {"win_rate_a": win_rate_a, "win_rate_b": win_rate_b, "wins_a": wins_a, "wins_b": wins_b, "ties": ties, "total": total},
        True,
    )
    print_trend("evaluate_comparative")


if __name__ == "__main__":
    main()
