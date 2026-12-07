"""Feedback triage CLI (the manual half of the data
flywheel): reads thumbs-down records back out of feedback.jsonl for a human
to review, closing the loop that app/feedback_store.py's record_feedback
opens - without this, feedback was captured and persisted but never read by
anything, so a bad answer could never actually improve the system.

This is intentionally a manual triage tool, not an automated pipeline: manual
inspection of production data is high-value,
and because a user's "down" vote doesn't by itself tell you WHAT was wrong
(hallucination? missing citation? wrong paper entirely?) - a human still
needs to look and decide whether a case belongs in eval_dataset.json (as a
new regression-test query), app/finetune_data.py's data (as a
better-labeled example), or neither (e.g. the user just didn't like a
correct answer).

Usage:
    python eval/review_feedback.py [--path ./data/feedback.jsonl] [--limit 20]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.feedback_store import iter_negative_feedback  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default=None, help="Defaults to FEEDBACK_LOG_PATH / ./data/feedback.jsonl")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    negative = iter_negative_feedback(args.path)

    if not negative:
        print("No thumbs-down feedback recorded.")
        return

    print(f"{len(negative)} thumbs-down record(s) found. Showing up to {args.limit}:\n")
    for record in negative[: args.limit]:
        print(f"trace_id: {record.get('trace_id')}")
        print(f"  question: {record.get('question')}")
        print(f"  answer:   {record.get('answer')}")
        if record.get("comment"):
            print(f"  comment:  {record['comment']}")
        print(
            "   -> triage: does this belong in eval/eval_dataset.json as a regression "
            "case, or is the answer itself salvageable as a finetune example?"
        )
        print()


if __name__ == "__main__":
    main()
