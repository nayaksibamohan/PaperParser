"""Reranker finetuning (domain adaptation of the
local cross-encoder that app.reranker loads): trains a CrossEncoder on this
project's own (query, chunk, relevant) triples, built from eval_dataset.json's
annotated relevant_pages as weak supervision (a retrieved chunk whose
page_number is in a query's relevant_pages is a positive; any other
retrieved chunk for that query is a negative) - not hand-labeled relevance
judgments, since none exist yet.

THIS SCRIPT DELIBERATELY DOES NOT WIRE ITS OUTPUT INTO PRODUCTION. Finetuning
isn't free, and data volume matters (LIMA used ~1,000 curated examples;
~50-100 is a practical floor to even start experimenting):
training on too little data risks learning noise rather than anything real.
--min-examples refuses to proceed below a configurable threshold rather than
silently producing an undertrained checkpoint that looks like progress but
isn't - this project's eval_dataset.json starts at only 4 hand-written
queries, well under any sane threshold, until the auto-synthesis
(app.eval_synthesis) and feedback-flywheel (app.feedback_store) mechanisms
have grown it through real usage.

Once there is enough real data: run this, point RERANK_MODEL at the printed
checkpoint directory (app.reranker.get_reranker/load_reranker_model load a
local path exactly like any other CrossEncoder id - no code change needed),
and validate the swap with eval/evaluate_comparative.py against the stock
model BEFORE trusting it in production. A finetune that hasn't been
validated head-to-head is not "done" per this project's own evaluation
discipline.

Usage:
    python eval/finetune_reranker.py --output-dir ./data/reranker_finetuned --min-examples 100
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.logging_config import get_logger  # noqa: E402
from app.qdrant_store import get_qdrant_client  # noqa: E402
from app.retrieval import hybrid_search  # noqa: E402

logger = get_logger(__name__)


def build_training_pairs(dataset_path: Path, client) -> list[tuple[str, str, float]]:
    """Returns (query, chunk_text, label) triples for every query in
    dataset_path that has annotated relevant_pages, using the exact same
    hybrid_search production call eval/evaluate_retrieval.py already scores
    against - a retrieved chunk's page_number being in relevant_pages is
    label=1.0, anything else retrieved for that query is label=0.0. Queries
    with no relevant_pages annotation are skipped (no ground truth to
    derive a label from)."""
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    pairs: list[tuple[str, str, float]] = []
    for entry in dataset:
        relevant_pages = set(entry.get("relevant_pages", []))
        if not relevant_pages:
            continue
        query = entry["query"]
        filenames = [entry["filename"]]
        chunks = hybrid_search(client, settings.qdrant_collection, query, filenames=filenames)
        for chunk in chunks:
            label = 1.0 if chunk.page_number in relevant_pages else 0.0
            pairs.append((query, chunk.text, label))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(Path(__file__).parent / "eval_dataset.json"))
    parser.add_argument("--base-model", default=settings.rerank_model)
    parser.add_argument("--output-dir", default="./data/reranker_finetuned")
    parser.add_argument(
        "--min-examples",
        type=int,
        default=100,
        help=(
            "Refuse to train below this many (query, chunk, label) pairs - see this module's "
            "docstring for the rationale (LIMA's ~1,000 curated examples, or the "
            "practical floor of ~50-100 examples, argue against training on less)."
        ),
    )
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()

    client = get_qdrant_client()
    pairs = build_training_pairs(Path(args.dataset), client)

    if len(pairs) < args.min_examples:
        print(
            f"Only {len(pairs)} training pairs available (< --min-examples {args.min_examples}). "
            "Refusing to finetune on this little data - it risks learning noise rather than "
            "anything real. Let AUTO_SYNTHESIZE_EVAL_SET and the feedback flywheel "
            "grow eval_dataset.json through real usage first, then re-run this script.",
            file=sys.stderr,
        )
        sys.exit(1)

    from sentence_transformers import CrossEncoder, InputExample
    from torch.utils.data import DataLoader

    examples = [InputExample(texts=[query, chunk_text], label=label) for query, chunk_text, label in pairs]
    train_dataloader = DataLoader(examples, shuffle=True, batch_size=16)

    model = CrossEncoder(args.base_model)
    model.fit(train_dataloader=train_dataloader, epochs=args.epochs, output_path=args.output_dir)

    print(f"Finetuned reranker saved to {args.output_dir} ({len(pairs)} training pairs, {args.epochs} epochs).")
    print(
        "Validate before trusting it in production: python eval/evaluate_comparative.py "
        f"--model-a {args.base_model} --model-b {args.output_dir}"
    )


if __name__ == "__main__":
    main()
