"""CLI wrapper for AI-powered eval-data synthesis: scrolls every
point out of the Qdrant collection, groups by filename, samples a
configurable number of chunks per paper, and appends synthesized QA pairs to
eval_dataset.json for papers already ingested before auto-synthesis existed
(see worker.py, which now does this incrementally for every newly-ingested
paper going forward via app.eval_synthesis.synthesize_and_append_for_paper).

The actual (question, expected-answer) generation logic lives in
app/eval_synthesis.py, reused by both this script and worker.py.

Usage:
    python eval/synthesize_eval_set.py [--samples-per-paper 5] [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.eval_synthesis import sample_chunks, synthesize_for_texts  # noqa: E402
from app.qdrant_store import get_qdrant_client  # noqa: E402


def _scroll_all_points(client, collection_name: str, batch_size: int) -> list[dict]:
    points = []
    offset = None
    while True:
        batch, offset = client.scroll(
            collection_name=collection_name,
            with_payload=True,
            limit=batch_size,
            offset=offset,
        )
        points.extend(point.payload for point in batch if point.payload)
        if offset is None:
            break
    return points


def _group_by_filename(payloads: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for payload in payloads:
        filename = payload.get("filename", "unknown")
        grouped.setdefault(filename, []).append(payload)
    return grouped


def synthesize_for_collection(client, collection_name: str, samples_per_paper: int, batch_size: int, seed: int) -> list[dict]:
    payloads = _scroll_all_points(client, collection_name, batch_size)
    grouped = _group_by_filename(payloads)

    new_entries: list[dict] = []
    for filename, chunks in grouped.items():
        sample = sample_chunks(chunks, samples_per_paper, seed=seed)
        items = [(c.get("child_text", ""), c.get("paper_title", filename), c.get("page_number")) for c in sample]
        pairs = synthesize_for_texts(items, filename=filename)
        new_entries.extend(pairs)
    return new_entries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(Path(__file__).parent / "eval_dataset.json"))
    parser.add_argument("--collection", default=None, help="Defaults to settings.qdrant_collection")
    parser.add_argument("--samples-per-paper", type=int, default=5)
    parser.add_argument("--scroll-batch-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42, help="Random seed for chunk sampling")
    parser.add_argument("--dry-run", action="store_true", help="Print what would be added without writing")
    args = parser.parse_args()

    client = get_qdrant_client()
    collection_name = args.collection or settings.qdrant_collection

    new_entries = synthesize_for_collection(client, collection_name, args.samples_per_paper, args.scroll_batch_size, args.seed)

    if args.dry_run:
        print(f"[dry-run] Would add {len(new_entries)} entries:")
        print(json.dumps(new_entries, indent=2))
        return

    dataset_path = Path(args.dataset)
    existing = json.loads(dataset_path.read_text(encoding="utf-8")) if dataset_path.exists() else []
    existing.extend(new_entries)
    dataset_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"Added {len(new_entries)} entries to {dataset_path} (total: {len(existing)}).")


if __name__ == "__main__":
    main()
