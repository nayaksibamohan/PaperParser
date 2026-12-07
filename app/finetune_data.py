"""Captures raw input/output pairs for "form" tasks (entity extraction,
text-to-SQL) that are good distillation
candidates: repetitive, structurally simple, non-factual - i.e. cheap to
have a smaller/cheaper model learn from a larger one's outputs later.

The path is read directly from an env var rather than app.config.settings
so this module has no dependency beyond the standard library plus logging.
"""

import json
import os
from pathlib import Path

from app.logging_config import get_logger

logger = get_logger(__name__)


def log_training_example(kind: str, input_text: str, output_text: str) -> None:
    path = os.environ.get("FINETUNE_DATA_PATH", "./data/finetune_examples.jsonl")
    try:
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": kind, "input": input_text, "output": output_text}) + "\n")
    except Exception:
        logger.exception("finetune_example_logging_failed", extra={"kind": kind})
