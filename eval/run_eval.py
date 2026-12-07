"""Automated periodic re-evaluation - the other half of model drift
detection (see app.openai_client.check_model_drift for the model-version-
pinning half). eval/eval_history.py's regression detection was only useful
if the eval scripts actually ran on a schedule; before this, they were CLI
scripts a human had to remember to invoke manually, so a silent
model/prompt/data regression could sit undetected indefinitely.

Runs each of evaluate_retrieval/evaluate_generation/evaluate_tables' main()
in-process on a fixed interval. A single run's failure - a threshold miss
(sys.exit(1), already recorded to eval_history.jsonl by the script itself
before exiting) or an unexpected crash (e.g. no papers ingested yet) - is
caught and logged so it can't kill the scheduler loop; the next scheduled
run tries again.

Intended to run as its own long-lived process/container (see
docker-compose.yml's eval-scheduler service), sharing the worker image so it
can import app.* without a separate dependency set.

Usage:
    python eval/scheduled_eval.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.logging_config import get_logger  # noqa: E402

logger = get_logger(__name__)


def _run_one(name: str, main_fn) -> None:
    original_argv = sys.argv
    try:
        # Each script's main() parses sys.argv via argparse; running it
        # in-process with no extra args means every option falls back to
        # its own default (including rubric.json-derived thresholds), which
        # is exactly the CLI behavior a human invoking it manually would get.
        sys.argv = [name]
        main_fn()
        logger.info("scheduled_eval_run_completed", extra={"script": name})
    except SystemExit as exc:
        logger.warning("scheduled_eval_run_failed_threshold", extra={"script": name, "exit_code": exc.code})
    except Exception:
        logger.exception("scheduled_eval_run_crashed", extra={"script": name})
    finally:
        sys.argv = original_argv


def run_all_once() -> None:
    import eval.evaluate_generation as evaluate_generation
    import eval.evaluate_retrieval as evaluate_retrieval
    import eval.evaluate_tables as evaluate_tables

    _run_one("evaluate_retrieval", evaluate_retrieval.main)
    _run_one("evaluate_generation", evaluate_generation.main)
    _run_one("evaluate_tables", evaluate_tables.main)


def main() -> None:
    interval = settings.eval_schedule_interval_s
    logger.info("scheduled_eval_started", extra={"interval_seconds": interval})
    while True:
        run_all_once()
        time.sleep(interval)


if __name__ == "__main__":
    main()
