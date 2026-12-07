"""Retry policies for the two external services the pipeline depends on.

Exception classes are pinned to what's actually raised by `openai>=1` and
`qdrant-client>=1.9` (verified against their source) so we only retry on
genuinely transient errors and let permanent errors (bad request, auth,
malformed schema) fail fast instead of being retried into a slower failure.
"""

from openai import APIConnectionError, InternalServerError, RateLimitError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.config import settings
from app.logging_config import get_logger

logger = get_logger(__name__)

OPENAI_TRANSIENT_ERRORS = (APIConnectionError, RateLimitError, InternalServerError)
QDRANT_TRANSIENT_ERRORS = (UnexpectedResponse, ResponseHandlingException, ConnectionError, TimeoutError)


def _log_before_retry(retry_state):
    logger.warning(
        "retrying_after_transient_error",
        extra={
            "attempt": retry_state.attempt_number,
            "wait_seconds": getattr(retry_state.next_action, "sleep", None),
            "exception": repr(retry_state.outcome.exception()) if retry_state.outcome else None,
        },
    )


def openai_retry(max_attempts: int | None = None):
    return retry(
        retry=retry_if_exception_type(OPENAI_TRANSIENT_ERRORS),
        stop=stop_after_attempt(max_attempts or settings.openai_max_retries),
        wait=wait_exponential_jitter(initial=1, max=30),
        before_sleep=_log_before_retry,
        reraise=True,
    )


def qdrant_retry(max_attempts: int = 5):
    return retry(
        retry=retry_if_exception_type(QDRANT_TRANSIENT_ERRORS),
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential_jitter(initial=1, max=20),
        before_sleep=_log_before_retry,
        reraise=True,
    )
