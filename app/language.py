"""Document-language detection: tokenization cost and model quality both
degrade badly on non-English text (the same meaning can take several times
more tokens in a low-resource language such as Burmese than in English, and
benchmark scores drop sharply), so ingesting a non-English
paper silently is a real cost/quality risk. This module doesn't translate or
route to a different model - it detects and surfaces the language so an
operator can see it in logs/metrics/payload and decide whether further
handling (e.g. a dedicated multilingual embedding model) is warranted.
"""

from langdetect import DetectorFactory, LangDetectException, detect

from app.logging_config import get_logger

logger = get_logger(__name__)

# langdetect's algorithm is non-deterministic by default (it samples n-grams);
# pinning the seed makes detection reproducible across runs of the same text.
DetectorFactory.seed = 0

MIN_CHARS_FOR_DETECTION = 20


def detect_language(text: str) -> str | None:
    """Returns an ISO 639-1 language code (e.g. "en", "hi"), or None if the
    text is too short to reliably detect or detection otherwise fails."""
    if not text or len(text.strip()) < MIN_CHARS_FOR_DETECTION:
        return None
    try:
        return detect(text)
    except LangDetectException:
        logger.warning("language_detection_failed")
        return None
