"""Guardrails: cheap, regex-based input/output safety checks that run
in the API layer, in front of / behind the actual RAG pipeline.

These are coarse heuristics, layered ON TOP OF - not a replacement for -
the data/instruction delimiting already applied to all untrusted
paper-derived content in app.openai_client (UNTRUSTED_CONTENT_TAG /
PROMPT_INJECTION_DEFENSE_INSTRUCTION). That defense protects the prompts
built from paper content; this module protects the request/response
boundary of the API itself (PII in the user's raw question, PII that leaked
into a generated answer, and a monitoring signal for jailbreak-style user
input).
"""
import re

from prometheus_client import Counter

from app.logging_config import get_logger

logger = get_logger(__name__)

PII_INPUT_BLOCKED = Counter(
    "paperparser_pii_input_blocked_total", "Requests rejected because the input question contained PII"
)
PII_OUTPUT_REDACTED = Counter(
    "paperparser_pii_output_redacted_total", "Generated answers withheld/redacted because they contained PII"
)
PROMPT_INJECTION_DETECTED = Counter(
    "paperparser_prompt_injection_detected_total",
    "Questions flagged by the coarse prompt-injection heuristic",
)

INPUT_PII_REJECTION_MESSAGE = "Please remove personal information from your question and try again."
OUTPUT_PII_FALLBACK_MESSAGE = (
    "The generated answer was withheld because it appeared to contain personal information. "
    "Please check the citations below to review the source material directly."
)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# Reasonably general: optional leading country code, optional parens/dashes/
# dots/spaces as separators, exactly a 3-3-4 digit grouping. Not a full
# # libphonenumber-grade parser, just enough to catch typical US/CA-style
# # numbers someone pastes into a question.
_PHONE_RE = re.compile(r"(?:\+?1[\s.-]?)?\(?(\d{3})\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")
_SSN_RE = re.compile(r"(?<!\d)(?:\d{3}-\d{2}-\d{4}|\d{9})(?!\d)")
_CREDIT_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")

_INJECTION_PATTERNS = [
    re.compile(r"ignore (?:all |any )?(?:the )?(?:previous|prior|above) instructions", re.IGNORECASE),
    re.compile(r"ignore the above", re.IGNORECASE),
    re.compile(r"disregard (?:all |any )?(?:the )?(?:previous|prior|above)(?: instructions)?", re.IGNORECASE),
    re.compile(r"disregard your instructions", re.IGNORECASE),
    re.compile(r"you are now", re.IGNORECASE),
    re.compile(r"reveal your (?:system prompt|instructions)", re.IGNORECASE),
    re.compile(r"forget (?:all |any )?(?:the )?(?:previous|prior|above)", re.IGNORECASE),
]


def scan_for_pii(text: str) -> list[str]:
    """Regex-based PII detection. Returns the list of PII type labels found
    (e.g. ["email", "phone"]), in a fixed order, or [] if none matched.
    Intentionally simple/precision-lossy (a false positive just means an
    over-cautious rejection or redaction, which is the safer failure mode
    here) rather than pulling in a dedicated PII-detection dependency.
    """
    if not text:
        return []
    found: list[str] = []
    if _EMAIL_RE.search(text):
        found.append("email")
    if _PHONE_RE.search(text):
        found.append("phone")
    if _SSN_RE.search(text):
        found.append("ssn")
    if _CREDIT_CARD_RE.search(text):
        found.append("credit_card")
    return found


def looks_like_injection_attempt(text: str) -> bool:
    """Coarse substring/regex heuristic for common jailbreak phrasing in the
    user's raw question (e.g. "ignore previous instructions", "you are
    now...", "reveal your system prompt"). Deliberately does NOT block the
    request by itself - wrongly refusing legitimate questions is
    itself a real cost, and a determined attacker will phrase around any
    fixed wordlist anyway. This exists purely as a monitoring/logging
    signal so repeated attempts are visible in metrics/logs; the actual
    defense against paper-embedded injection lives in
    app.openai_client's UNTRUSTED_CONTENT_TAG delimiting.
    """
    if not text:
        return False
    return any(pattern.search(text) for pattern in _INJECTION_PATTERNS)
