from datetime import datetime
from typing import Literal

from pydantic import BaseModel, EmailStr, Field, field_validator


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class SearchRequest(BaseModel):
    query: str
    # Every query names exactly one User Group and one Document Group
    # (ACCESS_CONTROL_DESIGN.md sec.4) - the server resolves document_group_id
    # to its member documents itself and runs the full access-control chain
    # before this request can touch retrieval or the cache.
    user_group_id: str
    document_group_id: str
    filenames: list[str] | None = None
    top_k: int = Field(default=5, ge=1, le=50)


class Citation(BaseModel):
    filename: str
    paper_title: str
    page_number: int | None = None
    chunk_id: str
    score: float
    language: str | None = None


class SearchResult(BaseModel):
    text: str
    citation: Citation


class SearchResponse(BaseModel):
    results: list[SearchResult]
    trace_id: str


class AskRequest(BaseModel):
    question: str
    history: list[ChatTurn] = Field(default_factory=list)
    user_group_id: str
    document_group_id: str
    filenames: list[str] | None = None
    top_k: int = Field(default=5, ge=1, le=20)


class AgenticAskRequest(BaseModel):
    """Distinct from AskRequest: /ask/agentic used to reuse AskRequest even
    though app.agent.agentic_ask already accepts a max_iterations override
    that was unreachable through the API - top_k has no meaning here (the
    model itself decides how much to retrieve per tool call), so it's
    dropped rather than carried over unused."""

    question: str
    history: list[ChatTurn] = Field(default_factory=list)
    user_group_id: str
    document_group_id: str
    filenames: list[str] | None = None
    max_iterations: int = Field(default=4, ge=1, le=10)


class TableCitation(BaseModel):
    sql: str
    columns: list[str]
    rows: list[list]


class AskResponse(BaseModel):
    answer: str
    rewritten_question: str
    citations: list[Citation]
    table_result: TableCitation | None = None
    faithfulness: Literal["yes", "no", "partially"] | None = None
    # The model's own chain-of-thought about which context blocks it
    # used, captured structurally rather than only ever existing inside the
    # model's hidden generation process - see app.generation.answer_question.
    reasoning: str | None = None
    trace_id: str


class FeedbackRequest(BaseModel):
    trace_id: str
    rating: Literal["up", "down"]
    comment: str | None = None


class LoginRequest(BaseModel):
    email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    role: str
    # Seconds until the access token expires; the refresh token travels only as
    # an HttpOnly cookie and is never part of the JSON body.
    expires_in: int | None = None


class MeResponse(BaseModel):
    id: str
    email: str
    role: str


class UsageResponse(BaseModel):
    """A caller's LLM spend against their budget (USD; a limit of 0 = unlimited)."""

    spent_today_usd: float
    spent_this_month_usd: float
    daily_limit_usd: float
    monthly_limit_usd: float


class DocumentResponse(BaseModel):
    id: str
    object_key: str
    original_filename: str
    # Included so GET /admin/documents (which reuses this same response
    # model, unlike GET /documents where every row is implicitly the
    # caller's own) can actually attribute each row to its uploader. No
    # longer used for access control (see document_group_id) - informational/
    # audit only, per ACCESS_CONTROL_DESIGN.md sec.9.
    owner_user_id: str | None = None
    document_group_id: str
    status: str
    status_detail: str | None = None
    # Set once app.dedup's near-duplicate detector matches this document
    # against a newer upload in the same Document Group (worker.py treats
    # that as a new version of the same paper) - null for an active,
    # non-superseded document.
    superseded_by_document_id: str | None = None
    created_at: datetime
    updated_at: datetime
    # Whether the signed-in caller may delete this document (its uploader,
    # or Admin) and whether its status is currently terminal enough to allow
    # it - the UI's delete icon (ACCESS_CONTROL_DESIGN.md sec.8) needs both
    # to decide whether to show/enable itself without re-deriving this logic
    # client-side.
    can_delete: bool = False


class DocumentEventResponse(BaseModel):
    id: int
    stage: str
    message: str | None = None
    created_at: datetime


class CreateSessionRequest(BaseModel):
    title: str | None = None


class SessionResponse(BaseModel):
    id: str
    # Included so GET /admin/sessions (which reuses this same response
    # model, unlike GET /sessions where every row is implicitly the
    # caller's own) can actually attribute each row to its owner.
    owner_user_id: str
    title: str | None = None
    created_at: datetime
    updated_at: datetime


class SessionMessageHistoryItem(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    trace_id: str | None = None
    # Populated for "assistant" rows only - see app.routers.sessions. The
    # underlying QueryMessage.citations column is nullable (user rows, and
    # any row written before this column existed, store NULL) - coerced to
    # [] here so callers never have to null-check.
    citations: list[Citation] = Field(default_factory=list)
    faithfulness: Literal["yes", "no", "partially"] | None = None
    reasoning: str | None = None
    created_at: datetime

    @field_validator("citations", mode="before")
    @classmethod
    def _default_citations_to_empty_list(cls, value):
        return value or []


class SessionDetailResponse(SessionResponse):
    messages: list[SessionMessageHistoryItem]


class SessionMessageRequest(BaseModel):
    # Capped (unlike the base AskRequest.question) because a session
    # persists every question into `history` and resends it on every
    # subsequent turn for as long as the session lives - an oversized
    # question here compounds in cost on every future turn, not just this
    # one. See api.py's SESSION_HISTORY_WINDOW_TURNS for the other half of
    # this bound.
    question: str = Field(max_length=8000)
    # Supplied per message, not fixed at session creation - a session can
    # move between User Group / Document Group pairs turn to turn
    # (ACCESS_CONTROL_DESIGN.md sec.5).
    user_group_id: str
    document_group_id: str
    filenames: list[str] | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    # Which query pipeline answers this turn (see app.routers.sessions):
    #   standard - /ask   (fixed rewrite -> retrieve -> rerank -> generate)
    #   agentic  - /ask/agentic (model plans its own tool calls)
    #   search   - /search (retrieval only, no generated answer)
    # Token streaming is a separate endpoint (POST .../messages/stream)
    # because its response is an event stream, not a JSON body.
    mode: Literal["standard", "agentic", "search"] = "standard"
    # Only meaningful for mode="agentic" - mirrors AgenticAskRequest.
    max_iterations: int = Field(default=4, ge=1, le=10)


class CallCostItem(BaseModel):
    call_type: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


class CostBreakdownResponse(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    calls: list[CallCostItem]


class SessionMessageResponse(BaseModel):
    answer: str
    citations: list[Citation]
    faithfulness: Literal["yes", "no", "partially"] | None = None
    trace_id: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    mode: Literal["standard", "agentic", "search"] = "standard"
    # Agentic-mode observability (None / empty for the other modes).
    iterations: int | None = None
    tool_calls_made: list[str] = Field(default_factory=list)
    tool_errors: list[str] = Field(default_factory=list)


class CreateUserRequest(BaseModel):
    # EmailStr (not plain str): an unvalidated email could otherwise be
    # empty, or arbitrarily large - app.auth.create_access_token embeds it
    # verbatim in every JWT this account ever gets issued, so an oversized
    # value would bloat every Authorization header that account sends,
    # risking a 431 from any reverse proxy/load balancer with a header-size
    # limit.
    email: EmailStr
    password: str = Field(min_length=8)
    role: Literal["user", "admin"] = "user"
    # Names an existing User Group to assign the new user to (any group -
    # this is how Admin puts several new hires into one shared team group
    # in a single action). Omit to have the system create a new personal
    # User Group owned by the new user instead (ACCESS_CONTROL_DESIGN.md
    # sec.3) - either way, "every user belongs to at least one group" holds
    # immediately.
    user_group_id: str | None = None


class UpdateUserRequest(BaseModel):
    is_active: bool | None = None
    role: Literal["user", "admin"] | None = None


class AdminUserResponse(BaseModel):
    id: str
    email: str
    role: str
    is_active: bool
    created_at: datetime


class AdminCostByUser(BaseModel):
    # None = calls with no session association ("unattributed") - see
    # app.query_sessions.get_admin_cost_summary's docstring.
    owner_user_id: str | None
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


class AdminCostByDay(BaseModel):
    day: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


class AdminTopSession(BaseModel):
    session_id: str
    owner_user_id: str
    title: str | None = None
    cost_usd: float


class AdminTopTrace(BaseModel):
    trace_id: str
    session_id: str | None = None
    cost_usd: float


class AdminCostSummaryResponse(BaseModel):
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cost_usd: float
    # How many distinct sessions/traces have any cost at all - top_sessions/
    # top_traces below are capped (see get_admin_cost_summary's top_n), so
    # without these an admin can't tell "there are only 10" from "these are
    # just the top 10 of many more".
    total_sessions_with_cost: int
    total_traces_with_cost: int
    by_user: list[AdminCostByUser]
    by_day: list[AdminCostByDay]
    top_sessions: list[AdminTopSession]
    top_traces: list[AdminTopTrace]


# --- User Groups, Document Groups, onboarding (ACCESS_CONTROL_DESIGN.md) ---


class UserGroupSummary(BaseModel):
    """"My groups" - populates the group picker at query time, needs no
    special permission (ACCESS_CONTROL_DESIGN.md sec.2). owner_id is
    included alongside id/name so a client can tell which of the caller's
    groups they actually own (and therefore can manage) without an extra
    round trip per group - it's still cheap to compute (list_my_groups
    already returns the full row) and harmless for the query-time picker,
    which just ignores it."""

    id: str
    name: str
    owner_id: str


class CreateUserGroupRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str | None = None


class UpdateUserGroupRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = None


class UserGroupResponse(BaseModel):
    id: str
    name: str
    description: str | None = None
    owner_id: str
    is_deactivated: bool
    created_at: datetime
    updated_at: datetime


class UserGroupMemberResponse(BaseModel):
    user_id: str
    # None for a member with no corresponding User row - e.g. a service
    # principal's synthetic id (ACCESS_CONTROL_DESIGN.md sec.5), which can
    # legitimately hold a GroupMembership without ever having a real
    # account.
    email: str | None = None
    is_owner: bool
    joined_at: datetime


class UserGroupDetailResponse(UserGroupResponse):
    members: list[UserGroupMemberResponse]


class TransferOwnershipRequest(BaseModel):
    new_owner_id: str


class AddGroupMemberRequest(BaseModel):
    user_id: str


class CreateOnboardingRequest(BaseModel):
    target_email: EmailStr
    target_user_group_id: str


class OnboardingDecisionRequest(BaseModel):
    decision_notes: str | None = None


class ApproveOnboardingRequest(BaseModel):
    # Approval creates the account in the same atomic step (sec.3) - Admin
    # sets its initial password here, the same way CreateUserRequest does
    # for a directly-onboarded user.
    password: str = Field(min_length=8)


class OnboardingRequestResponse(BaseModel):
    id: str
    requested_by: str
    target_email: str
    target_user_group_id: str
    status: Literal["PENDING", "APPROVED", "REJECTED"]
    reviewed_by: str | None = None
    reviewed_at: datetime | None = None
    decision_notes: str | None = None
    created_at: datetime


class CreateDocumentGroupRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str | None = None
    metadata: dict | None = None


class UpdateDocumentGroupRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = None
    metadata: dict | None = None


class DocumentGroupResponse(BaseModel):
    id: str
    name: str
    description: str | None = None
    metadata: dict | None = None
    # None only for the one system-created "Default" group (see
    # app.models.DocumentGroup's docstring) - admin-managed-only, never
    # owned by a specific human.
    owner_id: str | None = None
    content_version: int
    is_deactivated: bool
    created_at: datetime
    updated_at: datetime


class DocumentGroupAssociationRequest(BaseModel):
    user_group_id: str


class DocumentGroupAssociationResponse(BaseModel):
    id: str
    document_group_id: str
    user_group_id: str
    is_deactivated: bool
    created_at: datetime
