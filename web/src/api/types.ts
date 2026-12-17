// Mirrors app/schemas.py exactly - keep these two in sync by hand, since
// this is the only coupling between the two codebases (see the plan's
// "separate module" note: no shared imports, no codegen, just matching
// shapes over the HTTP contract).

export type Role = 'user' | 'admin'
export type Faithfulness = 'yes' | 'no' | 'partially'

export interface TokenResponse {
    access_token: string
    token_type: 'bearer'
    role: Role
    /** Access-token lifetime in seconds. */
    expires_in?: number
}

export interface UsageResponse {
    spent_today_usd: number
    spent_this_month_usd: number
    daily_limit_usd: number
    monthly_limit_usd: number
}

export interface MeResponse {
    id: string
    email: string
    role: Role
}

export interface DocumentResponse {
    id: string
    object_key: string
    original_filename: string
    owner_user_id: string | null
    document_group_id: string
    status: string
    status_detail: string | null
    // Set once a newer upload in the same Document Group was detected as a
    // near-duplicate (a new version of this paper) and this one was retired.
    superseded_by_document_id: string | null
    // Server-computed: true only if the caller is the uploader or admin AND
    // the document's processing status is terminal (done/failed/duplicate).
    can_delete: boolean
    created_at: string
    updated_at: string
}

export interface UserGroupSummary {
    id: string
    name: string
    owner_id: string
}

export interface UserGroupResponse {
    id: string
    name: string
    description: string | null
    owner_id: string
    is_deactivated: boolean
    created_at: string
    updated_at: string
}

export interface UserGroupMemberResponse {
    user_id: string
    // null for a member with no corresponding User row - e.g. a service
    // principal's synthetic id (ACCESS_CONTROL_DESIGN.md sec.5).
    email: string | null
    is_owner: boolean
    joined_at: string
}

export interface UserGroupDetailResponse extends UserGroupResponse {
    members: UserGroupMemberResponse[]
}

export type OnboardingRequestStatus = 'PENDING' | 'APPROVED' | 'REJECTED'

export interface OnboardingRequestResponse {
    id: string
    requested_by: string
    target_email: string
    target_user_group_id: string
    status: OnboardingRequestStatus
    reviewed_by: string | null
    reviewed_at: string | null
    decision_notes: string | null
    created_at: string
}

export interface DocumentGroupResponse {
    id: string
    name: string
    description: string | null
    metadata: Record<string, unknown> | null
    // null only for the system-created "Default" group - admin-managed-only,
    // never owned by a specific human (mirrors app/schemas.py).
    owner_id: string | null
    content_version: number
    is_deactivated: boolean
    created_at: string
    updated_at: string
}

export interface DocumentGroupAssociationResponse {
    id: string
    document_group_id: string
    user_group_id: string
    is_deactivated: boolean
    created_at: string
}

export interface DocumentEventResponse {
    id: number
    stage: string
    message: string | null
    created_at: string
}

export interface Citation {
    filename: string
    paper_title: string
    page_number: number | null
    chunk_id: string
    score: number
    language: string | null
}

export interface SessionResponse {
    id: string
    owner_user_id: string
    title: string | null
    created_at: string
    updated_at: string
}

export interface SessionMessageHistoryItem {
    id: string
    role: 'user' | 'assistant'
    content: string
    trace_id: string | null
    // Populated for 'assistant' rows only.
    citations: Citation[]
    faithfulness: Faithfulness | null
    reasoning: string | null
    created_at: string
}

export interface SessionDetailResponse extends SessionResponse {
    messages: SessionMessageHistoryItem[]
}

/** How a chat turn is answered:
 *  - standard:  POST /sessions/{id}/messages, mode "standard" (/ask pipeline)
 *  - streaming: POST /sessions/{id}/messages/stream (/ask pipeline, token-streamed)
 *  - agentic:   POST /sessions/{id}/messages, mode "agentic" (model plans its own tool calls)
 *  - search:    POST /sessions/{id}/messages, mode "search" (retrieval only, no generated answer) */
export type QueryMode = 'standard' | 'streaming' | 'agentic' | 'search'

export interface SessionMessageResponse {
    answer: string
    citations: Citation[]
    faithfulness: Faithfulness | null
    trace_id: string
    prompt_tokens: number
    completion_tokens: number
    cost_usd: number
    mode: 'standard' | 'agentic' | 'search'
    iterations: number | null
    tool_calls_made: string[]
    tool_errors: string[]
}

/** One parsed server-sent event from POST /sessions/{id}/messages/stream. */
export type StreamEvent =
    | { delta: string }
    | { redacted: true; message: string }
    | {
          done: true
          trace_id: string
          citations: Citation[]
          faithfulness: Faithfulness | null
          pii_flagged: boolean
          retract: boolean
          corrected_answer: string | null
      }
    | { error: string; trace_id?: string }

export interface CallCostItem {
    call_type: string
    model: string
    prompt_tokens: number
    completion_tokens: number
    cost_usd: number
}

export interface CostBreakdownResponse {
    prompt_tokens: number
    completion_tokens: number
    cost_usd: number
    calls: CallCostItem[]
}

export interface AdminUserResponse {
    id: string
    email: string
    role: Role
    is_active: boolean
    created_at: string
}

export interface AdminCostByUser {
    owner_user_id: string | null
    prompt_tokens: number
    completion_tokens: number
    cost_usd: number
}

export interface AdminCostByDay {
    day: string
    prompt_tokens: number
    completion_tokens: number
    cost_usd: number
}

export interface AdminTopSession {
    session_id: string
    owner_user_id: string
    title: string | null
    cost_usd: number
}

export interface AdminTopTrace {
    trace_id: string
    session_id: string | null
    cost_usd: number
}

export interface AdminCostSummaryResponse {
    total_prompt_tokens: number
    total_completion_tokens: number
    total_cost_usd: number
    total_sessions_with_cost: number
    total_traces_with_cost: number
    by_user: AdminCostByUser[]
    by_day: AdminCostByDay[]
    top_sessions: AdminTopSession[]
    top_traces: AdminTopTrace[]
}

export interface LlmKillSwitchResponse {
    enabled: boolean
    /** True when LLM_KILL_SWITCH=true is set in the server environment; the toggle cannot override it. */
    forced_by_environment: boolean
}
