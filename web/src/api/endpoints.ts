import { apiGet, apiSend, apiStream, apiUpload } from './client'
import type {
  AdminCostSummaryResponse,
  AdminUserResponse,
  CostBreakdownResponse,
  DocumentGroupAssociationResponse,
  DocumentGroupResponse,
  DocumentResponse,
  LlmKillSwitchResponse,
  MeResponse,
  OnboardingRequestResponse,
  Role,
  SessionDetailResponse,
  SessionMessageResponse,
  SessionResponse,
  StreamEvent,
  TokenResponse,
  UsageResponse,
  UserGroupDetailResponse,
  UserGroupResponse,
  UserGroupSummary,
} from './types'

export function login(email: string, password: string): Promise<TokenResponse> {
  return apiSend('POST', '/auth/login', { email, password })
}

export function me(): Promise<MeResponse> {
  return apiGet('/auth/me')
}

/** Revokes this session server-side and clears the refresh cookie (204). */
export function logout(): Promise<void> {
  return apiSend('POST', '/auth/logout')
}

/** Signs out every device. */
export function logoutAll(): Promise<void> {
  return apiSend('POST', '/auth/logout-all')
}

export function usage(): Promise<UsageResponse> {
  return apiGet('/auth/me/usage')
}

export function uploadDocument(file: File, documentGroupId: string): Promise<DocumentResponse> {
  return apiUpload('/documents', file, { document_group_id: documentGroupId })
}

export function listDocuments(documentGroupId?: string): Promise<DocumentResponse[]> {
  return apiGet(`/documents${documentGroupId ? `?document_group_id=${documentGroupId}` : ''}`)
}

export function getDocument(documentId: string): Promise<DocumentResponse> {
  return apiGet(`/documents/${documentId}`)
}

export function deleteDocument(documentId: string): Promise<void> {
  return apiSend('DELETE', `/documents/${documentId}`)
}

export function createSession(title?: string): Promise<SessionResponse> {
  return apiSend('POST', '/sessions', { title })
}

export function listSessions(): Promise<SessionResponse[]> {
  return apiGet('/sessions')
}

export function getSession(sessionId: string): Promise<SessionDetailResponse> {
  return apiGet(`/sessions/${sessionId}`)
}

export interface SessionMessageOptions {
  /** Which pipeline answers the turn; "streaming" has its own function below. */
  mode?: 'standard' | 'agentic' | 'search'
  /** Only used by mode "agentic". */
  maxIterations?: number
  filenames?: string[]
}

export function postSessionMessage(
  sessionId: string,
  question: string,
  userGroupId: string,
  documentGroupId: string,
  options: SessionMessageOptions = {},
): Promise<SessionMessageResponse> {
  return apiSend('POST', `/sessions/${sessionId}/messages`, {
    question,
    user_group_id: userGroupId,
    document_group_id: documentGroupId,
    filenames: options.filenames,
    mode: options.mode ?? 'standard',
    max_iterations: options.maxIterations,
  })
}

/** Token-streamed answer. The turn is saved server-side just before the
 * final `done` event is sent, so refetching the session after `done`
 * always includes it. */
export function postSessionMessageStream(
  sessionId: string,
  question: string,
  userGroupId: string,
  documentGroupId: string,
  onEvent: (event: StreamEvent) => void,
  filenames?: string[],
): Promise<void> {
  return apiStream<StreamEvent>(
    `/sessions/${sessionId}/messages/stream`,
    { question, user_group_id: userGroupId, document_group_id: documentGroupId, filenames },
    onEvent,
  )
}

export function getSessionCost(sessionId: string): Promise<CostBreakdownResponse> {
  return apiGet(`/sessions/${sessionId}/cost`)
}

export function getTraceCost(traceId: string): Promise<CostBreakdownResponse> {
  return apiGet(`/trace/${traceId}/cost`)
}

export function postFeedback(traceId: string, rating: 'up' | 'down', comment?: string): Promise<{ status: string }> {
  return apiSend('POST', '/feedback', { trace_id: traceId, rating, comment })
}

export function listAdminUsers(): Promise<AdminUserResponse[]> {
  return apiGet('/admin/users')
}

export function createAdminUser(
  email: string,
  password: string,
  role: Role,
  userGroupId?: string,
): Promise<AdminUserResponse> {
  return apiSend('POST', '/admin/users', { email, password, role, user_group_id: userGroupId })
}

export function updateAdminUser(
  userId: string,
  update: { is_active?: boolean; role?: Role },
): Promise<AdminUserResponse> {
  return apiSend('PATCH', `/admin/users/${userId}`, update)
}

export function listAdminDocuments(): Promise<DocumentResponse[]> {
  return apiGet('/admin/documents')
}

export function listAdminSessions(): Promise<SessionResponse[]> {
  return apiGet('/admin/sessions')
}

export function getAdminCosts(): Promise<AdminCostSummaryResponse> {
  return apiGet('/admin/costs')
}

export function getLlmKillSwitch(): Promise<LlmKillSwitchResponse> {
  return apiGet('/admin/llm-kill-switch')
}

export function setLlmKillSwitch(enabled: boolean): Promise<LlmKillSwitchResponse> {
  return apiSend('PUT', '/admin/llm-kill-switch', { enabled })
}

// --- User groups ---

export function listUserGroups(): Promise<UserGroupSummary[]> {
  return apiGet('/user-groups')
}

export function createUserGroup(name: string, description?: string): Promise<UserGroupResponse> {
  return apiSend('POST', '/user-groups', { name, description })
}

export function getUserGroup(groupId: string): Promise<UserGroupDetailResponse> {
  return apiGet(`/user-groups/${groupId}`)
}

export function updateUserGroup(
  groupId: string,
  update: { name?: string; description?: string },
): Promise<UserGroupResponse> {
  return apiSend('PATCH', `/user-groups/${groupId}`, update)
}

export function deactivateUserGroup(groupId: string): Promise<UserGroupResponse> {
  return apiSend('POST', `/user-groups/${groupId}/deactivate`)
}

export function transferUserGroupOwnership(groupId: string, newOwnerId: string): Promise<UserGroupResponse> {
  return apiSend('POST', `/user-groups/${groupId}/transfer-ownership`, { new_owner_id: newOwnerId })
}

export function addUserGroupMember(groupId: string, userId: string): Promise<void> {
  return apiSend('POST', `/user-groups/${groupId}/members`, { user_id: userId })
}

export function removeUserGroupMember(groupId: string, userId: string): Promise<void> {
  return apiSend('DELETE', `/user-groups/${groupId}/members/${userId}`)
}

export function listAdminUserGroups(): Promise<UserGroupResponse[]> {
  return apiGet('/admin/user-groups')
}

// --- Onboarding requests ---

export function createOnboardingRequest(
  targetEmail: string,
  targetUserGroupId: string,
): Promise<OnboardingRequestResponse> {
  return apiSend('POST', '/onboarding-requests', {
    target_email: targetEmail,
    target_user_group_id: targetUserGroupId,
  })
}

export function listPendingOnboardingRequests(): Promise<OnboardingRequestResponse[]> {
  return apiGet('/onboarding-requests')
}

export function listGroupOnboardingRequests(groupId: string): Promise<OnboardingRequestResponse[]> {
  return apiGet(`/user-groups/${groupId}/onboarding-requests`)
}

export function approveOnboardingRequest(requestId: string, password: string): Promise<OnboardingRequestResponse> {
  return apiSend('POST', `/onboarding-requests/${requestId}/approve`, { password })
}

export function rejectOnboardingRequest(
  requestId: string,
  decisionNotes?: string,
): Promise<OnboardingRequestResponse> {
  return apiSend('POST', `/onboarding-requests/${requestId}/reject`, { decision_notes: decisionNotes })
}

// --- Document groups ---

export function listDocumentGroups(): Promise<DocumentGroupResponse[]> {
  return apiGet('/document-groups')
}

export function createDocumentGroup(
  name: string,
  description?: string,
  metadata?: Record<string, unknown>,
): Promise<DocumentGroupResponse> {
  return apiSend('POST', '/document-groups', { name, description, metadata })
}

export function getDocumentGroup(groupId: string): Promise<DocumentGroupResponse> {
  return apiGet(`/document-groups/${groupId}`)
}

export function updateDocumentGroup(
  groupId: string,
  update: { name?: string; description?: string; metadata?: Record<string, unknown> },
): Promise<DocumentGroupResponse> {
  return apiSend('PATCH', `/document-groups/${groupId}`, update)
}

export function deactivateDocumentGroup(groupId: string): Promise<DocumentGroupResponse> {
  return apiSend('POST', `/document-groups/${groupId}/deactivate`)
}

export function reactivateDocumentGroup(groupId: string): Promise<DocumentGroupResponse> {
  return apiSend('POST', `/document-groups/${groupId}/reactivate`)
}

export function grantDocumentGroupAssociation(groupId: string, userGroupId: string): Promise<DocumentGroupAssociationResponse> {
  return apiSend('POST', `/document-groups/${groupId}/associations`, { user_group_id: userGroupId })
}

export function listDocumentGroupAssociations(groupId: string): Promise<DocumentGroupAssociationResponse[]> {
  return apiGet(`/document-groups/${groupId}/associations`)
}

export function revokeDocumentGroupAssociation(groupId: string, userGroupId: string): Promise<void> {
  return apiSend('DELETE', `/document-groups/${groupId}/associations/${userGroupId}`)
}
