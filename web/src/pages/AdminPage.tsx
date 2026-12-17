import { useEffect, useState, type FormEvent } from 'react'
import { ApiError } from '../api/client'
import {
    addUserGroupMember,
    approveOnboardingRequest,
    createAdminUser,
    createDocumentGroup,
    createOnboardingRequest,
    createUserGroup,
    deactivateDocumentGroup,
    deactivateUserGroup,
    deleteDocument,
    getAdminCosts,
    getDocumentGroup,
    getLlmKillSwitch,
    getUserGroup,
    grantDocumentGroupAssociation,
    listAdminDocuments,
    listAdminSessions,
    listAdminUserGroups,
    listAdminUsers,
    listDocumentGroupAssociations,
    listDocumentGroups,
    listGroupOnboardingRequests,
    listPendingOnboardingRequests,
    listUserGroups,
    reactivateDocumentGroup,
    rejectOnboardingRequest,
    removeUserGroupMember,
    revokeDocumentGroupAssociation,
    setLlmKillSwitch,
    transferUserGroupOwnership,
    updateAdminUser,
    updateDocumentGroup,
    updateUserGroup,
} from '../api/endpoints'
import { StatusBadge } from '../components/StatusBadge'
import { useAuth } from '../auth/useAuth'
import type {
    AdminCostSummaryResponse,
    AdminUserResponse,
    DocumentGroupAssociationResponse,
    DocumentGroupResponse,
    DocumentResponse,
    LlmKillSwitchResponse,
    OnboardingRequestResponse,
    Role,
    SessionResponse,
    UserGroupDetailResponse,
    UserGroupResponse,
    UserGroupSummary,
} from '../api/types'

type Tab = 'users' | 'documents' | 'sessions' | 'costs' | 'user-groups' | 'document-groups'

const TAB_LABELS: Record<Tab, string> = {
    users: 'Users',
    documents: 'Documents',
    sessions: 'Sessions',
    costs: 'Costs',
    'user-groups': 'User Groups',
    'document-groups': 'Document Groups',
}

export function AdminPage() {
    const { user } = useAuth()
    const isAdmin = user?.role === 'admin'
    // Users/Documents/Sessions/Costs stay fully admin-gated (backend-enforced
    // too - see require_admin) - User Groups / Document Groups are reachable
    // by any signed-in user, per ACCESS_CONTROL_DESIGN.md sec.7/8, just with
    // reduced (read-only, own-groups-only) content for non-admins.
    const visibleTabs: Tab[] = isAdmin
        ? ['users', 'documents', 'sessions', 'costs', 'user-groups', 'document-groups']
        : ['user-groups', 'document-groups']
    const [tab, setTab] = useState<Tab>(isAdmin ? 'users' : 'user-groups')

    return (
        <div>
            <h1>{isAdmin ? 'Admin' : 'Groups'}</h1>
            {isAdmin && <KillSwitchPanel />}
            <nav className="tabs">
                {visibleTabs.map((t) => (
                    <button key={t} className={tab === t ? 'active' : ''} onClick={() => setTab(t)}>
                        {TAB_LABELS[t]}
                    </button>
                ))}
            </nav>
            {tab === 'users' && <UsersTab />}
            {tab === 'documents' && <DocumentsTab />}
            {tab === 'sessions' && <SessionsTab />}
            {tab === 'costs' && <CostsTab />}
            {tab === 'user-groups' && <UserGroupsTab />}
            {tab === 'document-groups' && <DocumentGroupsTab />}
        </div>
    )
}

function KillSwitchPanel() {
    const [state, setState] = useState<LlmKillSwitchResponse | null>(null)
    const [infoOpen, setInfoOpen] = useState(false)
    const [busy, setBusy] = useState(false)
    const [error, setError] = useState<string | null>(null)

    useEffect(() => {
        getLlmKillSwitch()
            .then(setState)
            .catch(() => setError('Could not read the kill switch state'))
    }, [])

    async function toggle() {
        if (!state) return
        const turnOn = !state.enabled
        const message = turnOn
            ? 'Stop ALL AI features for EVERY user now (asking questions, search and uploads)?'
            : 'Turn AI features back on for everyone?'
        if (!window.confirm(message)) return
        setBusy(true)
        setError(null)
        try {
            setState(await setLlmKillSwitch(turnOn))
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Failed to change the kill switch')
        } finally {
            setBusy(false)
        }
    }

    const active = state?.enabled ?? false
    const locked = state?.forced_by_environment ?? false

    return (
        <section className={`kill-switch ${active ? 'kill-switch-active' : ''}`}>
            <div className="kill-switch-row">
                <button
                    type="button"
                    className={`kill-button ${active ? 'kill-button-resume' : ''}`}
                    onClick={toggle}
                    disabled={!state || busy || (locked && active)}
                >
                    {active ? 'Resume AI features' : 'Kill switch: stop all AI'}
                </button>
                <button
                    type="button"
                    className="info-button kill-info"
                    aria-label={infoOpen ? 'Hide kill switch explanation' : 'Show kill switch explanation'}
                    aria-expanded={infoOpen}
                    title="What does this do?"
                    onClick={() => setInfoOpen((value) => !value)}
                >
                    <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
                        <circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.3" />
                        <circle cx="8" cy="4.9" r="0.9" fill="currentColor" />
                        <path d="M8 7.2v4.3" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
                    </svg>
                </button>
                {state && (
                    <span className={`badge ${active ? 'badge-error' : 'badge-success'}`}>
                        {active ? 'AI is OFF' : 'AI is ON'}
                    </span>
                )}
            </div>
            {infoOpen && (
                <div className="info-panel kill-info-panel" role="note">
                    <strong>Use with caution.</strong> This is an emergency stop for runaway AI cost or abuse. While
                    it is on, every user gets a &quot;temporarily disabled&quot; error (HTTP 503) on asking questions,
                    search and document uploads, on all servers at once. Login, browsing documents and history keep
                    working. Requests already running may finish. Turn it back off with the same button.
                </div>
            )}
            {locked && (
                <p className="form-error">
                    The kill switch is forced on by the server environment (LLM_KILL_SWITCH) and cannot be turned off
                    here.
                </p>
            )}
            {error && <p className="form-error">{error}</p>}
        </section>
    )
}

function UsersTab() {
    const [users, setUsers] = useState<AdminUserResponse[]>([])
    const [groups, setGroups] = useState<UserGroupResponse[]>([])
    const [email, setEmail] = useState('')
    const [password, setPassword] = useState('')
    const [role, setRole] = useState<Role>('user')
    const [existingGroupId, setExistingGroupId] = useState('')
    const [error, setError] = useState<string | null>(null)

    function refresh() {
        listAdminUsers().then(setUsers)
        listAdminUserGroups().then(setGroups).catch(() => {})
    }

    useEffect(refresh, [])

    async function handleCreate(event: FormEvent) {
        event.preventDefault()
        setError(null)
        try {
            await createAdminUser(email, password, role, existingGroupId || undefined)
            setEmail('')
            setPassword('')
            setRole('user')
            setExistingGroupId('')
            refresh()
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Failed to create user')
        }
    }

    async function toggleActive(user: AdminUserResponse) {
        try {
            await updateAdminUser(user.id, { is_active: !user.is_active })
            refresh()
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Update failed')
        }
    }

    async function changeRole(user: AdminUserResponse, newRole: Role) {
        try {
            await updateAdminUser(user.id, { role: newRole })
            refresh()
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Update failed')
        }
    }

    return (
        <div>
            <form className="card inline-form" onSubmit={handleCreate}>
                <input type="email" placeholder="Email" required value={email} onChange={(e) => setEmail(e.target.value)} />
                <input
                    type="password"
                    placeholder="Password (min 8 chars)"
                    required
                    minLength={8}
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                />
                <select value={role} onChange={(e) => setRole(e.target.value as Role)}>
                    <option value="user">user</option>
                    <option value="admin">admin</option>
                </select>
                <select
                    value={existingGroupId}
                    onChange={(e) => setExistingGroupId(e.target.value)}
                    aria-label="Add to existing group"
                >
                    <option value="">No group (assign later)</option>
                    {groups.map((group) => (
                        <option key={group.id} value={group.id}>
                            {group.name}
                        </option>
                    ))}
                </select>
                <button type="submit" className="btn btn-primary">
                    Create user
                </button>
            </form>
            {error && <p className="form-error">{error}</p>}

            <table className="data-table">
                <thead>
                    <tr>
                        <th>Email</th>
                        <th>Role</th>
                        <th>Active</th>
                        <th>Created</th>
                        <th></th>
                    </tr>
                </thead>
                <tbody>
                    {users.map((user) => (
                        <tr key={user.id}>
                            <td>{user.email}</td>
                            <td>
                                <select value={user.role} onChange={(e) => changeRole(user, e.target.value as Role)}>
                                    <option value="user">user</option>
                                    <option value="admin">admin</option>
                                </select>
                            </td>
                            <td>{user.is_active ? 'Yes' : 'No'}</td>
                            <td>{new Date(user.created_at).toLocaleString()}</td>
                            <td>
                                <button type="button" className="btn btn-secondary" onClick={() => toggleActive(user)}>
                                    {user.is_active ? 'Deactivate' : 'Activate'}
                                </button>
                            </td>
                        </tr>
                    ))}
                </tbody>
            </table>

            <OnboardingQueue />
        </div>
    )
}

/** Admin's review queue for OnboardingRequests raised by group owners
 * (ACCESS_CONTROL_DESIGN.md §3, §8). Approval requires setting the new
 * account's initial password in the same action that creates it. */
function OnboardingQueue() {
    const [requests, setRequests] = useState<OnboardingRequestResponse[]>([])
    const [passwords, setPasswords] = useState<Record<string, string>>({})
    const [error, setError] = useState<string | null>(null)

    function refresh() {
        listPendingOnboardingRequests().then(setRequests).catch(() => {})
    }

    useEffect(refresh, [])

    async function handleApprove(request: OnboardingRequestResponse) {
        const password = passwords[request.id] ?? ''
        if (password.length < 8) {
            setError('Enter an initial password of at least 8 characters before approving.')
            return
        }
        setError(null)
        try {
            await approveOnboardingRequest(request.id, password)
            setPasswords((prev) => {
                const next = { ...prev }
                delete next[request.id]
                return next
            })
            refresh()
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Approval failed')
        }
    }

    async function handleReject(request: OnboardingRequestResponse) {
        setError(null)
        try {
            await rejectOnboardingRequest(request.id)
            refresh()
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Rejection failed')
        }
    }

    if (requests.length === 0) return null

    return (
        <div>
            <h2>Pending onboarding requests</h2>
            {error && <p className="form-error">{error}</p>}
            <table className="data-table">
                <thead>
                    <tr>
                        <th>Email</th>
                        <th>Target group</th>
                        <th>Requested by</th>
                        <th>Initial password</th>
                        <th></th>
                    </tr>
                </thead>
                <tbody>
                    {requests.map((request) => (
                        <tr key={request.id}>
                            <td>{request.target_email}</td>
                            <td className="mono small">{request.target_user_group_id}</td>
                            <td className="mono small">{request.requested_by}</td>
                            <td>
                                <input
                                    type="password"
                                    placeholder="Min 8 chars"
                                    value={passwords[request.id] ?? ''}
                                    onChange={(e) => setPasswords((prev) => ({ ...prev, [request.id]: e.target.value }))}
                                />
                            </td>
                            <td>
                                <button type="button" className="btn btn-primary" onClick={() => handleApprove(request)}>
                                    Approve
                                </button>{' '}
                                <button type="button" className="btn btn-secondary" onClick={() => handleReject(request)}>
                                    Reject
                                </button>
                            </td>
                        </tr>
                    ))}
                </tbody>
            </table>
        </div>
    )
}

function DocumentsTab() {
    const [documents, setDocuments] = useState<DocumentResponse[]>([])
    const [error, setError] = useState<string | null>(null)

    function refresh() {
        listAdminDocuments().then(setDocuments).catch(() => {})
    }

    useEffect(refresh, [])

    async function handleDelete(doc: DocumentResponse) {
        if (!window.confirm(`Delete "${doc.original_filename}"? This cannot be undone.`)) return
        setError(null)
        try {
            await deleteDocument(doc.id)
            refresh()
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Delete failed')
        }
    }

    return (
        <div>
            {error && <p className="form-error">{error}</p>}
            <table className="data-table">
                <thead>
                    <tr>
                        <th>Filename</th>
                        <th>Owner</th>
                        <th>Document Group</th>
                        <th>Status</th>
                        <th>Updated</th>
                        <th></th>
                    </tr>
                </thead>
                <tbody>
                    {documents.map((doc) => (
                        <tr key={doc.id}>
                            <td>{doc.original_filename}</td>
                            <td>{doc.owner_user_id ?? '[]'}</td>
                            <td className="mono small">{doc.document_group_id}</td>
                            <td>
                                <StatusBadge status={doc.status} />
                            </td>
                            <td>{new Date(doc.updated_at).toLocaleString()}</td>
                            <td>
                                {doc.can_delete && (
                                    <button type="button" className="btn btn-secondary" onClick={() => handleDelete(doc)}>
                                        Delete
                                    </button>
                                )}
                            </td>
                        </tr>
                    ))}
                </tbody>
            </table>
        </div>
    )
}

function SessionsTab() {
    const [sessions, setSessions] = useState<SessionResponse[]>([])

    useEffect(() => {
        listAdminSessions().then(setSessions)
    }, [])

    return (
        <table className="data-table">
            <thead>
                <tr>
                    <th>Title</th>
                    <th>Owner</th>
                    <th>Updated</th>
                </tr>
            </thead>
            <tbody>
                {sessions.map((session) => (
                    <tr key={session.id}>
                        <td>{session.title ?? 'New conversation'}</td>
                        <td>{session.owner_user_id}</td>
                        <td>{new Date(session.updated_at).toLocaleString()}</td>
                    </tr>
                ))}
            </tbody>
        </table>
    )
}

function CostsTab() {
    const [summary, setSummary] = useState<AdminCostSummaryResponse | null>(null)

    useEffect(() => {
        getAdminCosts().then(setSummary)
    }, [])

    if (!summary) return <p className="muted">Loading...</p>

    return (
        <div>
            <div className="stat-row">
                <div className="stat-tile">
                    <span className="stat-value">${summary.total_cost_usd.toFixed(4)}</span>
                    <span className="stat-label">Total cost</span>
                </div>
                <div className="stat-tile">
                    <span className="stat-value">{summary.total_prompt_tokens + summary.total_completion_tokens}</span>
                    <span className="stat-label">Total tokens</span>
                </div>
            </div>

            <h2>By user</h2>
            <table className="data-table">
                <thead>
                    <tr>
                        <th>User</th>
                        <th>Tokens</th>
                        <th>Cost</th>
                    </tr>
                </thead>
                <tbody>
                    {summary.by_user.map((row) => (
                        <tr key={row.owner_user_id ?? 'unattributed'}>
                            <td>{row.owner_user_id ?? 'Unattributed (no session)'}</td>
                            <td>{row.prompt_tokens + row.completion_tokens}</td>
                            <td>${row.cost_usd.toFixed(4)}</td>
                        </tr>
                    ))}
                </tbody>
            </table>

            <h2>By day</h2>
            <table className="data-table">
                <thead>
                    <tr>
                        <th>Day</th>
                        <th>Tokens</th>
                        <th>Cost</th>
                    </tr>
                </thead>
                <tbody>
                    {summary.by_day.map((row) => (
                        <tr key={row.day}>
                            <td>{row.day}</td>
                            <td>{row.prompt_tokens + row.completion_tokens}</td>
                            <td>${row.cost_usd.toFixed(4)}</td>
                        </tr>
                    ))}
                </tbody>
            </table>

            <h2>
                Top sessions{ ' ' }
                <span className="muted small">
                    (showing {summary.top_sessions.length} of {summary.total_sessions_with_cost})
                </span>
            </h2>
            <table className="data-table">
                <thead>
                    <tr>
                        <th>Session</th>
                        <th>Owner</th>
                        <th>Cost</th>
                    </tr>
                </thead>
                <tbody>
                    {summary.top_sessions.map((row) => (
                        <tr key={row.session_id}>
                            <td>{row.title ?? 'New conversation'}</td>
                            <td>{row.owner_user_id}</td>
                            <td>${row.cost_usd.toFixed(4)}</td>
                        </tr>
                    ))}
                </tbody>
            </table>

            <h2>
                Top traces{ ' ' }
                <span className="muted small">
                    (showing {summary.top_traces.length} of {summary.total_traces_with_cost})
                </span>
            </h2>
            <table className="data-table">
                <thead>
                    <tr>
                        <th>Trace</th>
                        <th>Cost</th>
                    </tr>
                </thead>
                <tbody>
                    {summary.top_traces.map((row) => (
                        <tr key={row.trace_id}>
                            <td className="mono">{row.trace_id}</td>
                            <td>${row.cost_usd.toFixed(4)}</td>
                        </tr>
                    ))}
                </tbody>
            </table>
        </div>
    )
}

/** ACCESS_CONTROL_DESIGN.md §8: list of the caller's groups (admin sees
 * every group system-wide via /admin/user-groups, for oversight), with a
 * roster/manage sub-view per group the caller owns (or any group, for
 * admin). Membership rows lack per-row ownership info for non-admins (the
 * lightweight /user-groups summary is intentionally id+name only), so
 * ownership is resolved by simply trying to load the detail and treating a
 * 403 as "not yours to manage" rather than duplicating the server's check. */
function UserGroupsTab() {
    const { user } = useAuth()
    const isAdmin = user?.role === 'admin'
    const [groups, setGroups] = useState<UserGroupSummary[] | UserGroupResponse[]>([])
    const [selectedGroupId, setSelectedGroupId] = useState<string | null>(null)
    const [createName, setCreateName] = useState('')
    const [createDescription, setCreateDescription] = useState('')
    const [error, setError] = useState<string | null>(null)

    function refresh() {
        const load = isAdmin ? listAdminUserGroups() : listUserGroups()
        load.then(setGroups).catch(() => {})
    }

    useEffect(refresh, [isAdmin])

    async function handleCreate(event: FormEvent) {
        event.preventDefault()
        setError(null)
        try {
            await createUserGroup(createName, createDescription || undefined)
            setCreateName('')
            setCreateDescription('')
            refresh()
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Failed to create group')
        }
    }

    return (
        <div className="two-column">
            <div className="column">
                <form className="card inline-form" onSubmit={handleCreate}>
                    <input placeholder="Group name" required value={createName} onChange={(e) => setCreateName(e.target.value)} />
                    <input
                        placeholder="Description (optional)"
                        value={createDescription}
                        onChange={(e) => setCreateDescription(e.target.value)}
                    />
                    <button type="submit" className="btn btn-primary">
                        Create group
                    </button>
                </form>
                {error && <p className="form-error">{error}</p>}

                <table className="data-table">
                    <thead>
                        <tr>
                            <th>Name</th>
                            {isAdmin && <th>Owner</th>}
                            <th></th>
                        </tr>
                    </thead>
                    <tbody>
                        {groups.map((group) => {
                            // A plain member of a group they don't own has nothing to
                            // manage there (ACCESS_CONTROL_DESIGN.md sec.1/7 - roster and
                            // controls are owner/admin-only) - showing "Manage" anyway
                            // would just dead-end in the "forbidden" message below once
                            // clicked. Admin can always manage any group.
                            const canManage = isAdmin || group.owner_id === user?.id
                            return (
                                <tr key={group.id}>
                                    <td>{group.name}</td>
                                    {isAdmin && <td className="mono small">{group.owner_id}</td>}
                                    <td>
                                        {canManage ? (
                                            <button
                                                type="button"
                                                className="btn btn-secondary"
                                                onClick={() => setSelectedGroupId(group.id)}
                                            >
                                                Manage
                                            </button>
                                        ) : (
                                            <span className="muted small">Member only</span>
                                        )}
                                    </td>
                                </tr>
                            )
                        })}
                        {groups.length === 0 && (
                            <tr>
                                <td colSpan={isAdmin ? 3 : 2} className="muted">
                                    No groups yet.
                                </td>
                            </tr>
                        )}
                    </tbody>
                </table>
            </div>

            <div className="column">
                {selectedGroupId ? (
                    <UserGroupDetail key={selectedGroupId} groupId={selectedGroupId} onChanged={refresh} />
                ) : (
                    <p className="muted">Select a group to manage it.</p>
                )}
            </div>
        </div>
    )
}

function UserGroupDetail({ groupId, onChanged }: { groupId: string; onChanged: () => void }) {
    const [detail, setDetail] = useState<UserGroupDetailResponse | null>(null)
    const [requests, setRequests] = useState<OnboardingRequestResponse[]>([])
    const [forbidden, setForbidden] = useState(false)
    const [error, setError] = useState<string | null>(null)

    const [nameEdit, setNameEdit] = useState('')
    const [descEdit, setDescEdit] = useState('')
    const [newMemberId, setNewMemberId] = useState('')
    const [newOwnerId, setNewOwnerId] = useState('')
    const [onboardEmail, setOnboardEmail] = useState('')

    function refresh() {
        setError(null)
        getUserGroup(groupId)
            .then((loaded) => {
                setForbidden(false)
                setDetail(loaded)
                setNameEdit(loaded.name)
                setDescEdit(loaded.description ?? '')
            })
            .catch((err) => {
                if (err instanceof ApiError && err.status === 403) {
                    setForbidden(true)
                } else {
                    setError(err instanceof ApiError ? String(err.detail) : 'Failed to load group')
                }
            })
        listGroupOnboardingRequests(groupId).then(setRequests).catch(() => {})
    }

    useEffect(refresh, [groupId])

    async function handleUpdate(event: FormEvent) {
        event.preventDefault()
        setError(null)
        try {
            await updateUserGroup(groupId, { description: descEdit || undefined })
            refresh()
            onChanged()
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Update failed')
        }
    }

    async function handleRename(event: FormEvent) {
        event.preventDefault()
        setError(null)
        try {
            await updateUserGroup(groupId, { name: nameEdit.trim() })
            refresh()
            onChanged()
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Rename failed')
        }
    }

    async function handleDeactivate() {
        if (!window.confirm('Deactivate this group? Any member whose only active group is this one blocks the action.')) return
        setError(null)
        try {
            await deactivateUserGroup(groupId)
            refresh()
            onChanged()
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Deactivate failed')
        }
    }

    async function handleAddMember(event: FormEvent) {
        event.preventDefault()
        setError(null)
        try {
            await addUserGroupMember(groupId, newMemberId)
            setNewMemberId('')
            refresh()
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Failed to add member')
        }
    }

    async function handleRemoveMember(userId: string) {
        setError(null)
        try {
            await removeUserGroupMember(groupId, userId)
            refresh()
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Failed to remove member')
        }
    }

    async function handleTransfer(event: FormEvent) {
        event.preventDefault()
        setError(null)
        try {
            await transferUserGroupOwnership(groupId, newOwnerId)
            setNewOwnerId('')
            refresh()
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Transfer failed')
        }
    }

    async function handleRaiseOnboarding(event: FormEvent) {
        event.preventDefault()
        setError(null)
        try {
            await createOnboardingRequest(onboardEmail, groupId)
            setOnboardEmail('')
            refresh()
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Failed to raise request')
        }
    }

    if (forbidden) {
        return <p className="muted">You are not this group's owner, so its roster and controls aren't visible.</p>
    }
    if (!detail) return <p className="muted">Loading...</p>

    return (
        <div className="card">
            <h2>{detail.name}</h2>
            {detail.is_deactivated && <span className="badge badge-error">deactivated</span>}
            {error && <p className="form-error">{error}</p>}

            <form className="inline-form" onSubmit={handleRename}>
                <input
                    aria-label="Group name"
                    placeholder="Group name"
                    value={nameEdit}
                    onChange={(e) => setNameEdit(e.target.value)}
                    required
                />
                <button type="submit" className="btn btn-secondary" disabled={!nameEdit.trim() || nameEdit.trim() === detail.name}>
                    Rename
                </button>
            </form>
            <form className="inline-form" onSubmit={handleUpdate}>
                <input aria-label="Description" placeholder="Description" value={descEdit} onChange={(e) => setDescEdit(e.target.value)} />
                <button type="submit" className="btn btn-secondary">
                    Save description
                </button>
            </form>

            <h3>Members</h3>
            <table className="data-table">
                <thead>
                    <tr>
                        <th>Email</th>
                        <th>Owner</th>
                        <th>Joined</th>
                        <th></th>
                    </tr>
                </thead>
                <tbody>
                    {detail.members.map((member) => (
                        <tr key={member.user_id}>
                            <td>{member.email}</td>
                            <td>{member.is_owner ? 'Yes' : 'No'}</td>
                            <td>{new Date(member.joined_at).toLocaleString()}</td>
                            <td>
                                {!member.is_owner && (
                                    <button type="button" className="btn btn-secondary" onClick={() => handleRemoveMember(member.user_id)}>
                                        Remove
                                    </button>
                                )}
                            </td>
                        </tr>
                    ))}
                </tbody>
            </table>

            <form className="inline-form" onSubmit={handleAddMember}>
                <input
                    placeholder="User id to add"
                    required
                    value={newMemberId}
                    onChange={(e) => setNewMemberId(e.target.value)}
                />
                <button type="submit" className="btn btn-secondary">
                    Add member
                </button>
            </form>

            <form className="inline-form" onSubmit={handleTransfer}>
                <input
                    placeholder="New owner user id"
                    required
                    value={newOwnerId}
                    onChange={(e) => setNewOwnerId(e.target.value)}
                />
                <button type="submit" className="btn btn-secondary">
                    Transfer ownership
                </button>
            </form>

            <p>
                <button type="button" className="btn btn-secondary" onClick={handleDeactivate} disabled={detail.is_deactivated}>
                    {detail.is_deactivated ? 'Deactivated' : 'Deactivate group'}
                </button>
            </p>

            <h3>Onboarding requests</h3>
            <ul className="document-list">
                {requests.map((request) => (
                    <li key={request.id} className="document-list-item">
                        <span className="document-list-name">{request.target_email}</span>
                        <span>
                            <span className={`badge badge-${
                                request.status === 'APPROVED' ? 'success' : request.status === 'REJECTED' ? 'error' : 'progress'
                            }`}>
                                {request.status}
                            </span>
                        </span>
                    </li>
                ))}
                {requests.length === 0 && <li className="muted">No requests yet.</li>}
            </ul>

            <form className="inline-form" onSubmit={handleRaiseOnboarding}>
                <input
                    type="email"
                    placeholder="New person's email"
                    required
                    value={onboardEmail}
                    onChange={(e) => setOnboardEmail(e.target.value)}
                />
                <button type="submit" className="btn btn-secondary">
                    Raise onboarding request
                </button>
            </form>
        </div>
    )
}

/** Document group management, extended from Admin-only to any real user
 * only reach via a granted User Group (not their own) is still listed -
 * needed to pick it for upload/query - just without management controls. */
export function DocumentGroupsTab() {
    const { user } = useAuth()
    const isAdmin = user?.role === 'admin'
    const [groups, setGroups] = useState<DocumentGroupResponse[]>([])
    const [selectedGroupId, setSelectedGroupId] = useState<string | null>(null)
    const [createName, setCreateName] = useState('')
    const [createDescription, setCreateDescription] = useState('')
    const [error, setError] = useState<string | null>(null)

    function refresh() {
        listDocumentGroups()
            .then(setGroups)
            .catch((err) => setError(err instanceof ApiError ? String(err.detail) : 'Failed to load document groups'))
    }

    useEffect(refresh, [])

    async function handleCreate(event: FormEvent) {
        event.preventDefault()
        setError(null)
        try {
            await createDocumentGroup(createName, createDescription || undefined)
            setCreateName('')
            setCreateDescription('')
            refresh()
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Failed to create document group')
        }
    }

    async function handleDeactivate(group: DocumentGroupResponse) {
        setError(null)
        try {
            await deactivateDocumentGroup(group.id)
            refresh()
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Deactivate failed')
        }
    }

    async function handleReactivate(group: DocumentGroupResponse) {
        setError(null)
        try {
            await reactivateDocumentGroup(group.id)
            refresh()
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Reactivate failed')
        }
    }

    return (
        <div className="two-column">
            <div className="column">
                <form className="card inline-form" onSubmit={handleCreate}>
                    <input placeholder="Name" required value={createName} onChange={(e) => setCreateName(e.target.value)} />
                    <input
                        placeholder="Description (optional)"
                        value={createDescription}
                        onChange={(e) => setCreateDescription(e.target.value)}
                    />
                    <button type="submit" className="btn btn-primary">
                        Create document group
                    </button>
                </form>
                {error && <p className="form-error">{error}</p>}

                <table className="data-table">
                    <thead>
                        <tr>
                            <th>Name</th>
                            {isAdmin && <th>Owner</th>}
                            <th>Status</th>
                            <th></th>
                        </tr>
                    </thead>
                    <tbody>
                        {groups.map((group) => {
                            const canManage = isAdmin || group.owner_id === user?.id
                            return (
                                <tr key={group.id}>
                                    <td>{group.name}</td>
                                    {isAdmin && <td className="mono small">{group.owner_id ?? '[]'}</td>}
                                    <td>
                                        {group.is_deactivated ? (
                                            <span className="badge badge-error">deactivated</span>
                                        ) : (
                                            <span className="badge badge-success">active</span>
                                        )}
                                    </td>
                                    <td>
                                        {canManage ? (
                                            <>
                                                <button
                                                    type="button"
                                                    className="btn btn-secondary"
                                                    onClick={() => setSelectedGroupId(group.id)}
                                                >
                                                    Manage
                                                </button>{' '}
                                                {group.is_deactivated ? (
                                                    <button
                                                        type="button"
                                                        className="btn btn-secondary"
                                                        onClick={() => handleReactivate(group)}
                                                    >
                                                        Reactivate
                                                    </button>
                                                ) : (
                                                    <button
                                                        type="button"
                                                        className="btn btn-secondary"
                                                        onClick={() => handleDeactivate(group)}
                                                    >
                                                        Deactivate
                                                    </button>
                                                )}
                                            </>
                                        ) : (
                                            <span className="muted small">Access only</span>
                                        )}
                                    </td>
                                </tr>
                            )
                        })}
                        {groups.length === 0 && (
                            <tr>
                                <td colSpan={isAdmin ? 4 : 3} className="muted">
                                    No document groups yet.
                                </td>
                            </tr>
                        )}
                    </tbody>
                </table>
            </div>

            <div className="column">
                {selectedGroupId ? (
                    <DocumentGroupDetail key={selectedGroupId} groupId={selectedGroupId} onChanged={refresh} />
                ) : (
                    <p className="muted">Select a document group to edit it or manage access.</p>
                )}
            </div>
        </div>
    )
}

function DocumentGroupDetail({ groupId, onChanged }: { groupId: string; onChanged: () => void }) {
    const { user } = useAuth()
    const isAdmin = user?.role === 'admin'
    const [group, setGroup] = useState<DocumentGroupResponse | null>(null)
    const [associations, setAssociations] = useState<DocumentGroupAssociationResponse[]>([])
    const [allUserGroups, setAllUserGroups] = useState<(UserGroupSummary | UserGroupResponse)[]>([])
    const [nameEdit, setNameEdit] = useState('')
    const [descEdit, setDescEdit] = useState('')
    const [grantGroupId, setGrantGroupId] = useState('')
    const [error, setError] = useState<string | null>(null)

    function refresh() {
        setError(null)
        getDocumentGroup(groupId)
            .then((loaded) => {
                setGroup(loaded)
                setNameEdit(loaded.name)
                setDescEdit(loaded.description ?? '')

                // The associations/grantable-groups sub-view is owner-or-admin-only
                // server-side (same as a User Group's roster) - derive that
                // directly from the group we just loaded (which any reachable
                // caller, not just the owner, can fetch) rather than inferring it
                // from a second request's 403, which would race independently
                // against this one and could flash the manage UI first.
                if (isAdmin || loaded.owner_id === user?.id) {
                    listDocumentGroupAssociations(groupId).then(setAssociations).catch(() => {})
                    const load = isAdmin ? listAdminUserGroups() : listUserGroups()
                    load.then(setAllUserGroups).catch(() => {})
                }
            })
            .catch((err) => setError(err instanceof ApiError ? String(err.detail) : 'Failed to load document group'))
    }

    useEffect(refresh, [groupId, isAdmin, user?.id])

    async function handleUpdate(event: FormEvent) {
        event.preventDefault()
        setError(null)
        try {
            await updateDocumentGroup(groupId, { description: descEdit || undefined })
            refresh()
            onChanged()
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Update failed')
        }
    }

    async function handleRename(event: FormEvent) {
        event.preventDefault()
        setError(null)
        try {
            await updateDocumentGroup(groupId, { name: nameEdit.trim() })
            refresh()
            onChanged()
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Rename failed')
        }
    }

    async function handleGrant(event: FormEvent) {
        event.preventDefault()
        if (!grantGroupId) return
        setError(null)
        try {
            await grantDocumentGroupAssociation(groupId, grantGroupId)
            setGrantGroupId('')
            refresh()
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Grant failed')
        }
    }

    async function handleRevoke(userGroupId: string) {
        setError(null)
        try {
            await revokeDocumentGroupAssociation(groupId, userGroupId)
            refresh()
        } catch (err) {
            setError(err instanceof ApiError ? String(err.detail) : 'Revoke failed')
        }
    }

    if (!group) return <p className="muted">Loading...</p>
    if (!isAdmin && group.owner_id !== user?.id) {
        return <p className="muted">You are not this group's owner, so its access grants aren't visible.</p>
    }

    const userGroupName = (id: string) => allUserGroups.find((g) => g.id === id)?.name ?? id
    const grantableGroups = allUserGroups.filter((g) => !associations.some((a) => a.user_group_id === g.id))

    return (
        <div className="card">
            <h2>{group.name}</h2>
            {error && <p className="form-error">{error}</p>}

            <form className="inline-form" onSubmit={handleRename}>
                <input
                    aria-label="Group name"
                    placeholder="Group name"
                    value={nameEdit}
                    onChange={(e) => setNameEdit(e.target.value)}
                    required
                />
                <button type="submit" className="btn btn-secondary" disabled={!nameEdit.trim() || nameEdit.trim() === group.name}>
                    Rename
                </button>
            </form>
            <form className="inline-form" onSubmit={handleUpdate}>
                <input aria-label="Description" placeholder="Description" value={descEdit} onChange={(e) => setDescEdit(e.target.value)} />
                <button type="submit" className="btn btn-secondary">
                    Save description
                </button>
            </form>

            <h3>Associated user groups</h3>
            <table className="data-table">
                <thead>
                    <tr>
                        <th>User group</th>
                        <th></th>
                    </tr>
                </thead>
                <tbody>
                    {associations.map((assoc) => (
                        <tr key={assoc.id}>
                            <td>{userGroupName(assoc.user_group_id)}</td>
                            <td>
                                <button type="button" className="btn btn-secondary" onClick={() => handleRevoke(assoc.user_group_id)}>
                                    Revoke
                                </button>
                            </td>
                        </tr>
                    ))}
                    {associations.length === 0 && (
                        <tr>
                            <td colSpan={2} className="muted">
                                No user groups granted access yet.
                            </td>
                        </tr>
                    )}
                </tbody>
            </table>

            <form className="inline-form" onSubmit={handleGrant}>
                <select value={grantGroupId} onChange={(e) => setGrantGroupId(e.target.value)} required>
                    <option value="">Select a user group</option>
                    {grantableGroups.map((g) => (
                        <option key={g.id} value={g.id}>
                            {g.name}
                        </option>
                    ))}
                </select>
                <button type="submit" className="btn btn-secondary">
                    Grant access
                </button>
            </form>
        </div>
    )
}
