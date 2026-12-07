import { useCallback, useEffect, useState, type FormEvent } from 'react'
import { ApiError } from '../api/client'
import {
  createSession,
  getSession,
  getSessionCost,
  getTraceCost,
  listDocumentGroups,
  listSessions,
  listUserGroups,
  postSessionMessage,
  postSessionMessageStream,
} from '../api/endpoints'
import { CitationsList } from '../components/CitationsList'
import { CostBadge } from '../components/CostBadge'
import { FaithfulnessBadge } from '../components/FaithfulnessBadge'
import { MessageInfo } from '../components/MessageInfo'
import { FeedbackButtons } from '../components/FeedbackButtons'
import type {
  CostBreakdownResponse,
  DocumentGroupResponse,
  QueryMode,
  SessionDetailResponse,
  SessionResponse,
  UserGroupSummary,
} from '../api/types'

type TraceCosts = Record<string, CostBreakdownResponse>

const MODE_OPTIONS: { value: QueryMode; label: string; hint: string }[] = [
  { value: 'standard', label: 'Standard', hint: 'Rewrite, retrieve, rerank, then answer with citations.' },
  { value: 'streaming', label: 'Streaming', hint: 'Same pipeline as Standard, but the answer appears as it is written.' },
  { value: 'agentic', label: 'Agentic', hint: 'The model chooses its own tools and can retry; slower, costs more.' },
  { value: 'search', label: 'Sources only', hint: 'Retrieval only: shows matching passages, no generated answer.' },
]

/** Per-turn details that the persisted message history doesn't store. */
interface TurnMeta {
  mode: QueryMode
  iterations?: number | null
  toolCalls?: string[]
  toolErrors?: string[]
}

/** A streamed turn that is still arriving (or has just finished but isn't in the saved history yet). */
interface PendingTurn {
  question: string
  answer: string
  traceId: string | null
}

/** Which pipeline produced an answer, plus the agent's steps when relevant.
 * Only known for turns sent during this page visit - the saved history
 * doesn't record the mode. */
function ModeSummary({ meta }: { meta: TurnMeta | undefined }) {
  if (!meta) return null
  const label = MODE_OPTIONS.find((o) => o.value === meta.mode)?.label ?? meta.mode
  const calls = meta.toolCalls ?? []
  return (
    <span className="muted">
      Mode: {label}
      {meta.mode === 'agentic' && (
        <>
          {' '}
          · {meta.iterations ?? 0} step{meta.iterations === 1 ? '' : 's'}
          {calls.length > 0 && <> · tools: {calls.join(', ')}</>}
          {(meta.toolErrors?.length ?? 0) > 0 && <> · {meta.toolErrors?.length} tool error(s)</>}
        </>
      )}
    </span>
  )
}

export function QueryPage() {
  const [sessions, setSessions] = useState<SessionResponse[]>([])
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null)
  const [detail, setDetail] = useState<SessionDetailResponse | null>(null)
  const [sessionCost, setSessionCost] = useState<CostBreakdownResponse | null>(null)
  const [turnCosts, setTurnCosts] = useState<TraceCosts>({})
  const [question, setQuestion] = useState('')
  const [isSending, setIsSending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [mode, setMode] = useState<QueryMode>('standard')
  const [maxIterations, setMaxIterations] = useState(4)
  const [turnMeta, setTurnMeta] = useState<Record<string, TurnMeta>>({})
  const [pending, setPending] = useState<PendingTurn | null>(null)

  // The User Group + Document Group pair the caller wants to query through.
  // Supplied per message (not fixed at session creation - see
  // ACCESS_CONTROL_DESIGN.md §5), but kept as plain component state so it
  // carries over between messages within the same page visit rather than
  // resetting on every send.
  const [userGroups, setUserGroups] = useState<UserGroupSummary[]>([])
  const [documentGroups, setDocumentGroups] = useState<DocumentGroupResponse[]>([])
  const [userGroupId, setUserGroupId] = useState('')
  const [documentGroupId, setDocumentGroupId] = useState('')

  useEffect(() => {
    listSessions().then((loaded) => {
      setSessions(loaded)
      if (loaded.length > 0) setActiveSessionId(loaded[0].id)
    })
  }, [])

  useEffect(() => {
    listUserGroups().then(setUserGroups).catch(() => {})
    listDocumentGroups().then(setDocumentGroups).catch(() => {})
  }, [])

  const loadSessionDetail = useCallback(async (sessionId: string) => {
    const [loadedDetail, cost] = await Promise.all([
      getSession(sessionId),
      getSessionCost(sessionId),
    ])
    setDetail(loadedDetail)
    setSessionCost(cost)

    const traceIds = Array.from(
      new Set(
        loadedDetail.messages
          .filter((m) => m.role === 'assistant' && m.trace_id)
          .map((m) => m.trace_id as string),
      ),
    )
    const fetched = await Promise.all(
      traceIds.map(async (traceId) => {
        try {
          return [traceId, await getTraceCost(traceId)] as const
        } catch {
          return [traceId, null] as const
        }
      }),
    )
    setTurnCosts((prev) => {
      const next = { ...prev }
      for (const [traceId, cost] of fetched) if (cost) next[traceId] = cost
      return next
    })
  }, [])

  useEffect(() => {
    if (activeSessionId) void loadSessionDetail(activeSessionId)
    else setDetail(null)
  }, [activeSessionId, loadSessionDetail])

  async function handleNewSession() {
    const session = await createSession()
    setSessions((prev) => [session, ...prev])
    setActiveSessionId(session.id)
  }

  async function handleSend(event: FormEvent) {
    event.preventDefault()
    if (!activeSessionId || !question.trim() || !userGroupId || !documentGroupId || isSending) return
    setError(null)
    setIsSending(true)
    const submitted = question
    setQuestion('')
    try {
      if (mode === 'streaming') {
        await sendStreaming(activeSessionId, submitted)
      } else {
        const response = await postSessionMessage(activeSessionId, submitted, userGroupId, documentGroupId, {
          mode,
          maxIterations,
        })
        setTurnCosts((prev) => ({
          ...prev,
          [response.trace_id]: {
            prompt_tokens: response.prompt_tokens,
            completion_tokens: response.completion_tokens,
            cost_usd: response.cost_usd,
            calls: [],
          },
        }))
        setTurnMeta((prev) => ({
          ...prev,
          [response.trace_id]: {
            mode,
            iterations: response.iterations,
            toolCalls: response.tool_calls_made,
            toolErrors: response.tool_errors,
          },
        }))
      }
      await loadSessionDetail(activeSessionId)
      // A brand-new session had no title until this exchange gave it one
      // (see api.py's set_title_if_unset) - refresh the sidebar to show it.
      setSessions(await listSessions())
    } catch (err) {
      setError(err instanceof ApiError ? String(err.detail) : err instanceof Error ? err.message : 'Failed to send message')
      setQuestion(submitted)
    } finally {
      setPending(null)
      setIsSending(false)
    }
  }

  /** Streams the answer into `pending` token by token. Resolves once the
   * server has saved the turn (it does so just before sending `done`), so
   * the caller can reload the session straight afterwards. */
  async function sendStreaming(sessionId: string, submitted: string) {
    setPending({ question: submitted, answer: '', traceId: null })
    const outcome: { error: string | null } = { error: null }
    try {
      await postSessionMessageStream(sessionId, submitted, userGroupId, documentGroupId, (event) => {
        if ('delta' in event) {
          setPending((prev) => (prev ? { ...prev, answer: prev.answer + event.delta } : prev))
        } else if ('redacted' in event) {
          setPending((prev) => (prev ? { ...prev, answer: event.message } : prev))
        } else if ('done' in event) {
          // The server may ask us to replace what was streamed (failed
          // faithfulness check, or PII found in the output).
          setPending((prev) =>
            prev
              ? { ...prev, traceId: event.trace_id, answer: event.retract && event.corrected_answer ? event.corrected_answer : prev.answer }
              : prev,
          )
          setTurnMeta((prev) => ({ ...prev, [event.trace_id]: { mode: 'streaming' } }))
        } else if ('error' in event) {
          outcome.error = 'The answer could not be generated. Please try again.'
        }
      })
    } catch (err) {
      setPending(null)
      throw err
    }
    if (outcome.error) {
      setPending(null)
      throw new Error(outcome.error)
    }
  }

  return (
    <div className="query-layout">
      <aside className="session-sidebar">
        <button type="button" className="btn btn-primary btn-block" onClick={handleNewSession}>
          + New session
        </button>
        <ul className="session-list">
          {sessions.map((session) => (
            <li
              key={session.id}
              className={`session-list-item ${session.id === activeSessionId ? 'selected' : ''}`}
              onClick={() => setActiveSessionId(session.id)}
            >
              {session.title ?? 'New conversation'}
            </li>
          ))}
        </ul>
      </aside>

      <section className="chat-panel">
        {!activeSessionId && <p className="muted">Create a session to start asking questions.</p>}

        {activeSessionId && (
          <>
            <div className="chat-header">
              <h1>{detail?.title ?? 'New conversation'}</h1>
              {sessionCost && (
                <CostBadge
                  promptTokens={sessionCost.prompt_tokens}
                  completionTokens={sessionCost.completion_tokens}
                  costUsd={sessionCost.cost_usd}
                />
              )}
            </div>

            <div className="chat-messages">
              {detail?.messages.map((message) => (
                <div key={message.id} className={`chat-message chat-message-${message.role}`}>
                  <p>{message.content}</p>
                  {message.role === 'assistant' && (
                    <>
                      {message.trace_id && <FeedbackButtons traceId={message.trace_id} />}
                      <MessageInfo>
                        <CitationsList citations={message.citations} />
                        <div className="chat-message-footer">
                          <FaithfulnessBadge faithfulness={message.faithfulness} />
                          {message.trace_id && <ModeSummary meta={turnMeta[message.trace_id]} />}
                          {message.trace_id && turnCosts[message.trace_id] && (
                            <CostBadge
                              promptTokens={turnCosts[message.trace_id].prompt_tokens}
                              completionTokens={turnCosts[message.trace_id].completion_tokens}
                              costUsd={turnCosts[message.trace_id].cost_usd}
                            />
                          )}
                        </div>
                      </MessageInfo>
                    </>
                  )}
                </div>
              ))}
              {pending && !detail?.messages.some((m) => pending.traceId && m.trace_id === pending.traceId) && (
                <>
                  <div className="chat-message chat-message-user">
                    <p>{pending.question}</p>
                  </div>
                  <div className="chat-message chat-message-assistant">
                    <p>{pending.answer || 'Thinking...'}</p>
                  </div>
                </>
              )}
            </div>
            {detail?.messages.length === 0 && !pending && <p className="muted">Ask your first question below.</p>}

            {error && <p className="form-error">{error}</p>}

            <div className="inline-form">
              <select
                value={mode}
                onChange={(e) => setMode(e.target.value as QueryMode)}
                aria-label="Answer mode"
                title={MODE_OPTIONS.find((o) => o.value === mode)?.hint}
                disabled={isSending}
              >
                {MODE_OPTIONS.map((option) => (
                  <option key={option.value} value={option.value}>
                    {option.label}
                  </option>
                ))}
              </select>
              {mode === 'agentic' && (
                <label className="muted">
                  Max steps{' '}
                  <input
                    type="number"
                    min={1}
                    max={10}
                    value={maxIterations}
                    onChange={(e) => setMaxIterations(Math.min(10, Math.max(1, Number(e.target.value) || 1)))}
                    disabled={isSending}
                    style={{ width: '4rem' }}
                  />
                </label>
              )}
              <select
                value={userGroupId}
                onChange={(e) => setUserGroupId(e.target.value)}
                aria-label="User group"
              >
                <option value="">Select a user group</option>
                {userGroups.map((group) => (
                  <option key={group.id} value={group.id}>
                    {group.name}
                  </option>
                ))}
              </select>
              <select
                value={documentGroupId}
                onChange={(e) => setDocumentGroupId(e.target.value)}
                aria-label="Document group"
              >
                <option value="">Select a document group</option>
                {documentGroups.map((group) => (
                  <option key={group.id} value={group.id}>
                    {group.name}
                  </option>
                ))}
              </select>
            </div>

            <form className="chat-input" onSubmit={handleSend}>
              <input
                type="text"
                placeholder="Ask a question about your papers"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                maxLength={8000}
                disabled={isSending}
              />
              <button
                type="submit"
                className="btn btn-primary"
                disabled={isSending || !question.trim() || !userGroupId || !documentGroupId}
              >
                {isSending ? 'Asking...' : mode === 'search' ? 'Search' : 'Ask'}
              </button>
            </form>
          </>
        )}
      </section>
    </div>
  )
}
