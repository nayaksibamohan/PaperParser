import { useEffect, useRef, useState } from 'react'
import { sseUrl } from '../api/client'

interface StageEvent {
  id?: number
  stage?: string
  message?: string | null
  created_at?: string
  done?: boolean
  timed_out?: boolean
}

type ConnectionState = 'connecting' | 'open' | 'lost' | 'timed_out' | 'done'

/** Live view of one document's processing stages, driven by
 * GET /documents/{id}/events/stream (app/routers/documents.py). The stream
 * replays the full history on connect, then keeps pushing new stages as the
 * worker makes progress, ending with a {done: true} marker - which we close
 * the connection on ourselves, since EventSource otherwise auto-reconnects on
 * any connection close, including a clean server-side one.
 *
 * Each stage name is the same string as the document's status
 * (app/doc_status.py writes both together), so onStage lets the parent keep
 * the document list's status badge in step with the stream.
 *
 * If the connection drops, or the server stops the stream at its time limit,
 * the timeline says so and offers a Reconnect button instead of silently
 * going quiet. Reconnecting replays the full history, so nothing is missed. */
export function DocumentStageTimeline({
  documentId,
  onDone,
  onStage,
}: {
  documentId: string
  onDone?: () => void
  onStage?: (documentId: string, stage: string, message: string | null) => void
}) {
  const [events, setEvents] = useState<StageEvent[]>([])
  const [connection, setConnection] = useState<ConnectionState>('connecting')
  // Bumped by the Reconnect button to reopen the stream for the same document.
  const [attempt, setAttempt] = useState(0)

  // Kept in refs so a new callback identity from the parent doesn't tear down
  // and reopen the SSE connection (which listing them as effect deps would).
  const onDoneRef = useRef(onDone)
  const onStageRef = useRef(onStage)
  useEffect(() => {
    onDoneRef.current = onDone
    onStageRef.current = onStage
  }, [onDone, onStage])

  useEffect(() => {
    setEvents([])
    setConnection('connecting')

    // sseUrl is async (it renews an expiring access token first), so the
    // stream opens a moment later; `cancelled` covers unmount in between.
    let cancelled = false
    let source: EventSource | null = null

    const open = async () => {
      let url: string
      try {
        url = await sseUrl(`/documents/${documentId}/events/stream`)
        if (cancelled) return
        source = new EventSource(url)
      } catch {
        if (!cancelled) setConnection('lost')
        return
      }
      attach(source)
    }

    const attach = (source: EventSource) => {

    source.onopen = () => setConnection('open')

    source.onmessage = (message) => {
      let payload: StageEvent
      try {
        payload = JSON.parse(message.data)
      } catch {
        return // ignore a malformed frame rather than crash the page
      }
      if (payload.done) {
        source.close()
        setConnection(payload.timed_out ? 'timed_out' : 'done')
        onDoneRef.current?.()
        return
      }
      setConnection('open')
      setEvents((prev) => [...prev, payload])
      if (payload.stage) onStageRef.current?.(documentId, payload.stage, payload.message ?? null)
    }

    source.onerror = () => {
      // A dropped connection (e.g. the API restarted, the network blipped, or
      // auth expired) - stop the browser's endless auto-retry and tell the
      // user, who can reconnect explicitly.
      source.close()
      setConnection((prev) => (prev === 'done' || prev === 'timed_out' ? prev : 'lost'))
    }
    }

    void open()

    return () => {
      cancelled = true
      source?.close()
    }
  }, [documentId, attempt])

  const reconnect = () => setAttempt((n) => n + 1)

  return (
    <div>
      <ol className="stage-timeline">
        {events.map((event, index) => (
          <li key={event.id ?? index} className="stage-timeline-item">
            <span className="stage-timeline-stage">{event.stage}</span>
            {event.message && <span className="stage-timeline-message">{event.message}</span>}
          </li>
        ))}
        {events.length === 0 && (connection === 'connecting' || connection === 'open') && (
          <li className="stage-timeline-empty">Waiting for updates</li>
        )}
      </ol>

      {connection === 'lost' && (
        <div className="stage-timeline-notice stage-timeline-notice-error" role="alert">
          <span>Connection lost. Live updates have stopped; the document may still be processing.</span>
          <button type="button" className="btn btn-secondary" onClick={reconnect}>
            Reconnect
          </button>
        </div>
      )}
      {connection === 'timed_out' && (
        <div className="stage-timeline-notice" role="status">
          <span>Stopped watching after 30 minutes. The document may still be processing.</span>
          <button type="button" className="btn btn-secondary" onClick={reconnect}>
            Keep watching
          </button>
        </div>
      )}
    </div>
  )
}
