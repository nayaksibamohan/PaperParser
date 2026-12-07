// Matches the status strings app/doc_status.py's STATUS_* constants use -
// kept as plain strings (not a shared enum) since the frontend and backend
// are intentionally decoupled, see the plan's "separate module" note.
const STATUS_TONE: Record<string, 'neutral' | 'progress' | 'success' | 'error'> = {
  uploaded: 'neutral',
  parsing: 'progress',
  chunking: 'progress',
  embedding: 'progress',
  indexing: 'progress',
  done: 'success',
  failed: 'error',
  duplicate: 'neutral',
  deleted: 'neutral',
}

export function StatusBadge({ status }: { status: string }) {
  const tone = STATUS_TONE[status] ?? 'neutral'
  return <span className={`badge badge-${tone}`}>{status}</span>
}
