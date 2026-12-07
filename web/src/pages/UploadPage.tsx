import { useCallback, useEffect, useState, type DragEvent } from 'react'
import { ApiError } from '../api/client'
import { deleteDocument, listDocumentGroups, listDocuments, uploadDocument } from '../api/endpoints'
import { DocumentStageTimeline } from '../components/DocumentStageTimeline'
import { StatusBadge } from '../components/StatusBadge'
import type { DocumentGroupResponse, DocumentResponse } from '../api/types'

// Statuses after which a document won't change on its own (mirrors
// TERMINAL_STATUSES in app/doc_status.py).
const TERMINAL_STATUSES = new Set(['done', 'failed', 'duplicate', 'deleted', 'superseded'])
const POLL_INTERVAL_MS = 5000

export function UploadPage() {
  const [documents, setDocuments] = useState<DocumentResponse[]>([])
  const [documentGroups, setDocumentGroups] = useState<DocumentGroupResponse[]>([])
  const [documentGroupId, setDocumentGroupId] = useState('')
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [isUploading, setIsUploading] = useState(false)
  const [isDragOver, setIsDragOver] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const refresh = useCallback(() => {
    listDocuments().then(setDocuments).catch(() => {})
  }, [])

  useEffect(() => {
    refresh()
  }, [refresh])

  // Keep every badge current, not just the selected document's: while any
  // listed document is still processing, re-fetch the list periodically.
  // This also recovers the badges if the live stream for the selected
  // document drops.
  const hasProcessing = documents.some((doc) => !TERMINAL_STATUSES.has(doc.status))
  useEffect(() => {
    if (!hasProcessing) return
    const timer = window.setInterval(refresh, POLL_INTERVAL_MS)
    return () => window.clearInterval(timer)
  }, [hasProcessing, refresh])

  // Instant badge update from the selected document's live stream.
  const handleStage = useCallback((documentId: string, stage: string, message: string | null) => {
    setDocuments((prev) =>
      prev.map((doc) => (doc.id === documentId ? { ...doc, status: stage, status_detail: message } : doc)),
    )
  }, [])

  useEffect(() => {
    listDocumentGroups().then(setDocumentGroups).catch(() => {})
  }, [])

  async function handleFile(file: File) {
    if (!documentGroupId) {
      setError('Choose a document group before uploading.')
      return
    }
    setError(null)
    setIsUploading(true)
    try {
      const document = await uploadDocument(file, documentGroupId)
      setDocuments((prev) => [document, ...prev])
      setSelectedId(document.id)
    } catch (err) {
      setError(err instanceof ApiError ? String(err.detail) : 'Upload failed')
    } finally {
      setIsUploading(false)
    }
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault()
    setIsDragOver(false)
    const file = event.dataTransfer.files[0]
    if (file) void handleFile(file)
  }

  async function handleDelete(doc: DocumentResponse) {
    if (!window.confirm(`Delete "${doc.original_filename}"? This cannot be undone.`)) return
    setError(null)
    try {
      await deleteDocument(doc.id)
      setDocuments((prev) => prev.filter((d) => d.id !== doc.id))
      setSelectedId((prev) => (prev === doc.id ? null : prev))
    } catch (err) {
      setError(err instanceof ApiError ? String(err.detail) : 'Delete failed')
    }
  }

  return (
    <div className="two-column">
      <div className="column">
        <h1>Upload a paper</h1>

        <select
          value={documentGroupId}
          onChange={(e) => setDocumentGroupId(e.target.value)}
          aria-label="Document group"
          style={{ marginBottom: '0.75rem', width: '100%' }}
        >
          <option value="">Select a document group</option>
          {documentGroups.map((group) => (
            <option key={group.id} value={group.id}>
              {group.name}
            </option>
          ))}
        </select>

        <div
          className={`dropzone ${isDragOver ? 'dropzone-active' : ''}`}
          onDragOver={(e) => {
            e.preventDefault()
            setIsDragOver(true)
          }}
          onDragLeave={() => setIsDragOver(false)}
          onDrop={handleDrop}
        >
          <p>Drag a PDF here, or</p>
          <label
            className="btn btn-primary"
            style={!documentGroupId ? { opacity: 0.6, cursor: 'not-allowed' } : undefined}
          >
            Choose file
            <input
              type="file"
              accept="application/pdf"
              hidden
              disabled={!documentGroupId}
              onChange={(e) => {
                const file = e.target.files?.[0]
                if (file) void handleFile(file)
                e.target.value = ''
              }}
            />
          </label>
        </div>
        {isUploading && <p className="muted">Uploading...</p>}
        {error && <p className="form-error">{error}</p>}

        <h2>Your documents</h2>
        <ul className="document-list">
          {documents.map((doc) => (
            <li
              key={doc.id}
              className={`document-list-item ${doc.id === selectedId ? 'selected' : ''}`}
              onClick={() => setSelectedId(doc.id)}
            >
              <span className="document-list-name">{doc.original_filename}</span>
              <StatusBadge status={doc.status} />
              {doc.can_delete && (
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={(e) => {
                    e.stopPropagation()
                    void handleDelete(doc)
                  }}
                >
                  Delete
                </button>
              )}
            </li>
          ))}
          {documents.length === 0 && <li className="muted">No documents yet.</li>}
        </ul>
      </div>

      <div className="column">
        <h2>Processing stages</h2>
        {selectedId ? (
          <DocumentStageTimeline documentId={selectedId} onDone={refresh} onStage={handleStage} />
        ) : (
          <p className="muted">Select a document to see its live processing stages.</p>
        )}
      </div>
    </div>
  )
}