import type { Faithfulness } from '../api/types'

// Reuses the same .badge/.badge-* tone classes as StatusBadge rather than
// inventing a second badge system.
const TONE: Record<Faithfulness, 'success' | 'error' | 'progress'> = {
  yes: 'success',
  no: 'error',
  partially: 'progress',
}

const LABEL: Record<Faithfulness, string> = {
  yes: 'Faithful to sources',
  no: 'Not verified',
  partially: 'Partially verified',
}

export function FaithfulnessBadge({ faithfulness }: { faithfulness: Faithfulness | null }) {
  if (!faithfulness) return null
  return (
    <span className={`badge badge-plain badge-${TONE[faithfulness]}`} title="AI-judged faithfulness of this answer to its cited sources">
      {LABEL[faithfulness]}
    </span>
  )
}
