import { useState } from 'react'
import { postFeedback } from '../api/endpoints'

export function FeedbackButtons({ traceId }: { traceId: string }) {
  const [submitted, setSubmitted] = useState<'up' | 'down' | null>(null)
  const [isSubmitting, setIsSubmitting] = useState(false)

  async function submit(rating: 'up' | 'down') {
    if (isSubmitting || submitted) return
    setIsSubmitting(true)
    try {
      await postFeedback(traceId, rating)
      setSubmitted(rating)
    } catch {
      // Feedback is a best-effort side channel, not part of the answer
      // itself - a failed submit just leaves the buttons active to retry.
    } finally {
      setIsSubmitting(false)
    }
  }

  if (submitted) {
    return <span className="feedback-thanks muted">Thanks for the feedback!</span>
  }

  return (
    <span className="feedback-buttons">
      <button
        type="button"
        className="feedback-btn"
        onClick={() => void submit('up')}
        disabled={isSubmitting}
        aria-label="This answer was helpful"
        title="This answer was helpful"
      >
        Helpful
      </button>
      <button
        type="button"
        className="feedback-btn"
        onClick={() => void submit('down')}
        disabled={isSubmitting}
        aria-label="This answer was not helpful"
        title="This answer was not helpful"
      >
        Not helpful
      </button>
    </span>
  )
}
