import { useState, type ReactNode } from 'react'

// Sources, faithfulness and cost are hidden until the reader asks for them.
export function MessageInfo({ children }: { children: ReactNode }) {
    const [open, setOpen] = useState(false)
    return (
        <div className="message-info">
            <button
                type="button"
                className="info-button"
                aria-label={open ? 'Hide answer details' : 'Show answer details'}
                aria-expanded={open}
                title="Sources, verification and cost"
                onClick={() => setOpen((value) => !value)}
            >
                <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
                    <circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.3" />
                    <circle cx="8" cy="4.9" r="0.9" fill="currentColor" />
                    <path d="M8 7.2v4.3" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
                </svg>
            </button>
            {open && <div className="info-panel">{children}</div>}
        </div>
    )
}
