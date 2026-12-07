import type { Citation } from '../api/types'

// Uploads are stored as "<uuid4>_<original name>" so keys stay unique (see
// app/routers/documents.py). The prefix is storage plumbing, not something to show.
const UUID_PREFIX = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}_/i

export function displayFilename(filename: string): string {
    return filename.replace(UUID_PREFIX, '').replace(/_/g, ' ')
}

interface SourceGroup {
    key: string
    name: string
    title: string
    pages: number[]
}

// One entry per file, with its distinct pages, so two chunks from the same
// page don't produce two identical chips.
function groupCitations(citations: Citation[]): SourceGroup[] {
    const groups = new Map<string, SourceGroup>()
    for (const citation of citations) {
        const group = groups.get(citation.filename) ?? {
            key: citation.filename,
            name: displayFilename(citation.filename),
            title: citation.paper_title,
            pages: [],
        }
        if (citation.page_number !== null && !group.pages.includes(citation.page_number)) {
            group.pages.push(citation.page_number)
        }
        groups.set(citation.filename, group)
    }
    for (const group of groups.values()) group.pages.sort((a, b) => a - b)
    return [...groups.values()]
}

export function CitationsList({ citations }: { citations: Citation[] }) {
    if (citations.length === 0) return null
    return (
        <ul className="citations-list">
            {groupCitations(citations).map((group) => (
                <li key={group.key} className="citation-chip" title={group.title}>
                    {group.name}
                    {group.pages.length > 0 ? ` · p.${group.pages.join(', ')}` : ''}
                </li>
            ))}
        </ul>
    )
}
