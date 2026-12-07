"""Pure page-marker parsing utilities, kept separate from app.pdf_pipeline
so they don't drag in the marker-pdf/torch import chain and can be unit
tested in isolation.

Grounded in marker-pdf's actual pagination marker format (verified against
marker/renderers/markdown.py): with `paginate_output=True`, the renderer
inserts "\n\n\n{" + page_id + "}" + ("-" * 48) + "\n\n\n" between pages,
where page_id is the 0-indexed page index.
"""

import re

PAGE_MARKER_RE = re.compile(r"\{(\d+)\}-{10,}")


def build_page_index(markdown_with_markers: str) -> list[tuple[int, int]]:
    """Returns a sorted list of (char_offset_of_marker, page_number) pairs.
    page_number is 1-indexed (marker's page_id + 1) for human-facing citations.
    """
    index = [(0, 1)]
    for match in PAGE_MARKER_RE.finditer(markdown_with_markers):
        page_id = int(match.group(1))
        index.append((match.start(), page_id + 1))
    index.sort(key=lambda pair: pair[0])
    return index


def page_at_offset(page_index: list[tuple[int, int]], offset: int) -> int:
    """Returns the page_number active at a given character offset. page_index is
    small (one entry per page), so a linear scan is fine."""
    page_number = page_index[0][1]
    for marker_offset, marker_page in page_index:
        if marker_offset <= offset:
            page_number = marker_page
        else:
            break
    return page_number


def strip_page_markers(text: str) -> str:
    return PAGE_MARKER_RE.sub("", text).strip()


def advance_page(text_with_markers: str, current_page: int) -> int:
    """Returns the page_number active after `text_with_markers`, given it
    started on `current_page`. Used by chunking to track page transitions
    across the sequence of chunks that a splitter emits (in document order),
    since the splitter doesn't expose character offsets."""
    last_page = current_page
    for match in PAGE_MARKER_RE.finditer(text_with_markers):
        last_page = int(match.group(1)) + 1
    return last_page
