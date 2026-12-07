from app.pagination import advance_page, build_page_index, page_at_offset, strip_page_markers

SEPARATOR = "-" * 48


def marker(page_id: int) -> str:
    return f"\n\n\n{{{page_id}}}{SEPARATOR}\n\n\n"


def test_build_page_index_starts_at_page_one():
    text = "intro text" + marker(0) + "page two text"
    index = build_page_index(text)
    assert index[0] == (0, 1)


def test_build_page_index_advances_on_marker():
    text = "intro text" + marker(0) + "page two text" + marker(1) + "page three text"
    index = build_page_index(text)
    pages = [page for _, page in index]
    assert pages == [1, 1, 2]


def test_page_at_offset_before_and_after_marker():
    # marker-pdf prepends `{page_id}` to the start of that page's OWN content
    # (see marker/renderers/markdown.py convert_div), so text following
    # # marker(1) belongs to page_id 1 -> page_number 2, not marker(0).
    text = "page one content" + marker(1) + "page two content"
    index = build_page_index(text)
    marker_offset = text.index("{1}")
    assert page_at_offset(index, 0) == 1
    assert page_at_offset(index, marker_offset + 100) == 2


def test_strip_page_markers_removes_all_markers():
    text = "before" + marker(0) + "middle" + marker(1) + "after"
    cleaned = strip_page_markers(text)
    assert "{" not in cleaned
    assert "-" * 10 not in cleaned
    assert "before" in cleaned and "middle" in cleaned and "after" in cleaned


def test_advance_page_no_marker_returns_current_page():
    assert advance_page("no markers here", current_page=3) == 3


def test_advance_page_uses_last_marker_in_text():
    text = "a" + marker(0) + "b" + marker(2) + "c"
    assert advance_page(text, current_page=1) == 3
