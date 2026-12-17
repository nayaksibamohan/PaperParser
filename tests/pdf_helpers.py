"""Builds real (tiny) PDFs for tests. Upload validation now opens every upload
with pypdf, so a bare b"%PDF-1.4" stub is - correctly - rejected as unreadable."""

import io

from pypdf import PdfWriter


def make_pdf(pages: int = 1) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=72, height=72)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


VALID_PDF = make_pdf(1)
