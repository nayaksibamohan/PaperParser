"""PDF -> paginated, vision-enriched markdown.

Page-number tracking is grounded in marker-pdf's actual pagination markers
(see app.pagination for details and the verified source reference). The
regex/offset logic itself lives in app.pagination, kept dependency-free of
marker-pdf so it can be unit tested without installing the heavy
torch/marker stack.
"""

import io
import os
import tempfile
from dataclasses import dataclass

from marker.converters.pdf import PdfConverter
from marker.output import text_from_rendered
from PIL import Image

from app.logging_config import get_logger
from app.openai_client import describe_image_with_vision, run_concurrently
from app.pagination import build_page_index

logger = get_logger(__name__)


@dataclass
class ParsedPaper:
    markdown: str  # paginated markdown; page markers are NOT stripped here
    page_index: list[tuple[int, int]]  # sorted (char_offset, page_number) - 1-indexed page_number
    image_count: int


def _inject_vision_descriptions(markdown_text: str, images: dict[str, Image.Image]) -> str:
    if not images:
        return markdown_text

    logger.info("injecting_vision_descriptions", extra={"image_count": len(images)})

    items = list(images.items())

    def describe(item):
        name, img = item
        return name, describe_image_with_vision(img, name)

    described = run_concurrently(describe, items)

    for img_name, visual_summary in described:
        rich_block = (
            f"\n\n--- [VISUAL CONTENT START: {img_name}] ---\n"
            f"{visual_summary}\n"
            f"--- [VISUAL CONTENT END: {img_name}] ---\n\n"
        )
        markdown_text = markdown_text.replace(f"![]({img_name})", rich_block)
        markdown_text = markdown_text.replace(f"![{img_name}]({img_name})", rich_block)
    return markdown_text


def parse_pdf_bytes(pdf_bytes: io.BytesIO, filename: str, model_dict: dict) -> ParsedPaper:
    converter = PdfConverter(
        config={"output_format": "markdown", "paginate_output": True},
        artifact_dict=model_dict,
    )
    logger.info("parsing_pdf", extra={"paper_filename": filename})

    # marker-pdf's converter takes a file *path* (its Document model
    # validates `filepath` as a str) - passing the BytesIO straight in fails
    # with "Input should be a valid string". Spill the bytes to a temp file
    # for the duration of the parse, then clean it up.
    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    try:
        tmp.write(pdf_bytes.getvalue())
        tmp.close()
        rendered = converter(tmp.name)
    finally:
        tmp.close()
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
    markdown_text, _, images = text_from_rendered(rendered)

    markdown_text = _inject_vision_descriptions(markdown_text, images)
    page_index = build_page_index(markdown_text)

    return ParsedPaper(markdown=markdown_text, page_index=page_index, image_count=len(images))
