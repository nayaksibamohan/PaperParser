"""Hierarchical parent/child chunking, extended with:
- page-number attribution (best-effort, via marker's pagination markers)
- Anthropic-style contextual retrieval (a short blurb situating each child
  chunk within its parent is generated and prepended before embedding, so
  an isolated child chunk - e.g. "...as shown in the figure above." -
  doesn't lose its meaning once split out of the parent)

Page attribution is intentionally approximate at chunk boundaries: since
`RecursiveCharacterTextSplitter` doesn't expose character offsets in the
source document, we track page transitions by scanning each chunk's own
text (in document order) for marker-pdf's pagination markers rather than
computing exact offsets. This is accurate except for chunks whose overlap
region straddles a page boundary, where the page number can be off by one.
That's an acceptable trade-off for citation purposes.
"""
import uuid
from dataclasses import dataclass, field

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.logging_config import get_logger
from app.openai_client import extract_technical_entities, generate_contextual_blurb, run_concurrently
from app.pagination import advance_page, strip_page_markers

logger = get_logger(__name__)


@dataclass
class ChildChunk:
    child_id: str
    parent_id: str
    text: str
    page_number: int
    entities: dict = field(default_factory=dict)


@dataclass
class ParentChunk:
    parent_id: str
    text: str
    page_number: int
    chunk_index: int
    children: list[ChildChunk] = field(default_factory=list)


def create_hierarchical_chunks(markdown_text_with_markers: str, paper_metadata: dict) -> list[ParentChunk]:
    parent_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=settings.chunk_parent_tokens,
        chunk_overlap=settings.chunk_parent_overlap,
    )
    child_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=settings.chunk_child_tokens,
        chunk_overlap=settings.chunk_child_overlap,
    )

    parent_docs = parent_splitter.create_documents([markdown_text_with_markers])
    parents: list[ParentChunk] = []
    running_page = 1

    for p_idx, p_doc in enumerate(parent_docs):
        parent_page = running_page
        running_page = advance_page(p_doc.page_content, running_page)
        parent_clean_text = strip_page_markers(p_doc.page_content)
        parent_id = f"parent_{uuid.uuid4()}"

        child_docs = child_splitter.create_documents([p_doc.page_content])
        child_running_page = parent_page
        raw_children = []
        for c_idx, c_doc in enumerate(child_docs):
            child_page = child_running_page
            child_running_page = advance_page(c_doc.page_content, child_running_page)
            child_clean_text = strip_page_markers(c_doc.page_content)
            raw_children.append((c_idx, child_clean_text, child_page))

        entity_results = run_concurrently(lambda item: extract_technical_entities(item[1]), raw_children)

        contextual_inputs = [(parent_clean_text, text) for _, text, _ in raw_children]
        blurbs = (
            run_concurrently(lambda args: generate_contextual_blurb(*args), contextual_inputs)
            if settings.contextual_retrieval_enabled
            else [""] * len(raw_children)
        )

        children: list[ChildChunk] = []
        for (c_idx, child_clean_text, child_page), entities, blurb in zip(raw_children, entity_results, blurbs):
            final_text = f"{blurb}\n\n{child_clean_text}" if blurb else child_clean_text
            children.append(
                ChildChunk(
                    child_id=f"child_{uuid.uuid4()}",
                    parent_id=parent_id,
                    text=final_text,
                    page_number=child_page,
                    entities=entities,
                )
            )

        parents.append(
            ParentChunk(
                parent_id=parent_id,
                text=parent_clean_text,
                page_number=parent_page,
                chunk_index=p_idx,
                children=children,
            )
        )

    logger.info(
        "hierarchical_chunks_created",
        extra={"paper_filename": paper_metadata.get("filename"), "parent_count": len(parents)},
    )
    return parents
