import dataclasses

from app import dedup
from app.dedup import compute_content_hash, compute_minhash, find_duplicate, register_signature

_BASE_TEXT = (
    "This paper introduces a novel method for retrieval augmented generation "
    "that combines dense and sparse vector search with cross encoder reranking "
    "to improve answer grounding on long scientific documents and reduce "
    "hallucination rates across a wide variety of benchmark question sets. "
    "We evaluate our approach on several public datasets and show consistent "
    "improvements over strong baselines including BM25 and dense passage retrieval "
    "while maintaining low latency suitable for interactive question answering "
    "systems deployed in production environments serving real user traffic daily. "
    "Our experiments cover multiple domains including biomedical literature, legal "
    "contracts, and financial filings, each of which presents distinct challenges "
    "for long context retrieval and grounded answer generation at scale. "
    "We further conduct an extensive ablation study to measure the contribution "
    "of each individual component of the pipeline, including the chunking strategy, "
    "the embedding model choice, and the reranking stage that follows initial "
    "candidate retrieval from the hybrid dense and sparse vector index. "
    "In addition we release a curated evaluation benchmark covering more than "
    "two thousand question answer pairs drawn from peer reviewed publications "
    "spanning computer science, biology, and applied mathematics disciplines. "
    "Our human evaluation shows that domain experts consistently prefer answers "
    "produced by our grounded pipeline over answers produced by a plain language "
    "model baseline that has no access to the underlying source documents at all. "
    "Finally we discuss limitations of our approach and outline several promising "
    "directions for future work, including better handling of multi hop questions "
    "and tighter integration between structured tabular data and unstructured text."
)

_NEAR_DUPLICATE_TEXT = _BASE_TEXT.replace("novel method", "new approach").replace(
    "hallucination rates", "factual errors"
)

_UNRELATED_TEXT = (
    "The quick brown fox jumps over the lazy dog while the weather in the "
    "mountains remains unpredictable during the autumn hiking season this year. "
    "Local guides recommend checking trail conditions before departure and always "
    "carrying sufficient water and warm layers since temperatures can drop quickly "
    "after sunset even when daytime conditions appear mild and pleasant for hikers. "
    "Many visitors also enjoy photographing wildlife along the lower valley trails "
    "where deer and other small mammals are commonly seen grazing at dawn and dusk. "
    "The regional park service publishes updated maps every spring showing which "
    "routes remain closed due to snowmelt runoff and seasonal bridge maintenance work."
)


def test_compute_content_hash_is_stable_and_deterministic():
    hash_a = compute_content_hash(_BASE_TEXT)
    hash_b = compute_content_hash(_BASE_TEXT)
    assert hash_a == hash_b
    assert len(hash_a) == 64


def test_compute_content_hash_ignores_whitespace_and_case():
    spaced = "  This iS\n\na Test   String  "
    collapsed = "this is a test string"
    assert compute_content_hash(spaced) == compute_content_hash(collapsed)


def test_compute_content_hash_differs_for_different_text():
    assert compute_content_hash(_BASE_TEXT) != compute_content_hash(_UNRELATED_TEXT)


def test_compute_minhash_near_identical_texts_have_high_similarity():
    minhash_a = compute_minhash(_BASE_TEXT)
    minhash_b = compute_minhash(_NEAR_DUPLICATE_TEXT)
    assert minhash_a.jaccard(minhash_b) > 0.75


def test_compute_minhash_unrelated_texts_have_low_similarity():
    minhash_a = compute_minhash(_BASE_TEXT)
    minhash_b = compute_minhash(_UNRELATED_TEXT)
    assert minhash_a.jaccard(minhash_b) < 0.2


def _use_tmp_duckdb(tmp_path, monkeypatch):
    db_path = str(tmp_path / "tables.duckdb")
    patched_settings = dataclasses.replace(dedup.settings, duckdb_path=db_path)
    monkeypatch.setattr(dedup, "settings", patched_settings)
    return db_path


def test_find_duplicate_returns_none_when_store_is_empty(tmp_path, monkeypatch):
    _use_tmp_duckdb(tmp_path, monkeypatch)
    assert find_duplicate("new_paper.pdf", _BASE_TEXT) is None


def test_find_duplicate_detects_exact_match(tmp_path, monkeypatch):
    _use_tmp_duckdb(tmp_path, monkeypatch)
    register_signature("original.pdf", _BASE_TEXT)

    result = find_duplicate("copy.pdf", _BASE_TEXT)

    assert result is not None
    assert result.matched_filename == "original.pdf"
    assert result.exact is True
    assert result.similarity == 1.0


def test_find_duplicate_detects_near_duplicate(tmp_path, monkeypatch):
    _use_tmp_duckdb(tmp_path, monkeypatch)
    register_signature("preprint.pdf", _BASE_TEXT)

    result = find_duplicate("camera_ready.pdf", _NEAR_DUPLICATE_TEXT, similarity_threshold=0.8)

    assert result is not None
    assert result.matched_filename == "preprint.pdf"
    assert result.exact is False
    assert result.similarity >= 0.8


def test_find_duplicate_returns_none_for_unrelated_text(tmp_path, monkeypatch):
    _use_tmp_duckdb(tmp_path, monkeypatch)
    register_signature("original.pdf", _BASE_TEXT)

    result = find_duplicate("other.pdf", _UNRELATED_TEXT)

    assert result is None


def test_find_duplicate_ignores_signature_registered_under_same_filename(tmp_path, monkeypatch):
    _use_tmp_duckdb(tmp_path, monkeypatch)
    register_signature("paper.pdf", _BASE_TEXT)

    result = find_duplicate("paper.pdf", _BASE_TEXT)

    assert result is None


def test_register_signature_upserts_on_reprocessing(tmp_path, monkeypatch):
    _use_tmp_duckdb(tmp_path, monkeypatch)
    register_signature("paper.pdf", _BASE_TEXT)
    register_signature("paper.pdf", _UNRELATED_TEXT)

    result = find_duplicate("new_paper.pdf", _UNRELATED_TEXT)

    assert result is not None
    assert result.matched_filename == "paper.pdf"
    assert result.exact is True
