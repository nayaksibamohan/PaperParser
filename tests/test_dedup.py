import threading

from app import dedup
from app.dedup import (
    BANDS,
    claim_signature_or_find_duplicate,
    compute_band_hashes,
    compute_content_hash,
    compute_minhash,
    delete_signature,
    find_duplicate,
    register_signature,
)
from tests.conftest import reset_app_db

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


def _fresh_store():
    reset_app_db()


def test_find_duplicate_returns_none_when_store_is_empty():
    _fresh_store()
    assert find_duplicate("new_paper.pdf", _BASE_TEXT) is None


def test_find_duplicate_detects_exact_match():
    _fresh_store()
    register_signature("original.pdf", _BASE_TEXT)

    result = find_duplicate("copy.pdf", _BASE_TEXT)

    assert result is not None
    assert result.matched_filename == "original.pdf"
    assert result.exact is True
    assert result.similarity == 1.0


def test_find_duplicate_detects_near_duplicate():
    _fresh_store()
    register_signature("preprint.pdf", _BASE_TEXT)

    result = find_duplicate("camera_ready.pdf", _NEAR_DUPLICATE_TEXT, similarity_threshold=0.8)

    assert result is not None
    assert result.matched_filename == "preprint.pdf"
    assert result.exact is False
    assert result.similarity >= 0.8


def test_find_duplicate_returns_none_for_unrelated_text():
    _fresh_store()
    register_signature("original.pdf", _BASE_TEXT)

    result = find_duplicate("other.pdf", _UNRELATED_TEXT)

    assert result is None


def test_find_duplicate_ignores_signature_registered_under_same_filename():
    _fresh_store()
    register_signature("paper.pdf", _BASE_TEXT)

    result = find_duplicate("paper.pdf", _BASE_TEXT)

    assert result is None


def test_register_signature_upserts_on_reprocessing():
    _fresh_store()
    register_signature("paper.pdf", _BASE_TEXT)
    register_signature("paper.pdf", _UNRELATED_TEXT)

    result = find_duplicate("new_paper.pdf", _UNRELATED_TEXT)

    assert result is not None
    assert result.matched_filename == "paper.pdf"
    assert result.exact is True


# --- LSH index ---------------------------------------------------------------


def test_compute_band_hashes_is_deterministic_and_fits_bigint():
    bands_a = compute_band_hashes(compute_minhash(_BASE_TEXT))
    bands_b = compute_band_hashes(compute_minhash(_BASE_TEXT))
    assert bands_a == bands_b
    assert [index for index, _ in bands_a] == list(range(BANDS))
    assert all(-(2**63) <= value < 2**63 for _, value in bands_a)


def test_near_duplicates_share_at_least_one_band_unrelated_texts_share_none():
    base = dict(compute_band_hashes(compute_minhash(_BASE_TEXT)))
    near = dict(compute_band_hashes(compute_minhash(_NEAR_DUPLICATE_TEXT)))
    unrelated = dict(compute_band_hashes(compute_minhash(_UNRELATED_TEXT)))
    assert any(base[i] == near[i] for i in base)
    assert not any(base[i] == unrelated[i] for i in base)


def test_find_duplicate_only_compares_lsh_candidates(monkeypatch):
    """Unrelated papers never reach the (expensive) Jaccard comparison - the
    point of the index is that lookup cost doesn't grow with corpus size."""
    _fresh_store()
    register_signature("unrelated.pdf", _UNRELATED_TEXT)
    register_signature("preprint.pdf", _BASE_TEXT)

    compared = []
    original_estimate = dedup.estimate_jaccard

    def counting_estimate(a, b):
        compared.append(b)
        return original_estimate(a, b)

    monkeypatch.setattr(dedup, "estimate_jaccard", counting_estimate)
    result = find_duplicate("camera_ready.pdf", _NEAR_DUPLICATE_TEXT, similarity_threshold=0.8)

    assert result is not None and result.matched_filename == "preprint.pdf"
    assert len(compared) == 1


def test_find_duplicate_uses_configured_threshold_by_default(monkeypatch):
    import dataclasses

    _fresh_store()
    register_signature("preprint.pdf", _BASE_TEXT)
    similarity = compute_minhash(_BASE_TEXT).jaccard(compute_minhash(_NEAR_DUPLICATE_TEXT))

    monkeypatch.setattr(dedup, "settings", dataclasses.replace(dedup.settings, dedup_similarity_threshold=0.99))
    assert find_duplicate("camera_ready.pdf", _NEAR_DUPLICATE_TEXT) is None

    monkeypatch.setattr(dedup, "settings", dataclasses.replace(dedup.settings, dedup_similarity_threshold=similarity - 0.01))
    assert find_duplicate("camera_ready.pdf", _NEAR_DUPLICATE_TEXT) is not None


# --- claim (worker entry point) and delete -----------------------------------


def test_claim_registers_a_new_paper():
    _fresh_store()
    assert claim_signature_or_find_duplicate("original.pdf", _BASE_TEXT) is None
    assert find_duplicate("copy.pdf", _BASE_TEXT).matched_filename == "original.pdf"


def test_claim_does_not_register_an_exact_duplicate():
    _fresh_store()
    claim_signature_or_find_duplicate("original.pdf", _BASE_TEXT)
    result = claim_signature_or_find_duplicate("copy.pdf", _BASE_TEXT)
    assert result.exact is True and result.matched_filename == "original.pdf"

    # copy.pdf was skipped, so it must never become anyone's match.
    delete_signature("original.pdf")
    assert find_duplicate("third.pdf", _BASE_TEXT) is None


def test_claim_registers_a_near_duplicate_as_the_new_version():
    _fresh_store()
    claim_signature_or_find_duplicate("v1.pdf", _BASE_TEXT)
    result = claim_signature_or_find_duplicate("v2.pdf", _NEAR_DUPLICATE_TEXT, similarity_threshold=0.8)
    assert result.exact is False and result.matched_filename == "v1.pdf"
    assert find_duplicate("v3.pdf", _NEAR_DUPLICATE_TEXT).matched_filename == "v2.pdf"


def test_claim_is_idempotent_for_a_retried_paper():
    _fresh_store()
    assert claim_signature_or_find_duplicate("paper.pdf", _BASE_TEXT) is None
    assert claim_signature_or_find_duplicate("paper.pdf", _BASE_TEXT) is None


def test_delete_signature_lets_the_same_content_be_uploaded_again():
    _fresh_store()
    claim_signature_or_find_duplicate("paper.pdf", _BASE_TEXT)
    delete_signature("paper.pdf")
    assert claim_signature_or_find_duplicate("paper_again.pdf", _BASE_TEXT) is None


def test_delete_signature_removes_its_lsh_bands():
    from sqlalchemy import func, select

    from app.db import get_session
    from app.models import DedupLshBand

    _fresh_store()
    register_signature("paper.pdf", _BASE_TEXT)
    delete_signature("paper.pdf")
    with get_session() as session:
        assert session.execute(select(func.count()).select_from(DedupLshBand)).scalar() == 0


def test_concurrent_claims_of_the_same_paper_never_both_succeed(monkeypatch):
    """Two workers race on identical uploads. Without the advisory lock both
    could check before either registers, and both would be indexed."""
    _fresh_store()
    barrier = threading.Barrier(2)
    original_find = dedup._find_duplicate_in_session

    def slow_find(*args, **kwargs):
        result = original_find(*args, **kwargs)
        threading.Event().wait(0.3)  # widen the check-then-register window
        return result

    monkeypatch.setattr(dedup, "_find_duplicate_in_session", slow_find)
    results = {}

    def worker(name):
        barrier.wait()
        results[name] = claim_signature_or_find_duplicate(name, _BASE_TEXT)

    threads = [threading.Thread(target=worker, args=(n,)) for n in ("a.pdf", "b.pdf")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    outcomes = sorted((r is None) for r in results.values())
    assert outcomes == [False, True]  # exactly one registered, the other saw it
    loser = next(r for r in results.values() if r is not None)
    assert loser.exact is True


def test_estimate_jaccard_matches_datasketch():
    a, b = compute_minhash(_BASE_TEXT), compute_minhash(_NEAR_DUPLICATE_TEXT)
    assert dedup.estimate_jaccard(dedup.signature_values(a), dedup.signature_values(b)) == a.jaccard(b)


def test_signature_values_fit_postgres_bigint():
    values = dedup.signature_values(compute_minhash(_BASE_TEXT))
    assert len(values) == dedup.NUM_PERM
    assert all(-(2**63) <= v < 2**63 for v in values)
