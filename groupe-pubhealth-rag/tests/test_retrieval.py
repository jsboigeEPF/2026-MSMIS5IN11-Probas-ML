import numpy as np
import pandas as pd
import pytest
from src import config
from src.retrieval.hybrid_search import search
from src.retrieval.hybrid_search import rrf_fuse
from src.retrieval.reranker import rerank_scores

from src.retrieval.bm25_search import build_bm25_index, search_bm25
from src.retrieval.vector_store import build_vector_index, search_vector


def _chunks():
    return pd.DataFrame({
        "chunk_id": ["a", "b", "c"],
        "document_id": ["d1", "d2", "d3"],
        "claim_id": ["00001", "00002", "00003"],
        "filename": ["f1", "f2", "f3"],
        "text": ["vaccines and autism study", "garlic cures cancer myth", "weather in paris rainy"],
    })


def test_bm25_finds_relevant_chunk(tmp_path):
    idx = build_bm25_index(_chunks(), path=tmp_path / "bm25.pkl")
    res = search_bm25("vaccines autism", k=2, index=idx)
    assert res[0][0] == "a"


def test_bm25_excludes_claims(tmp_path):
    idx = build_bm25_index(_chunks(), path=tmp_path / "bm25.pkl")
    res = search_bm25("vaccines autism", k=3, exclude_claim_ids={"00001"}, index=idx)
    assert "a" not in [cid for cid, _ in res]


def test_bm25_empty_query(tmp_path):
    idx = build_bm25_index(_chunks(), path=tmp_path / "bm25.pkl")
    assert search_bm25("", index=idx) == []
    assert search_bm25("zzzunknown", index=idx) == []


def test_vector_search_and_exclusion(tmp_path):
    emb = np.eye(3, 4)
    path = tmp_path / "chroma"
    build_vector_index(_chunks(), emb, force=True, path=path)
    q = np.array([1.0, 0.0, 0.0, 0.0])
    res = search_vector(q, k=2, path=path)
    assert res[0][0] == "a"
    assert abs(res[0][1] - 1.0) < 1e-4
    res_ex = search_vector(q, k=2, exclude_claim_ids={"00001"}, path=path)
    assert "a" not in [cid for cid, _ in res_ex]    


def test_rrf_fuse_prefers_items_ranked_by_both():
    fused = rrf_fuse([["a", "b", "c"], ["b", "a", "d"]])
    ids = [c for c, _ in fused]
    assert set(ids[:2]) == {"a", "b"}
    assert ids[-1] in {"c", "d"}


def test_rrf_fuse_empty():
    assert rrf_fuse([[], []]) == []

@pytest.mark.skipif(not config.BM25_FILE.exists(), reason="index absent")
def test_search_real_index():
    res = search("Do vaccines cause autism?", top_k=3)
    assert len(res) == 3
    assert [r.rank for r in res] == [1, 2, 3]
    assert all(r.filename != "STUB" for r in res)
    assert search("", top_k=3) == []


def test_rerank_scores_empty():
    assert rerank_scores("claim", []) == []


@pytest.mark.skipif(not config.BM25_FILE.exists(), reason="index absent")
def test_search_with_and_without_rerank():
    plain = search("Do vaccines cause autism?", rerank=False, top_k=3)
    reranked = search("Do vaccines cause autism?", rerank=True, top_k=3)
    assert len(plain) == len(reranked) == 3
    assert [r.rank for r in reranked] == [1, 2, 3]
    assert reranked[0].score >= reranked[1].score >= reranked[2].score


@pytest.mark.skipif(not config.BM25_FILE.exists(), reason="index absent")
def test_search_excludes_claims():
    res = search("Do vaccines cause autism?", top_k=5, exclude_claim_ids={"41808"})
    assert all(not r.document_id.startswith("doc_41808_") for r in res)