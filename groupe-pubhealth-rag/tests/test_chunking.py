import pandas as pd
import pytest

from src.ingestion.indexer import build_chunks, chunk_text


def test_chunk_text_overlapping_windows():
    chunks = chunk_text("a b c d e f g h i j", size_words=4, overlap_words=1, max_chars=1000)
    assert chunks == ["a b c d", "d e f g", "g h i j"]


def test_chunk_text_short_text_is_one_chunk():
    assert chunk_text("hello world", size_words=10, overlap_words=2, max_chars=1000) == ["hello world"]


def test_chunk_text_empty():
    assert chunk_text("   ") == []


def test_chunk_text_respects_max_chars():
    text = " ".join(["abcde"] * 200)
    chunks = chunk_text(text, size_words=1000, overlap_words=0, max_chars=50)
    assert len(chunks) > 1
    assert all(len(c) <= 50 for c in chunks)


def test_chunk_text_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("a b c", size_words=3, overlap_words=3)


def _docs():
    return pd.DataFrame(
        [
            {"document_id": "doc_00001_00", "claim_id": "00001", "filename": "doc_00001_00.txt",
             "text": " ".join(f"w{i}" for i in range(30))},
            {"document_id": "doc_00002_00", "claim_id": "00002", "filename": "doc_00002_00.txt",
             "text": "short text"},
        ]
    )


def test_build_chunks_ids_and_metadata():
    df = build_chunks(_docs(), size_words=10, overlap_words=2)
    assert df["chunk_id"].is_unique
    assert df["chunk_id"].iloc[0] == "doc_00001_00_c000"
    assert set(df["claim_id"]) == {"00001", "00002"}
    assert (df["text"].str.len() > 0).all()
    # stabilité : même configuration, mêmes identifiants
    assert list(df["chunk_id"]) == list(build_chunks(_docs(), size_words=10, overlap_words=2)["chunk_id"])


def test_build_chunks_truncates_long_documents():
    df = build_chunks(_docs(), size_words=10, overlap_words=2, max_doc_chars=20)
    assert df.attrs["truncated_docs"] == 1

def test_build_chunks_skips_boilerplate_documents():
    docs = pd.DataFrame(
        {
            "document_id": ["doc_00001_00", "doc_00001_01"],
            "claim_id": ["00001", "00001"],
            "filename": ["doc_00001_00.txt", "doc_00001_01.txt"],
            "text": [
                "We've detected that JavaScript is disabled in your browser.\n"
                "Would you like to proceed to legacy Twitter?",
                "Un vrai texte de preuve.",
            ],
        }
    )
    df = build_chunks(docs)
    assert set(df["document_id"]) == {"doc_00001_01"}
    assert df.attrs["boilerplate_docs"] == 1