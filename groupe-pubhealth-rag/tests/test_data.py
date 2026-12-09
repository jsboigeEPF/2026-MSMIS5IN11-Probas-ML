"""P1.1 - Vérification des données PUBHEALTH (voir Architecture.md, section 2).

Les données ne sont pas dans Git : si elles manquent, les tests sont ignorés.
"""
import re
from pathlib import Path
from src.ingestion.document_loader import get_test_claim_ids
import pytest
from src.ingestion.document_loader import clean_text, load_documents
from src import config
from src.ingestion.indexer import chunk_text

from src.ingestion.document_loader import (
    DATA_DIR,
    LEAKY_COLUMNS,
    PROJECT_ROOT,
    VALID_LABELS,
    load_claims,
)

DOCS_DIR = PROJECT_ROOT / "data" / "sources" / "PUBHEALTH_EVIDENCE_DOCS"

EXPECTED_ROWS = {"train": 9804, "dev": 1214, "test": 1233}
EXPECTED_CLAIMS_WITH_DOCS = {"train": 403, "dev": 44, "test": 63}
EXPECTED_ORPHANS = {"13890", "18462", "31214", "37294", "39553"}

needs_tsv = pytest.mark.skipif(
    not (DATA_DIR / "train.tsv").exists(), reason="TSV PUBHEALTH absents"
)
needs_docs = pytest.mark.skipif(
    not DOCS_DIR.exists(), reason="Documents de preuves absents"
)


def doc_claim_ids() -> set[str]:
    ids = set()
    for f in DOCS_DIR.glob("*.txt"):
        m = re.match(r"doc_(\d+)_(\d+)\.txt$", f.name)
        if m:
            ids.add(m.group(1))
    return ids


def split_ids(split: str) -> set[str]:
    return set(load_claims(split)["claim_id"].str.zfill(5))


@needs_tsv
@pytest.mark.parametrize("split", ["train", "dev", "test"])
def test_row_counts(split):
    assert len(load_claims(split)) == EXPECTED_ROWS[split]


@needs_tsv
@pytest.mark.parametrize("split", ["train", "dev", "test"])
def test_labels_are_valid(split):
    df = load_claims(split, with_labels=True)
    assert set(df["label"]) <= VALID_LABELS


@needs_tsv
@pytest.mark.parametrize("split", ["train", "dev", "test"])
def test_no_duplicate_claim_ids(split):
    df = load_claims(split)
    assert df["claim_id"].is_unique
    assert df["claim_id"].str.fullmatch(r"\d+").all()


@needs_tsv
@pytest.mark.parametrize("split", ["train", "dev", "test"])
def test_no_leakage_by_default(split):
    df = load_claims(split)
    for col in LEAKY_COLUMNS:
        assert col not in df.columns
    assert "Unnamed: 0" not in df.columns
    assert "claim" in df.columns


@needs_tsv
def test_with_labels_keeps_label_column():
    assert "label" in load_claims("test", with_labels=True).columns


@needs_docs
def test_document_count_and_names():
    files = list(DOCS_DIR.glob("*.txt"))
    assert len(files) == 4200
    assert all(re.match(r"doc_\d{5}_\d{2}\.txt$", f.name) for f in files)


@needs_docs
def test_unique_claim_ids_in_documents():
    assert len(doc_claim_ids()) == 515


@needs_tsv
@needs_docs
def test_orphan_ids():
    all_ids = split_ids("train") | split_ids("dev") | split_ids("test")
    assert doc_claim_ids() - all_ids == EXPECTED_ORPHANS


@needs_tsv
@needs_docs
@pytest.mark.parametrize("split", ["train", "dev", "test"])
def test_claims_with_documents(split):
    assert len(split_ids(split) & doc_claim_ids()) == EXPECTED_CLAIMS_WITH_DOCS[split]


def test_clean_text_normalizes_whitespace():
    assert clean_text("  a  \r\n\r\n\r\n\r\n b \n") == "a\n\nb"


def test_load_documents_missing_dir(tmp_path):
    df = load_documents(tmp_path / "does_not_exist")
    assert len(df) == 0


def test_load_documents_handles_bad_files(tmp_path):
    (tmp_path / "doc_00001_00.txt").write_text("Hello world", encoding="utf-8")
    (tmp_path / "doc_00002_00.txt").write_text("   \n  ", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    df = load_documents(tmp_path)
    assert list(df["document_id"]) == ["doc_00001_00"]
    assert df.attrs["skipped"]["empty"] == 1
    assert df.attrs["skipped"]["bad_name"] == 1


@needs_docs
def test_load_documents_real_corpus():
    df = load_documents()
    assert len(df) > 0
    assert df["document_id"].is_unique
    assert df["claim_id"].nunique() <= 515



def test_clean_text_normalizes_whitespace():
    assert clean_text("  a  \r\n\r\n\r\n\r\n b \n") == "a\n\nb"


def test_load_documents_missing_dir(tmp_path):
    df = load_documents(tmp_path / "does_not_exist")
    assert len(df) == 0


def test_load_documents_handles_bad_files(tmp_path):
    (tmp_path / "doc_00001_00.txt").write_text("Hello world", encoding="utf-8")
    (tmp_path / "doc_00002_00.txt").write_text("   \n  ", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    df = load_documents(tmp_path)
    assert list(df["document_id"]) == ["doc_00001_00"]
    assert df.attrs["skipped"]["empty"] == 1
    assert df.attrs["skipped"]["bad_name"] == 1


@needs_docs
def test_load_documents_real_corpus():
    df = load_documents()
    assert len(df) == 4194
    assert df.attrs["skipped"]["empty"] == 6
    assert df["document_id"].is_unique
    assert df["claim_id"].nunique() <= 515

@needs_tsv
def test_get_test_claim_ids():
    ids = get_test_claim_ids()
    assert len(ids) == 1233
    assert all(len(i) == 5 for i in ids)

def test_chunk_text_long_words_do_not_explode():
    # 5 000 mots de 40 caractères (≈ texte sans espaces : PDF mal converti)
    text = " ".join(["x" * 40] * 5000)
    chunks = chunk_text(text)
    # un découpage sain donne de l'ordre de 100 chunks, pas un millier
    assert len(chunks) < 2 * len(text) / config.MAX_CHUNK_CHARS + 5


def test_chunk_text_normal_text_keeps_overlap():
    text = " ".join(["abcde"] * 1000)
    chunks = chunk_text(text, size_words=350, overlap_words=55)
    assert len(chunks) == 4
    assert [len(c.split()) for c in chunks[:3]] == [350, 350, 350]
    assert chunks[1].split()[:55] == chunks[0].split()[-55:]