from pathlib import Path
import re
import pandas as pd

VALID_LABELS = {"true", "false", "mixture", "unproven"}
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "pubhealth"
LEAKY_COLUMNS = ["label", "explanation", "main_text", "sources"]
DOCS_DIR = PROJECT_ROOT / "data" / "sources" / "PUBHEALTH_EVIDENCE_DOCS"
DOC_NAME_PATTERN = re.compile(r"doc_(\d+)_(\d+)\.txt$")


def load_claims(split: str, with_labels: bool = False) -> pd.DataFrame:
    """Load a split ('train', 'dev' or 'test') with the filtering rule of
    Architecture.md section 2.3. Without labels, leaky columns are dropped."""
    df = pd.read_csv(DATA_DIR / f"{split}.tsv", sep="\t", dtype={"claim_id": str})
    df = df[
        df["label"].isin(VALID_LABELS) & df["claim_id"].str.fullmatch(r"\d+")
    ].copy()
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")
    if not with_labels:
        df = df.drop(columns=LEAKY_COLUMNS)
    return df


def get_test_claim_ids(with_documents: bool = False) -> set[str]:
    """Return valid test claim IDs, optionally limited to claims with evidence files."""
    test_ids = {claim_id.zfill(5) for claim_id in load_claims("test")["claim_id"]}
    if not with_documents or not DOCS_DIR.exists():
        return test_ids if not with_documents else set()

    evidence_ids = set()
    for path in DOCS_DIR.glob("*.txt"):
        match = DOC_NAME_PATTERN.match(path.name)
        if match:
            evidence_ids.add(match.group(1).zfill(5))
    return test_ids & evidence_ids

def clean_text(text: str) -> str:
    """Normalise les fins de ligne et les espaces, en gardant les paragraphes."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_documents(docs_dir: Path = DOCS_DIR) -> pd.DataFrame:
    """Charge les documents de preuves doc_<CLAIM_ID>_<N>.txt.

    Retourne un DataFrame avec : document_id, claim_id (5 chiffres),
    doc_index, filename, text. Les fichiers vides, illisibles ou mal
    nommés sont écartés sans faire planter le programme ; leur nombre
    est conservé dans df.attrs["skipped"].
    """
    rows = []
    skipped = {"bad_name": 0, "unreadable": 0, "empty": 0}

    if not docs_dir.exists():
        df = pd.DataFrame(
            columns=["document_id", "claim_id", "doc_index", "filename", "text"]
        )
        df.attrs["skipped"] = skipped
        return df

    for path in sorted(docs_dir.glob("*.txt")):
        match = DOC_NAME_PATTERN.match(path.name)
        if not match:
            skipped["bad_name"] += 1
            continue
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            skipped["unreadable"] += 1
            continue
        text = clean_text(raw)
        if not text:
            skipped["empty"] += 1
            continue
        rows.append(
            {
                "document_id": path.stem,
                "claim_id": match.group(1).zfill(5),
                "doc_index": int(match.group(2)),
                "filename": path.name,
                "text": text,
            }
        )

    df = pd.DataFrame(rows)
    df.attrs["skipped"] = skipped
    return df

def get_test_claim_ids() -> set[str]:
    """Identifiants (5 chiffres) des claims du split test."""
    return set(load_claims("test")["claim_id"].str.zfill(5))