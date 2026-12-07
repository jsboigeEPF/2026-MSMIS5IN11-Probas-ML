from pathlib import Path

import pandas as pd

VALID_LABELS = {"true", "false", "mixture", "unproven"}
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "pubhealth"
LEAKY_COLUMNS = ["label", "explanation", "main_text", "sources"]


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