from pathlib import Path

import pandas as pd

import re

VALID_LABELS = {
    "true", 
    "false", 
    "mixture", 
    "unproven"
    }

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_FILE = PROJECT_ROOT / "data" / "pubhealth" / "train.tsv"

DEV_FILE = PROJECT_ROOT / "data" / "pubhealth" / "dev.tsv"

TEST_FILE = PROJECT_ROOT / "data" / "pubhealth" / "test.tsv"

DOCS_DIR = PROJECT_ROOT / "data" / "sources" / "PUBHEALTH_EVIDENCE_DOCS"

def load_split(file_path):
    df = pd.read_csv( 
        file_path, 
        sep="\t", 
        dtype={"claim_id": str} 
    ) 
    
    rows_before = len(df) 
    
    df = df[ df["label"].isin(VALID_LABELS) 
            & 
            df["claim_id"].str.fullmatch(r"\d+") 
        ].copy() 
    
    rows_after = len(df) 
    return df, rows_before, rows_after

train_df, train_before, train_after = load_split(TRAIN_FILE)

dev_df, dev_before, dev_after = load_split(DEV_FILE)

test_df, test_before, test_after = load_split(TEST_FILE)

print("TRAIN")

print("Rows before:", train_before)

print("Rows after :", train_after)

print("Rows removed:", train_before - train_after)

print()

print("DEV")

print("Rows before:", dev_before)

print("Rows after :", dev_after)

print("Rows removed:", dev_before - dev_after)

print()

print("TEST")

print("Rows before:", test_before)

print("Rows after :", test_after)

print("Rows removed:", test_before - test_after)

print()

print("Columns:")

print(train_df.columns.tolist())

files = list(DOCS_DIR.glob("*.txt"))

print()

print("Documents found:", len(files))

claim_ids_from_docs = set()

for file in files:
    match = re.match(r"doc_(\d+)_", file.name)

    if match: claim_ids_from_docs.add(match.group(1))

print("Unique claim IDs found in documents:", len(claim_ids_from_docs))

all_claim_ids = set(train_df["claim_id"].str.zfill(5))

all_claim_ids.update(dev_df["claim_id"].str.zfill(5))

all_claim_ids.update(test_df["claim_id"].str.zfill(5))

orphan_ids = claim_ids_from_docs - all_claim_ids

print()

print("Orphan IDs:")

print(sorted(orphan_ids))

print()

print("Number of orphan IDs:")

print(len(orphan_ids))

print()

print("First 10 filenames:")

for file in files[:10]:
    print(file.name)
