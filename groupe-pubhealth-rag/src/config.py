"""Paramètres centralisés du projet (voir Architecture.md, section 9)."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Chemins
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"
STORAGE_DIR = PROJECT_ROOT / "storage"

# Chunking (en mots : ~350 mots ≈ 500 tokens, ~55 mots ≈ 75 tokens)
CHUNK_SIZE_WORDS = 350
CHUNK_OVERLAP_WORDS = 55
MAX_CHUNK_CHARS = 2500      # garde-fou : un chunk ne dépasse jamais cette taille
MAX_DOC_CHARS = 50_000      # les documents plus longs sont tronqués avant découpage