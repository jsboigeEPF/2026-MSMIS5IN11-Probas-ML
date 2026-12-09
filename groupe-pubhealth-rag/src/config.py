"""Paramètres centralisés du projet (voir Architecture.md, section 9)."""
from pathlib import Path
import os

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Chemins
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"
STORAGE_DIR = PROJECT_ROOT / "storage"
RESULTS_DIR = PROJECT_ROOT / "results"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
METRICS_DIR = RESULTS_DIR / "metrics"

# Chunking (en mots : ~350 mots ≈ 500 tokens, ~55 mots ≈ 75 tokens)
CHUNK_SIZE_WORDS = 350
CHUNK_OVERLAP_WORDS = 55
MAX_CHUNK_CHARS = 2500      # garde-fou : un chunk ne dépasse jamais cette taille
MAX_DOC_CHARS = 50_000      # les documents plus longs sont tronqués avant découpage

# Documents sans contenu (page d'erreur Twitter), écartés avant le découpage
BOILERPLATE_MARKERS = ("JavaScript is disabled in your browser",)
BOILERPLATE_MAX_CHARS = 300

# Embeddings
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
EMBEDDINGS_FILE = PROCESSED_DIR / "chunk_embeddings.npy"

# Index
CHROMA_DIR = STORAGE_DIR / "chroma_db"
COLLECTION_NAME = "pubhealth_chunks"
BM25_FILE = STORAGE_DIR / "bm25_index" / "bm25.pkl"
N_VECTOR_CANDIDATES = 20
N_BM25_CANDIDATES = 20

# Reranking et recherche finale
RERANK_ENABLED = False
RERANKER_MODEL = "BAAI/bge-reranker-base"
RERANK_CANDIDATES = 30
FINAL_TOP_K = 5

# LLM (OpenRouter)
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_API_KEY = os.getenv("KEY_OPENROUTER", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "")
OPENROUTER_TIMEOUT_SECONDS = float(os.getenv("OPENROUTER_TIMEOUT_SECONDS", "60"))
OPENROUTER_TEMPERATURE = float(os.getenv("OPENROUTER_TEMPERATURE", "0"))
