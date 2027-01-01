import numpy as np
import pandas as pd
from src import config
from src.ingestion.document_loader import load_documents

CHUNK_COLUMNS = [
    "chunk_id", "document_id", "claim_id", "filename", "chunk_index", "text",
]


def chunk_text(
    text: str,
    size_words: int = config.CHUNK_SIZE_WORDS,
    overlap_words: int = config.CHUNK_OVERLAP_WORDS,
    max_chars: int = config.MAX_CHUNK_CHARS,
) -> list[str]:
    """Découpe un texte en fenêtres de mots qui se chevauchent.

    Un chunk s'arrête dès qu'il atteint size_words mots ou max_chars caractères.
    """
    if size_words <= 0 or not 0 <= overlap_words < size_words:
        raise ValueError("Il faut size_words > 0 et 0 <= overlap_words < size_words")

    words = text.split()
    n = len(words)
    chunks = []
    start = 0
    while start < n:
        end = start
        length = 0
        while end < n and end - start < size_words and length + len(words[end]) + 1 <= max_chars:
            length += len(words[end]) + 1
            end += 1
        if end == start:  # mot unique plus long que max_chars : on le tronque
            end = start + 1
        chunks.append(" ".join(words[start:end])[:max_chars])
        if end >= n:
            break
        # chevauchement proportionnel à la taille réelle de la fenêtre
        overlap = min(overlap_words, (end - start) * overlap_words // size_words)
        start = max(end - overlap, start + 1)
    return chunks


def build_chunks(
    documents: pd.DataFrame | None = None,
    size_words: int = config.CHUNK_SIZE_WORDS,
    overlap_words: int = config.CHUNK_OVERLAP_WORDS,
    max_chars: int = config.MAX_CHUNK_CHARS,
    max_doc_chars: int = config.MAX_DOC_CHARS,
) -> pd.DataFrame:
    """Transforme les documents en chunks avec métadonnées.

    chunk_id = <document_id>_c<index sur 3 chiffres> : unique et stable
    pour une configuration de chunking donnée. Le nombre de documents tronqués
    est conservé dans df.attrs["truncated_docs"] Les documents sans contenu (BOILERPLATE_MARKERS) sont écartés ; leur nombre est dans df.attrs["boilerplate_docs"]..
    """
    if documents is None:
        documents = load_documents()

    rows = []
    truncated = 0
    skipped = 0
    for doc in documents.itertuples(index=False):
        text = doc.text
        if len(text) < config.BOILERPLATE_MAX_CHARS and any(
            m in text for m in config.BOILERPLATE_MARKERS
        ):
            skipped += 1
            continue
        if len(text) > max_doc_chars:
            text = text[:max_doc_chars]
            truncated += 1
        for i, chunk in enumerate(chunk_text(text, size_words, overlap_words, max_chars)):
            rows.append(
                {
                    "chunk_id": f"{doc.document_id}_c{i:03d}",
                    "document_id": doc.document_id,
                    "claim_id": doc.claim_id,
                    "filename": doc.filename,
                    "chunk_index": i,
                    "text": chunk,
                }
            )

    df = pd.DataFrame(rows, columns=CHUNK_COLUMNS)
    df.attrs["truncated_docs"] = truncated
    df.attrs["boilerplate_docs"] = skipped
    return df


def save_chunks(df: pd.DataFrame, path=config.CHUNKS_FILE) -> None:
    """Sauvegarde les chunks en JSON Lines dans data/processed/."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(path, orient="records", lines=True, force_ascii=False)


def build_index(force: bool = False) -> None:
    """Construit les index ChromaDB et BM25 à partir des chunks (P1.5 / P1.6)."""
    from src.retrieval.bm25_search import build_bm25_index
    from src.retrieval.vector_store import build_vector_index

    if force or not config.CHUNKS_FILE.exists():
        save_chunks(build_chunks())
    chunks = pd.read_json(config.CHUNKS_FILE, lines=True, dtype={"claim_id": str})

    if config.EMBEDDINGS_FILE.exists() and not force:
        embeddings = np.load(config.EMBEDDINGS_FILE)
    else:
        from src.retrieval.embedder import embed_documents
        embeddings = embed_documents(chunks["text"].tolist())
        np.save(config.EMBEDDINGS_FILE, embeddings)

    build_vector_index(chunks, embeddings, force=force)
    build_bm25_index(chunks)
    print(f"build_index: {len(chunks)} chunks indexés (ChromaDB + BM25)")