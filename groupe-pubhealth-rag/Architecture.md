# Architecture — Health Fact Checker

## 1. Mission

Build a Python application that classifies health claims using PUBHEALTH
and compares:

1. **LLM baseline**: claim sent to an LLM without retrieved documents.
2. **Hybrid RAG**: claim + evidence passages retrieved from PUBHEALTH.

Use published BERT/SciBERT results from the reference paper only as
external baselines. Do not train or reimplement these models.

The application must be simple, modular, reproducible and runnable from
the project root (`groupe-pubhealth-rag/`).

## 2. Scope and data rules

- Use **PUBHEALTH only**.
- Use `data/sources/PUBHEALTH_EVIDENCE_DOCS/` as the RAG document corpus.
- Read `train.tsv`, `dev.tsv` and `test.tsv` from `data/pubhealth/`.
- Use the four PUBHEALTH labels: `true`, `false`, `mixture`, `unproven`.
- Do not send reference labels, fact-checker explanations, `main_text`
  or gold answers to either LLM pipeline.
- Use test labels only after predictions have been generated, for evaluation.
- Preserve source document IDs, filenames and URLs when available.
  Never invent metadata.
- Evidence documents may be associated with particular claims. Inspect
  their naming and metadata, document this limitation, and do not claim
  that the corpus is independent of the benchmark.

## 3. End-to-end workflow

### 3.1 Document indexing

Run indexing once, then rebuild only when the corpus or indexing
configuration changes.

```mermaid
flowchart TD
    A["data/sources/PUBHEALTH_EVIDENCE_DOCS/*.txt"] --> B["Load and clean documents"]
    B --> C["Split into chunks"]
    C --> D["Keep chunk IDs and source metadata"]
    C --> E["Generate embeddings"]
    D --> F["ChromaDB vector index"]
    E --> F
    D --> G["BM25 lexical index"]
```

For each chunk, store:

- `chunk_id` (unique and stable);
- `document_id`;
- `text`;
- `filename`;
- `url` and `title`, if available.

Initial chunking parameters: about 500 tokens with 75-token overlap.
Split on paragraph boundaries where possible. Make these values
configurable.

Chunking safeguards. Windows are cut by words (350 words, 55 words of
overlap) and by a 2,500-character guard. When the guard cuts a window
early (text without spaces between words, for example a PDF converted
without spaces), the overlap is reduced in proportion to the real window
size so that the chunk still advances. The first version advanced by a
single word and produced up to 896 near-identical chunks for one document
(15 documents, 17 % of the index). Documents that are only a boilerplate
error page (`config.BOILERPLATE_MARKERS`, shorter than
`config.BOILERPLATE_MAX_CHARS`) are skipped (346 documents). Current
index: 18,290 chunks. See `notebooks/01_retrieval_analysis.ipynb`. windows are cut by words
(350 words, 55 words of overlap) and by a 2,500-character guard. On
text without spaces between words (for example a PDF converted without
spaces), the character guard cuts the window before the overlap size,
the next chunk advances by a single word, and one document produces
hundreds of near-identical chunks (15 documents, 17 % of the index; see
`notebooks/01_retrieval_analysis.ipynb`). This is documented, not fixed.

Use the same embedding model for document chunks and claim queries:
`BAAI/bge-small-en-v1.5`.

### 3.2 Claim verification

```mermaid
flowchart TD
    A["Health claim"] --> B["Normalize claim"]
    B --> C["LLM-only baseline"]
    C --> D["Baseline prediction"]

    B --> E["Hybrid RAG"]
    E --> F1["Semantic search: embeddings + ChromaDB"]
    E --> F2["Lexical search: BM25"]
    F1 --> G["RRF rank fusion"]
    F2 --> G
    G --> H["Optional reranking"]
    H --> I["Select top passages"]
    I --> J["LLM: claim + evidence"]
    J --> K["Structured JSON prediction"]
    K --> L["Validate output and references"]
    L --> M["Check citation support"]
    M --> N["Final answer or abstention"]

    D --> O["Evaluation"]
    N --> O
```

Hybrid retrieval steps:

1. Embed the claim and retrieve the top 20 candidates from ChromaDB.
2. Retrieve the top 20 candidates with BM25.
3. Merge ranked lists using Reciprocal Rank Fusion (RRF).
4. Optionally rerank the merged candidates with
   `BAAI/bge-reranker-base`.
5. Send the top 5 passages to the LLM, including their `chunk_id` and
   source metadata.

Make reranking configurable (`enabled: true/false`) so results can be
compared with and without it. Keep retrieval counts and top-K
configurable.

If retrieval returns no useful evidence, the system must be able to
abstain rather than generate an evidence-based verdict without evidence.

## 4. LLM output contract

Both pipelines must return the same JSON structure:

```json
{
  "verdict": "mixture",
  "confidence": 0.82,
  "refs": ["chunk_001", "chunk_014"],
  "explanation": "Short explanation based only on the available input.",
  "abstain": false
}
```

Fields:

- `verdict`: one of `true`, `false`, `mixture`, `unproven`.
- `confidence`: float between 0 and 1; an LLM estimate, not a calibrated
  probability.
- `refs`: list of chunk IDs used. Empty for the LLM-only baseline.
- `explanation`: concise justification. For RAG, it must be grounded in
  retrieved passages.
- `abstain`: boolean indicating that the system cannot provide a
  sufficiently supported conclusion.

Validate the structure with Pydantic. Reject unknown labels, invalid
confidence values and malformed outputs. Use the same field names in
the schema, prompts, saved predictions and evaluation code.

## 5. Citation verification

Run verification after RAG generation:

1. **Reference validation (Python):** every ID in `refs` must exist in
   the passages actually supplied to the LLM. Reject invented or
   unavailable IDs.
2. **Citation support:** use a separate LLM verification call to assess
   whether each cited passage supports the relevant explanation or
   verdict. Return a boolean per citation and a short reason.
3. **Verdict consistency:** check whether the explanation and verdict
   are consistent with the retrieved evidence.

If references are invalid or the answer is not sufficiently supported,
do not mark it as verified. Return an abstention or, if enabled, perform
one additional retrieval/generation attempt. Limit retries to one to
avoid loops.

Keep verification results separate from the LLM's original prediction.
A verifier is an aid to citation checking, not proof that a medical
claim is scientifically true.

## 6. Evaluation

Run all experiments on the same held-out PUBHEALTH test claims.

Experiments:

- Published BERT/SciBERT results: transcribe the metrics from the paper;
  do not reproduce the models.
- LLM-only baseline.
- Hybrid RAG without reranking.
- Hybrid RAG with reranking.

Report at most three primary metrics:

1. **Accuracy** — proportion of correct predictions.
2. **Macro-F1** — F1 averaged equally across the four classes.
3. **Citation Support Rate** — proportion of checked citations judged
   to be supported by their source passage.

Also report the abstention rate as a supplementary value. Define
explicitly how abstentions are handled in classification metrics.
Keep predictions, retrieved chunk IDs and verification outcomes for
analysis.

Only compare published paper scores directly when dataset split, label
mapping, metric definition and evaluation protocol match. Otherwise
label the comparison as indicative.

## 7. Project structure

The structure below matches the current data locations. Keep the
original PUBHEALTH files where they are; do not move or duplicate them
unless there is a concrete reason.

```text
groupe-pubhealth-rag/
├── data/                        # not versioned, except data/README.md
│   ├── README.md                # provenance, licence, file locations
│   ├── pubhealth/
│   │   ├── train.tsv
│   │   ├── dev.tsv
│   │   └── test.tsv
│   ├── sources/
│   │   └── PUBHEALTH_EVIDENCE_DOCS/
│   │       └── doc_*.txt
│   └── processed/               # chunks.jsonl, chunk_embeddings.npy
│
├── storage/                     # Generated indexes; not versioned
│   ├── chroma_db/
│   └── bm25_index/
│
├── results/                     # Experiment outputs
│   ├── predictions/
│   ├── metrics/
│   └── paper_results.csv
│
├── notebooks/
│   └── 01_retrieval_analysis.ipynb
│
├── src/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── document_loader.py
│   │   └── indexer.py
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── types.py
│   │   ├── embedder.py
│   │   ├── vector_store.py
│   │   ├── bm25_search.py
│   │   └── hybrid_search.py
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── llm_client.py
│   │   ├── prompts.py
│   │   └── output_schema.py
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── llm_baseline.py
│   │   ├── rag_pipeline.py
│   │   └── citation_verifier.py
│   └── evaluation/
│       ├── __init__.py
│       ├── metrics.py
│       └── comparison.py
│
├── tests/
│   ├── test_data.py
│   ├── test_retrieval.py
│   ├── test_generation.py
│   └── test_verification.py
│
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
├── Architecture.md
└── Agent.md
```

### Module responsibilities

| Module | Responsibility |
|---|---|
| `config.py` | Paths, model names, chunking, retrieval counts, reranking flag and LLM settings. |
| `document_loader.py` | Load `.txt` evidence files and source metadata from the configured evidence directory. |
| `indexer.py` | Clean, chunk, embed and build/persist ChromaDB and BM25 indexes. |
| `types.py` | `RetrievedChunk` model shared by both parts (see section 12). |
| `embedder.py` | Load the embedding model and encode claims/chunks. |
| `vector_store.py` | Create/load ChromaDB and run vector searches. |
| `bm25_search.py` | Build/load BM25 index and run lexical searches. |
| `hybrid_search.py` | Run both searches, apply RRF and optional reranking; return ranked chunks. |
| `llm_client.py` | Call the chosen LLM API; handle API errors and timeouts. |
| `prompts.py` | Prompts for baseline, RAG and citation verification. |
| `output_schema.py` | Pydantic schemas for predictions and verification results. |
| `llm_baseline.py` | Run the LLM without retrieved evidence. |
| `rag_pipeline.py` | Orchestrate retrieval, LLM generation and citation verification. |
| `citation_verifier.py` | Validate chunk IDs and check citation support. |
| `metrics.py` | Calculate classification and citation metrics. |
| `comparison.py` | Compare experiment outputs and published paper results. |
| `main.py` | CLI entry point for indexing, prediction and evaluation. |

Keep modules small. Do not add agents, MCP servers, plugins, a web
framework or a database beyond ChromaDB unless a concrete project
requirement needs them. Use direct Python function calls between
modules.

## 8. Configuration and dependencies

Put tunable settings in `src/config.py` or a small YAML configuration
file, not scattered through the code:

- data, storage and results paths;
- embedding and reranker model names;
- chunk size and overlap;
- vector and BM25 candidate counts;
- final top-K;
- reranking enabled/disabled;
- LLM provider/model and generation settings.

Use `.env` for API credentials. Commit `.env.example`, never `.env`.

Suggested dependencies:

- `pandas`
- `sentence-transformers`
- `chromadb`
- `rank-bm25`
- `pydantic`
- `scikit-learn`
- `python-dotenv`
- `pytest`
- `langchain-text-splitters` (only for text splitting)
- `matplotlib` and `ipykernel` (analysis notebook)
- the selected LLM provider's official SDK

Do not add PDF dependencies unless the corpus actually contains PDFs.
Do not add LangChain orchestration if direct Python calls are sufficient.

## 9. Required execution flow

Provide clear commands in `README.md` and make them work from the
project root (`groupe-pubhealth-rag/`). At minimum support:

1. `python -m src.main index` — build or rebuild document indexes.
2. `python -m src.main predict --mode baseline` — run the LLM-only
   baseline.
3. `python -m src.main predict --mode rag` — run Hybrid RAG.
4. `python -m src.main evaluate` — calculate metrics and generate
   comparison files.

The exact CLI implementation may differ, but these operations must be
available and documented. Avoid rebuilding indexes for every prediction.

## 10. Implementation order

1. Inspect PUBHEALTH files and confirm the TSV columns, evidence file
   format, and claim/document identifiers.
2. Implement document loading, chunking and persistent indexes.
3. Test vector search and BM25 separately.
4. Implement RRF and optional reranking; inspect sample retrieval
   results.
5. Implement and test the LLM-only baseline.
6. Implement Hybrid RAG and structured output validation.
7. Implement citation verification.
8. Run baseline and RAG experiments on the same test claims.
9. Calculate metrics and compare against published paper results.

## 11. Quality and safety requirements

- Never commit API keys, `.env`, virtual environments or large
  generated indexes.
- Do not expose test labels or fact-checker explanations to either LLM
  pipeline.
- Save model and configuration details with each experiment.
- Keep source metadata and chunk IDs through retrieval, generation and
  verification.
- Handle missing documents, empty retrieval results, malformed LLM
  output, API failures and invalid citations without crashing.
- If evidence is insufficient, abstain rather than inventing sources
  or claims.
- Add tests for data loading, retrieval results, invalid reference IDs,
  malformed JSON and unsupported citations.

## 12. Interface contract between Part 1 and Part 2

Two people work on this project in parallel: one on Part 1 (data and
retrieval), one on Part 2 (LLM, verification, evaluation). The two
parts are coupled **only** through this contract. Each person codes
against it and never needs to read the other's code.

### 12.1 What Part 1 provides to Part 2

```python
# src/retrieval/types.py
class RetrievedChunk(BaseModel):
    chunk_id: str            # unique, stable for a given indexing config
    document_id: str
    text: str
    filename: str
    url: str | None = None
    title: str | None = None
    score: float             # final score (RRF or reranker); higher = better
    rank: int                # 1 = best

# src/retrieval/hybrid_search.py
def search(claim: str, rerank: bool | None = None,
           top_k: int | None = None,
           exclude_claim_ids: set[str] | None = None) -> list[RetrievedChunk]: ...

# src/ingestion/document_loader.py
def load_claims(split: str, with_labels: bool = False) -> pandas.DataFrame: ...
def get_test_claim_ids(with_documents: bool = False) -> set[str]: ...

# src/ingestion/indexer.py
def build_index(force: bool = False) -> None: ...

```

Behaviour:

- `search`: returns chunks sorted by rank, at most `top_k` of them.
  `None` means "use the value from `config.py`" (`FINAL_TOP_K`,
  `RERANK_ENABLED`). Part 2 passes `rerank` explicitly in experiments.
  Returns an **empty list** when nothing is found; it does not raise.
  Raises `RuntimeError` with a clear message if the index is missing.
- `load_claims`: `split` is `"train"`, `"dev"` or `"test"`. Columns:
  `claim_id` (str), `claim` (str), and `label` only if
  `with_labels=True`. Only the evaluation code uses `with_labels=True`.
  Prediction code must never request labels.
- `get_test_claim_ids`: returns valid test claim IDs without loading labels.
  With `with_documents=True`, returns only IDs with at least one evidence file.
- `build_index`: builds ChromaDB and BM25 indexes in `storage/`;
  skips the build if indexes exist, unless `force=True`.
- `chunk_id` is an opaque string. Part 2 must not parse it.
- Part 2 does not read retrieval keys from `config.py` (chunking,
  candidate counts, model names). It only calls the functions above.

Implementation notes (Part 1):

- `claim_id` is a string; evidence documents use the 5-digit form (`str.zfill(5)`).
- `exclude_claim_ids` simulates the `no_test` configuration. Get the IDs with `get_test_claim_ids()` from `document_loader.py`. Without it, the search uses all documents (`full`).
- Only 63 of 1233 test claims have evidence documents.
- `url` and `title` are always `None`: the data contains neither.
- `chunk_id` looks like `doc_00099_01_c000` but stays opaque for Part 2.
- Data paths: `data/pubhealth/*.tsv` and `data/sources/PUBHEALTH_EVIDENCE_DOCS/`.

### 12.2 What Part 2 provides to Part 1

Nothing. Part 1 never imports from `generation/`, `pipeline/` or
`evaluation/`. If Part 1 needs something from Part 2, add it to this
section first.

### 12.3 Stubs until Part 1 is ready

Task C.0 in `Tracking_Plan.md` creates `types.py` and stub versions of
the functions above. The stub `search` returns fixed fake chunks with
`filename="STUB"`. Part 2 develops and tests against it. Task C.1
replaces the stubs with the real implementation. Results computed with
`filename="STUB"` chunks must never be reported.

### 12.4 Rules for working in parallel

- Each person edits only the files of their part (see the file column
  in `Tracking_Plan.md`).
- Shared files (`config.py`, `requirements.txt`, `README.md`,
  `.env.example`): add only to your own section, never rewrite the
  other person's lines. In `config.py`, retrieval keys and LLM keys
  stay in separate blocks.
- A change to section 12 must be written here **and** logged in the
  handoff log of `Tracking_Plan.md`. The other person's agent reads
  both before working.
- Facts the other part needs but the contract does not yet cover
  (for example the exact `claim_id` format found in P1.1) go in the
  handoff log, not in a chat message.