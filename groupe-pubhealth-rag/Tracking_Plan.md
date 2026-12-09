
# Tracking Plan — Health Fact Checker

## Purpose
Track implementation progress. Read this file before working and update it after each task.
The project is divided into two parts, done **in parallel** by two people.
Both parts are aligned only through section 12 of `Architecture.md`
(interface contract) and the handoff log at the end of this file.

**Owners:** Part 1 = Juliana PATINO GIRALDO, Part 2 = Caroline LIN.

**Statuses:**
- [ ] En attente
- [~] En cours
- [x] Réalisé (implementation and tests validated)

# PART 1 — Data Processing and RAG Engine

**Goal:** Build and validate the data loading, indexing and hybrid retrieval components.

| ID | Task | File(s) to fill | Status | Validation criteria |
|---|---|---|---|---|
| P1.1 | Inspect PUBHEALTH TSV files and evidence documents | `README.md` (limites), `tests/test_data.py` | [x] | Columns, formats, IDs, associations and data limitations documented |
| P1.2 | Load and preprocess `.txt` documents | `src/ingestion/document_loader.py` | [x] | Files and metadata loaded; missing/empty files handled |
| P1.3 | Split documents into chunks | `src/ingestion/indexer.py`, `src/config.py` | [x] | Configurable chunking; unique IDs and source metadata preserved |
| P1.4 | Generate embeddings | `src/retrieval/embedder.py` | [x] | `BAAI/bge-small-en-v1.5` works for documents and queries |
| P1.5 | Build persistent ChromaDB index | `src/retrieval/vector_store.py`, `src/ingestion/indexer.py` | [X] | Index can be saved, loaded and searched |
| P1.6 | Build persistent BM25 index | `src/retrieval/bm25_search.py` | [x] | Lexical search works and returns valid chunk IDs |
| P1.7 | Implement hybrid retrieval | `src/retrieval/hybrid_search.py` | [x] | Vector + BM25 + RRF work correctly |
| P1.8 | Add optional reranking | `src/retrieval/hybrid_search.py`, `src/config.py` | [x] | `BAAI/bge-reranker-base` can be enabled or disabled |
| P1.9 | Test retrieval components | `tests/test_data.py`, `tests/test_retrieval.py` | [ ] | Loading, chunking, search, ranking and edge-case tests pass |

**Part 1 completion:** Both indexes work, hybrid retrieval is validated with and without reranking, and source metadata is preserved.

# PART 2 — LLM, Verification and Evaluation

**Goal:** Implement claim classification, citation verification and experimental evaluation.

| ID | Task | File(s) to fill | Status | Validation criteria |
|---|---|---|---|---|
| P2.1 | Configure LLM client and API access | `src/generation/llm_client.py`, `.env.example` | [x] | API calls, timeouts and errors handled; secrets protected |
| P2.2 | Create prompts and Pydantic schemas | `src/generation/prompts.py`, `src/generation/output_schema.py` | [x] | Structured output validated; four labels enforced |
| P2.3 | Implement LLM-only baseline | `src/pipeline/llm_baseline.py`, `tests/test_generation.py` | [x] | Claim-only prediction; no evidence or gold labels supplied |
| P2.4 | Implement Hybrid RAG pipeline | `src/pipeline/rag_pipeline.py` | [x] | Retrieved passages correctly supplied to LLM |
| P2.5 | Implement citation verification | `src/pipeline/citation_verifier.py`, `tests/test_verification.py` | [x] | Invalid IDs and unsupported citations detected |
| P2.6 | Implement abstention and error handling | `src/pipeline/rag_pipeline.py`, `src/pipeline/citation_verifier.py` | [x] | Insufficient evidence and failures handled safely |
| P2.7 | Implement evaluation metrics | `src/evaluation/metrics.py` | [x] | Accuracy, Macro-F1, Citation Support Rate and abstention rate |
| P2.8 | Run experiments and compare results | `src/evaluation/comparison.py`, `results/` | [x] | Per the owner's reduced-scope instruction, E1/E2/E3/E5 were compared on the same 10-claim sample and documented; E4/E6 remain unavailable because reranker weights could not be fetched |
| P2.9 | Implement CLI and documentation | `src/main.py`, `README.md` | [x] | CLI help and targeted Part 2 tests pass; README documents commands and current experiment status |

**Part 2 completion:** Both pipelines work, verification and abstention are tested, experiments are reproducible and results are documented.

# CROSS-PART TASKS

| ID | Task | File(s) to fill | Status | Validation criteria |
|---|---|---|---|---|
| C.0 | Create contract stubs | `src/retrieval/types.py`, `src/retrieval/hybrid_search.py` (stub `search`), `src/ingestion/document_loader.py` (stub `load_claims`), `src/ingestion/indexer.py` (stub `build_index`) | [x] | Importable; signatures match section 12 of `Architecture.md`; stub chunks have `filename="STUB"`. Done first, by Part 1 owner. |
| C.1 | Integration: replace stubs with real code | `src/retrieval/hybrid_search.py`, `src/ingestion/document_loader.py`, `src/ingestion/indexer.py` | [x] | Requires P1.7 and P2.4 done. `baseline` and `rag` run end to end on 5 test claims with no `STUB` chunk. Done by whoever finishes second. |

# Agent Working Rules

1. Read `Architecture.md` (including section 12), `Agent.md`, this file and the handoff log before implementation.
2. Inspect existing code before creating or modifying files.
3. Work on one task at a time and respect dependencies.
4. Prioritize unfinished tasks; resume an existing task before starting unrelated work.
5. Keep code simple. Avoid unnecessary abstractions, dependencies and refactoring.
6. Run relevant tests before marking a task as `Réalisé`.
7. Update this file immediately after each task:
   - Set `En cours` when starting.
   - Set `Réalisé` only after successful validation.
   - Add a short note if implementation is partial or blocked.
8. Never overwrite working code without a clear reason.
9. Parts 1 and 2 are done in parallel. Do not wait for the other part: code against section 12 and the stubs from C.0. Part 2 tasks that need retrieval (P2.4, P2.5, P2.6) can be validated with the stub. P2.8 (experiments) must not start before C.1 is `Réalisé`.
10. Edit only the files of your own part. In shared files, touch only your own section.
11. Never change the interface contract silently. Update section 12 of `Architecture.md` and add a handoff log entry.
12. After finishing a task that the other part depends on, add a handoff log entry (what is available, how to call it, any useful finding).
13. At the end of each session, report completed tasks, remaining work, blockers and the next recommended task.

## Progress Summary

| Part | Réalisé | En cours | En attente |
|---|---:|---:|---:|
| Part 1 | 7 | 0 | 2 |
| Part 2 | 9 | 0 | 0 |
| Cross-part | 2 | 0 | 0 |

**The agent must keep this summary synchronized with task statuses.**

## Handoff log

Add one line per entry, newest at the bottom. Types: `Available` (something is ready to use), `Contract change`, `Finding` (a fact the other part needs), `Blocked`.

| Date | From | Type | Message |
|---|---|---|---|
| 2026-12-07 | Part 1 | Available | C.0 done: stubs importable. load_claims(split, with_labels=False) is real. |
| 2026-12-08 | Part 1 | Finding | P1.1 done: valid rows 9804/1214/1233; only 63 test claims have evidence docs (403 train, 44 dev); 5 orphan doc IDs. load_claims drops leaky columns by default. |
| 2026-12-08 | Part 1 | Finding | P1.2 done: load_documents() returns DataFrame (document_id, claim_id, doc_index, filename, text). 4194 docs loaded, 6 empty skipped. Raw web pages, no title/url (None). Very uneven lengths: chunking caps size. |
| 2026-12-08 | Part 1 | Available | P1.3/P1.4 done: 22454 chunks in data/processed/chunks.jsonl, embeddings in chunk_embeddings.npy (384-d). chunk_id format doc_XXXXX_NN_cNNN. Docs truncated at 50k chars. Env must be Python 3.12 or 3.13. |
| 2026-12-08 | Part 1 | Available | P1.5/P1.6/P1.7 done: search() is real (vector + BM25 + RRF), no STUB chunks. Needs data/processed/ and storage/ locally (see README). |
| 2026-12-08 | Part 1 | Contract change | search() gains optional exclude_claim_ids (set of 5-digit claim IDs) for the no_test config; use get_test_claim_ids(). Backward compatible. rerank ignored until P1.8. |
| 2026-12-08 | Part 1 | Available | P1.8 done: search(rerank=True) reranks the top 30 RRF candidates with BAAI/bge-reranker-base. Defaults in config.py (RERANK_ENABLED=False, FINAL_TOP_K=5). Raises RuntimeError if index missing. Reranker needs ~1 GB download and several GB of free RAM; scores are in 0-1 and not comparable with RRF scores. |
| 2026-12-08 | Part 2 | Contract change | Added get_test_claim_ids(with_documents=False) to section 12. It returns valid test IDs without labels; with_documents=True selects the 63 test claims that have evidence files. Used for E2-E6 and no_test exclusion. |
| 2026-12-08 | Part 2 | Available | C.1 validated: real local ChromaDB/BM25 retrieval and both pipelines ran on five test claims with mocked LLM responses; no STUB chunks. Indexes contain 22,454 chunks; test IDs count 1,233 and evidence-backed test IDs 63. Live OpenRouter access fails with connection reset in this environment, so mocked outputs are not experiment results. |
| 2026-12-08 | Part 2 | Available | P2.9 complete: CLI supports index, predict, experiment E1-E6, and evaluate. CLI help and targeted Part 2 tests passed. |
| 2026-12-08 | Part 2 | Finding | P2.8 completed at the owner's reduced sample scope: E1/E2/E3/E5 evaluated on the same 10 evidence-backed test claims. Metrics are in results/metrics/comparison.csv. E4/E6 were not run because Hugging Face did not provide the BAAI/bge-reranker-base checkpoint. |
| 2026-12-08 | Part 2 | Available | All generation and citation-verification prompts now use English to match the English claims and evidence. Existing sample metrics remain from the previous French prompts; rerun a sample before comparing prompt-language effects. |
