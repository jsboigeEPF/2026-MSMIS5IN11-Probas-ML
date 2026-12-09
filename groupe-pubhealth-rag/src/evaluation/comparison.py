"""Run and compare the planned PUBHEALTH test experiments."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from src import config
from src.evaluation.metrics import compute_metrics
from src.generation.llm_client import LLMClientError
from src.generation.output_schema import Prediction
from src.ingestion.document_loader import get_test_claim_ids, load_claims
from src.pipeline import llm_baseline, rag_pipeline
from src.pipeline.citation_verifier import CitationVerificationReport


EXPERIMENTS = {
    "E1": {"mode": "baseline", "with_documents": False, "rerank": False, "no_test": False},
    "E2": {"mode": "baseline", "with_documents": True, "rerank": False, "no_test": False},
    "E3": {"mode": "rag", "with_documents": True, "rerank": False, "no_test": False},
    "E4": {"mode": "rag", "with_documents": True, "rerank": True, "no_test": False},
    "E5": {"mode": "rag", "with_documents": True, "rerank": False, "no_test": True},
    "E6": {"mode": "rag", "with_documents": True, "rerank": True, "no_test": True},
}


def _claims_for_experiment(experiment_id: str, limit: int | None = None):
    try:
        specification = EXPERIMENTS[experiment_id]
    except KeyError:
        raise ValueError(f"Unknown experiment: {experiment_id}") from None

    claims = load_claims("test")  # Prediction data never includes labels.
    # A limited E1 run is a sample comparison with E2-E6, so use the same
    # evidence-backed test claims. An unlimited E1 remains the full baseline.
    use_evidence_subset = specification["with_documents"] or (
        experiment_id == "E1" and limit is not None
    )
    if use_evidence_subset:
        ids_with_documents = get_test_claim_ids(with_documents=True)
        claims = claims[
            claims["claim_id"].map(lambda value: str(value).zfill(5)).isin(ids_with_documents)
        ]
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        claims = claims.head(limit)
    return claims, specification


def _read_records(path: Path) -> dict[str, dict]:
    records = {}
    if not path.exists():
        return records
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                record = json.loads(line)
                records[str(record["claim_id"]).zfill(5)] = record
    return records


def _append_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_experiment(
    experiment_id: str,
    limit: int | None = None,
    predictions_dir: Path = config.PREDICTIONS_DIR,
) -> dict:
    """Generate and checkpoint one experiment; resume completed claims on rerun."""
    claims, specification = _claims_for_experiment(experiment_id, limit)
    output_path = Path(predictions_dir) / f"{experiment_id}.jsonl"
    existing = _read_records(output_path)
    completed = {claim_id for claim_id, record in existing.items() if not record.get("error")}
    generated = 0
    error = None

    exclude_claim_ids = get_test_claim_ids() if specification["no_test"] else None
    for row in claims.itertuples(index=False):
        claim_id = str(row.claim_id).zfill(5)
        if claim_id in completed:
            continue

        retrieved_chunks = []
        verification = None
        try:
            if specification["mode"] == "baseline":
                prediction = llm_baseline.predict(row.claim)
                final_prediction = prediction
            else:
                rag_result = rag_pipeline.predict(
                    row.claim,
                    rerank=specification["rerank"],
                    exclude_claim_ids=exclude_claim_ids,
                )
                prediction = rag_result.prediction
                final_prediction = rag_result.final_prediction
                retrieved_chunks = rag_result.retrieved_chunks
                verification = rag_result.verification
                error = rag_result.error
        except (LLMClientError, ValidationError, ValueError) as exc:
            prediction = Prediction(
                verdict="unproven",
                confidence=0.0,
                refs=[],
                explanation="The model call failed; no classification is available.",
                abstain=True,
            )
            final_prediction = prediction
            error = str(exc)

        record = {
            "experiment": experiment_id,
            "claim_id": claim_id,
            "model": config.OPENROUTER_MODEL,
            "temperature": config.OPENROUTER_TEMPERATURE,
            "rerank": specification["rerank"] if specification["mode"] == "rag" else None,
            "corpus": (
                "none" if specification["mode"] == "baseline"
                else "no_test" if specification["no_test"]
                else "full"
            ),
            "prediction": prediction.model_dump(),
            "final_prediction": final_prediction.model_dump(),
            "retrieved_chunks": [chunk.model_dump() for chunk in retrieved_chunks],
            "verification": verification.model_dump() if verification else None,
            "error": error,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
        _append_record(output_path, record)
        generated += 1
        if error:
            break
        completed.add(claim_id)

    target_ids = {str(value).zfill(5) for value in claims["claim_id"]}
    complete = target_ids <= completed
    return {
        "experiment": experiment_id,
        "generated_this_run": generated,
        "expected": len(target_ids),
        "complete": complete,
        "error": error,
        "predictions_file": str(output_path),
    }


def evaluate_experiment(
    experiment_id: str,
    limit: int | None = None,
    predictions_dir: Path = config.PREDICTIONS_DIR,
    metrics_dir: Path = config.METRICS_DIR,
) -> dict:
    """Evaluate complete predictions; gold labels are loaded only at evaluation."""
    claims, _ = _claims_for_experiment(experiment_id, limit)
    expected_ids = {str(value).zfill(5) for value in claims["claim_id"]}
    predictions_path = Path(predictions_dir) / f"{experiment_id}.jsonl"
    records = _read_records(predictions_path)

    missing = expected_ids - records.keys()
    failed = {claim_id for claim_id in expected_ids & records.keys() if records[claim_id].get("error")}
    if missing or failed:
        raise RuntimeError(
            f"Experiment {experiment_id} is incomplete: {len(missing)} missing, {len(failed)} failed."
        )

    # This is the first point where evaluation code requests test labels.
    test_with_labels = load_claims("test", with_labels=True)
    labels = {
        str(row.claim_id).zfill(5): row.label
        for row in test_with_labels.itertuples(index=False)
        if str(row.claim_id).zfill(5) in expected_ids
    }
    ordered_ids = [str(value).zfill(5) for value in claims["claim_id"]]
    model_predictions = [
        Prediction.model_validate(records[claim_id]["final_prediction"])
        for claim_id in ordered_ids
    ]
    verifications = [
        CitationVerificationReport.model_validate(records[claim_id]["verification"])
        if records[claim_id].get("verification")
        else None
        for claim_id in ordered_ids
    ]
    metrics = compute_metrics(
        [labels[claim_id] for claim_id in ordered_ids],
        model_predictions,
        verifications,
    )
    result = {
        "experiment": experiment_id,
        "model": config.OPENROUTER_MODEL,
        "n_claims": len(ordered_ids),
        **metrics,
    }
    metrics_path = Path(metrics_dir) / f"{experiment_id}.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def compare_results(
    experiment_ids: tuple[str, ...] = tuple(EXPERIMENTS),
    limit: int | None = None,
    predictions_dir: Path = config.PREDICTIONS_DIR,
    metrics_dir: Path = config.METRICS_DIR,
) -> list[dict]:
    """Evaluate selected completed experiments and write a compact comparison CSV."""
    results = [
        evaluate_experiment(
            experiment_id, limit=limit,
            predictions_dir=predictions_dir, metrics_dir=metrics_dir,
        )
        for experiment_id in experiment_ids
    ]
    path = Path(metrics_dir) / "comparison.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "experiment", "model", "n_claims", "accuracy", "macro_f1",
        "citation_support_rate", "abstention_rate",
    ]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)
    return results
