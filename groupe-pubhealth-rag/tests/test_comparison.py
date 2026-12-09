import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.evaluation import comparison
from src.generation.output_schema import Prediction


def prediction(refs=None):
    return Prediction(
        verdict="true",
        confidence=0.8,
        refs=refs or [],
        explanation="A concise explanation.",
        abstain=False,
    )


def test_experiment_generates_without_loading_test_labels(monkeypatch):
    calls = []

    def fake_load_claims(split, with_labels=False):
        calls.append((split, with_labels))
        if with_labels:
            raise AssertionError("Prediction must not request gold labels")
        return pd.DataFrame([{"claim_id": "00001", "claim": "A claim."}])

    monkeypatch.setattr(comparison, "load_claims", fake_load_claims)
    monkeypatch.setattr(comparison, "get_test_claim_ids", lambda **kwargs: {"00001"})
    monkeypatch.setattr(comparison.llm_baseline, "predict", lambda claim: prediction())

    with tempfile.TemporaryDirectory(dir=comparison.config.PROJECT_ROOT) as temp_dir:
        output_dir = Path(temp_dir)
        result = comparison.run_experiment("E1", limit=1, predictions_dir=output_dir)
        record = json.loads((output_dir / "E1.jsonl").read_text(encoding="utf-8"))

    assert calls == [("test", False)]
    assert result["complete"]
    assert record["prediction"]["verdict"] == "true"
    assert record["experiment"] == "E1"


def test_evaluation_loads_labels_only_after_predictions_exist(monkeypatch):
    calls = []

    def fake_load_claims(split, with_labels=False):
        calls.append((split, with_labels))
        return pd.DataFrame([{"claim_id": "00001", "label": "true"}])

    monkeypatch.setattr(comparison, "load_claims", fake_load_claims)
    monkeypatch.setattr(comparison, "get_test_claim_ids", lambda **kwargs: {"00001"})

    with tempfile.TemporaryDirectory(dir=comparison.config.PROJECT_ROOT) as temp_dir:
        output_dir = Path(temp_dir)
        records_path = output_dir / "E1.jsonl"
        records_path.write_text(
            json.dumps({
                "claim_id": "00001",
                "experiment": "E1",
                "prediction": prediction().model_dump(),
                "final_prediction": prediction().model_dump(),
                "error": None,
            }) + "\n",
            encoding="utf-8",
        )
        metrics = comparison.evaluate_experiment(
            "E1", limit=1, predictions_dir=output_dir, metrics_dir=output_dir
        )

    assert calls[-1] == ("test", True)
    assert metrics["accuracy"] == 1.0


def test_no_test_experiment_excludes_all_test_claim_ids(monkeypatch):
    calls = []

    def fake_load_claims(split, with_labels=False):
        assert not with_labels
        return pd.DataFrame([
            {"claim_id": "00001", "claim": "A claim."},
            {"claim_id": "00002", "claim": "Another claim."},
        ])

    def fake_get_test_claim_ids(with_documents=False):
        return {"00001"} if with_documents else {"00001", "00002"}

    def fake_rag_predict(claim, *, rerank, exclude_claim_ids):
        calls.append((claim, rerank, exclude_claim_ids))
        item = prediction(["chunk_a"])
        return SimpleNamespace(
            prediction=item,
            final_prediction=item,
            retrieved_chunks=[],
            verification=None,
            error=None,
        )

    monkeypatch.setattr(comparison, "load_claims", fake_load_claims)
    monkeypatch.setattr(comparison, "get_test_claim_ids", fake_get_test_claim_ids)
    monkeypatch.setattr(comparison.rag_pipeline, "predict", fake_rag_predict)

    with tempfile.TemporaryDirectory(dir=comparison.config.PROJECT_ROOT) as temp_dir:
        output_dir = Path(temp_dir)
        result = comparison.run_experiment("E5", predictions_dir=output_dir)
        record = json.loads((output_dir / "E5.jsonl").read_text(encoding="utf-8"))

    assert result["expected"] == 1
    assert calls == [("A claim.", False, {"00001", "00002"})]
    assert record["corpus"] == "no_test"


def test_limited_e1_uses_same_evidence_backed_sample_as_other_experiments(monkeypatch):
    claims = pd.DataFrame([
        {"claim_id": "00001", "claim": "Without docs."},
        {"claim_id": "00002", "claim": "With docs."},
    ])
    monkeypatch.setattr(comparison, "load_claims", lambda *args, **kwargs: claims.copy())
    monkeypatch.setattr(comparison, "get_test_claim_ids", lambda **kwargs: {"00002"})

    sampled, _ = comparison._claims_for_experiment("E1", limit=1)

    assert sampled["claim_id"].tolist() == ["00002"]
