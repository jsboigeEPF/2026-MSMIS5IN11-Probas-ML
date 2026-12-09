"""Command-line entry point for indexing, prediction and evaluation."""

import argparse
import json

from pydantic import ValidationError

from src import config
from src.evaluation.comparison import EXPERIMENTS, compare_results, run_experiment
from src.generation.llm_client import LLMClientError
from src.ingestion.document_loader import load_claims
from src.ingestion.indexer import build_index
from src.pipeline import llm_baseline, rag_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PUBHEALTH LLM fact-checking experiments")
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="Build or rebuild the retrieval indexes")
    index.add_argument("--force", action="store_true", help="Rebuild existing indexes")

    predict = commands.add_parser("predict", help="Predict claims from a PUBHEALTH split")
    predict.add_argument("--mode", choices=("baseline", "rag"), required=True)
    predict.add_argument("--split", choices=("train", "dev", "test"), default="test")
    predict.add_argument("--limit", type=int, help="Process at most this many claims")
    predict.add_argument(
        "--rerank", action=argparse.BooleanOptionalAction, default=None,
        help="Enable or disable reranking for RAG (default: project configuration)",
    )

    experiment = commands.add_parser("experiment", help="Run one planned E1-E6 experiment")
    experiment.add_argument("--id", dest="experiment_id", choices=tuple(EXPERIMENTS), required=True)
    experiment.add_argument("--limit", type=int, help="Process at most this many claims")

    evaluate = commands.add_parser("evaluate", help="Evaluate completed experiments")
    evaluate.add_argument(
        "--experiments", nargs="+", choices=tuple(EXPERIMENTS),
        default=list(EXPERIMENTS),
    )
    evaluate.add_argument("--limit", type=int, help="Evaluate the same first N claims used by each experiment")
    return parser


def _write_jsonl_line(file, record: dict) -> None:
    file.write(json.dumps(record, ensure_ascii=False) + "\n")
    file.flush()


def _predict_split(args: argparse.Namespace) -> int:
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")

    # load_claims defaults to with_labels=False; labels never enter prediction prompts.
    claims = load_claims(args.split)
    if args.limit is not None:
        claims = claims.head(args.limit)

    output_path = config.PREDICTIONS_DIR / f"{args.split}_{args.mode}.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as output:
        for row in claims.itertuples(index=False):
            record = {
                "claim_id": str(row.claim_id).zfill(5),
                "model": config.OPENROUTER_MODEL,
                "temperature": config.OPENROUTER_TEMPERATURE,
                "mode": args.mode,
                "prediction": None,
                "final_prediction": None,
                "retrieved_chunks": [],
                "verification": None,
                "error": None,
            }
            try:
                if args.mode == "baseline":
                    prediction = llm_baseline.predict(row.claim)
                    record["prediction"] = prediction.model_dump()
                    record["final_prediction"] = prediction.model_dump()
                else:
                    result = rag_pipeline.predict(row.claim, rerank=args.rerank)
                    record["prediction"] = result.prediction.model_dump()
                    record["final_prediction"] = result.final_prediction.model_dump()
                    record["retrieved_chunks"] = [chunk.model_dump() for chunk in result.retrieved_chunks]
                    record["verification"] = result.verification.model_dump() if result.verification else None
                    record["error"] = result.error
            except (LLMClientError, ValidationError, ValueError) as exc:
                record["error"] = str(exc)
                _write_jsonl_line(output, record)
                print(f"Prediction stopped at claim {record['claim_id']}: {exc}")
                print(f"Partial predictions saved to {output_path}")
                return 1

            _write_jsonl_line(output, record)
            if record["error"]:
                print(f"Prediction stopped at claim {record['claim_id']}: {record['error']}")
                print(f"Partial predictions saved to {output_path}")
                return 1

    print(f"Saved {len(claims)} predictions to {output_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "index":
        build_index(force=args.force)
        return 0
    if args.command == "predict":
        return _predict_split(args)
    if args.command == "experiment":
        result = run_experiment(args.experiment_id, limit=args.limit)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["complete"] else 1
    if args.command == "evaluate":
        if args.limit is not None and args.limit <= 0:
            raise ValueError("--limit must be positive")
        results = compare_results(tuple(args.experiments), limit=args.limit)
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
