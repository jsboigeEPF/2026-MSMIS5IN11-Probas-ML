from src.main import build_parser


def test_predict_cli_accepts_mode_split_and_limit():
    args = build_parser().parse_args([
        "predict", "--mode", "rag", "--split", "test", "--limit", "5", "--no-rerank"
    ])

    assert args.mode == "rag"
    assert args.split == "test"
    assert args.limit == 5
    assert args.rerank is False


def test_experiment_cli_accepts_planned_experiment_ids():
    args = build_parser().parse_args(["experiment", "--id", "E5", "--limit", "5"])

    assert args.experiment_id == "E5"
    assert args.limit == 5


def test_evaluate_cli_defaults_to_all_experiments():
    args = build_parser().parse_args(["evaluate"])

    assert args.experiments == ["E1", "E2", "E3", "E4", "E5", "E6"]
