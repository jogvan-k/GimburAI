from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from gimbur_nn.allocation import register_setup_families, reserve_games
from gimbur_nn.artifacts import file_records
from gimbur_nn.game_config import RULES_ID
from gimbur_nn.pipeline import (
    BenchmarkConfig,
    PipelineConfig,
    SimulateConfig,
    TrainConfig,
    _build_serve_config,
    _complete_benchmark,
    _count_json_files,
    _discard_stop_reason,
    _ensure_inference_artifacts,
    _freeze_benchmark,
    _generation_complete,
    _load_config,
    _load_section,
    _precision_benchmark_name,
    _precision_model_path,
    _publish_verified_model,
    _reload_config,
    _run_gen0_milestones,
    _save_progress_chart,
    _save_summary,
    _step_simulate,
    _step_train,
    _verified_benchmark,
    _verified_training,
)


def test_benchmark_evidence_detects_budget_model_and_result_changes(tmp_path) -> None:
    path = tmp_path / "arena.json"
    settings = {"games": 2, "maxSimulations": 32, "ai": ["nn", "greedy"]}
    details = {"checkpointSha256": "first"}
    evidence = _freeze_benchmark(path, settings, details, tmp_path)
    path.write_text(json.dumps({"rulesId": RULES_ID, "evidenceId": evidence, "totalGames": 2}))
    assert _verified_benchmark(path, details) is None
    _complete_benchmark(path, evidence)
    assert _verified_benchmark(path, details)["totalGames"] == 2
    with pytest.raises(ValueError, match="evidence changed"):
        _freeze_benchmark(path, settings | {"maxSimulations": 64}, details, tmp_path)
    with pytest.raises(ValueError, match="evidence changed"):
        _verified_benchmark(path, {"checkpointSha256": "second"})
    with path.open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="evidence changed"):
        _verified_benchmark(path, details)


def test_interrupted_champion_publication_retries_without_certifying_partial_output(
    tmp_path, monkeypatch,
) -> None:
    cfg = PipelineConfig()
    source = tmp_path / "model.pt"
    source.write_bytes(b"checkpoint fixture")
    source.with_suffix(".pt.manifest.json").write_text(json.dumps({
        "version": 1, "rulesId": RULES_ID, "architecture": "catan_policy_value_v1",
        "checkpointVersion": 5, "gameConfig": cfg.game_config, "modelConfig": cfg.model_config,
        "files": file_records([source], source.parent),
    }))
    destination = tmp_path / "champion.pt"

    def interrupt(*args, **kwargs):
        raise InterruptedError("before publishing completion")

    with monkeypatch.context() as injected:
        injected.setattr("gimbur_nn.pipeline._write_json_atomic", interrupt)
        with pytest.raises(InterruptedError):
            _publish_verified_model(source, destination, cfg)
    assert destination.read_bytes() == source.read_bytes()
    assert not _verified_training(destination, cfg)
    _publish_verified_model(source, destination, cfg)
    assert _verified_training(destination, cfg)


def test_game_allocations_do_not_overlap_across_generations_and_splits(tmp_path) -> None:
    ledger = tmp_path / "allocation.sqlite3"
    allocations = [
        reserve_games(ledger, 42, "training", 0, "self-play", 1000),
        reserve_games(ledger, 42, "training", 1, "self-play", 1000),
        reserve_games(ledger, 42, "validation", 0, "frozen", 1000),
        reserve_games(ledger, 42, "development-arena", 0, "benchmark", 10_000),
        reserve_games(ledger, 42, "confirmatory-arena", 0, "sealed", 10_000),
    ]
    games = [game for allocation in allocations for game in allocation]
    assert len({game["gameId"] for game in games}) == len(games)
    assert len({game["setupSeed"] for game in games}) == len(games)


def test_allocations_resume_and_extend_under_concurrent_dispatch(tmp_path) -> None:
    ledger = tmp_path / "allocation.sqlite3"
    first = reserve_games(ledger, 7, "training", 0, "self-play", 8)
    with ThreadPoolExecutor(max_workers=2) as pool:
        later = [
            pool.submit(reserve_games, ledger, 7, "training", 0, "self-play", count)
            for count in (18, 12)
        ]
        extended, retried = (future.result() for future in later)

    assert extended[:8] == first
    assert extended[:12] == retried
    assert extended[8]["attempt"] == 9
    assert reserve_games(ledger, 7, "training", 0, "self-play", 8) == first
    with pytest.raises(ValueError, match="seed"):
        reserve_games(ledger, 8, "training", 0, "self-play", 8)


def test_setup_family_membership_survives_retries_and_replay_window_changes(tmp_path) -> None:
    ledger = tmp_path / "allocation.sqlite3"
    first, next_family = "a" * 64, "b" * 64
    register_setup_families(ledger, "validation", [first])
    register_setup_families(ledger, "validation", [first])
    with pytest.raises(ValueError, match="belongs to validation"):
        register_setup_families(ledger, "training", [next_family, first])
    register_setup_families(ledger, "confirmatory-arena", [next_family])
    with pytest.raises(ValueError, match="belongs to confirmatory-arena"):
        register_setup_families(ledger, "development-arena", [next_family])


def test_train_config_loads_replay_window() -> None:
    config = _load_section(TrainConfig, {"replayGenerations": 5})

    assert config.replay_generations == 5


def test_train_config_defaults_to_two_retained_checkpoints() -> None:
    assert TrainConfig().checkpoint_retention == 2


def test_pipeline_config_loads_nested_promotion_defaults_and_overrides(tmp_path) -> None:
    path = tmp_path / "pipeline.json"
    path.write_text(
        json.dumps(
            {
                "promotion": {
                    "enabled": True,
                    "additionalTrainingGames": 250,
                    "direct": {"minimumImprovementVsGreedy": 0.02},
                }
            }
        )
    )

    config = _load_config(path)

    assert config.promotion.enabled
    assert config.promotion.additional_training_games == 250
    assert config.promotion.direct.games == 10_000
    assert config.promotion.direct.minimum_improvement_vs_greedy == 0.02
    assert config.promotion.hybrid.games == 1_000


def test_pipeline_config_loads_gen0_milestones(tmp_path) -> None:
    path = tmp_path / "pipeline.json"
    path.write_text(json.dumps({"gen0Milestones": [200, 400, 600]}))

    config = _load_config(path)

    assert config.gen0_milestones == [200, 400, 600]
    assert config.gen0_games == 600


def test_pipeline_config_loads_fp16_inference_settings(tmp_path) -> None:
    path = tmp_path / "pipeline.json"
    path.write_text(
        json.dumps(
            {
                "inference": {
                    "exportFp16": True,
                    "simulationPrecision": "fp16",
                    "benchmarkPrecisions": ["fp32", "fp16"],
                    "promotionPrecision": "fp16",
                }
            }
        )
    )

    config = _load_config(path)

    assert config.inference.export_fp16
    assert config.inference.simulation_precision == "fp16"
    assert config.inference.benchmark_precisions == ["fp32", "fp16"]
    assert _precision_model_path(Path("model.pt"), "fp16") == Path("model.fp16.pt")


def test_pipeline_rejects_fp16_without_export(tmp_path) -> None:
    path = tmp_path / "pipeline.json"
    path.write_text(json.dumps({"inference": {"simulationPrecision": "fp16"}}))

    with pytest.raises(ValueError, match="exportFp16"):
        _load_config(path)


def test_pipeline_loads_monitoring_interval(tmp_path) -> None:
    path = tmp_path / "pipeline.json"
    path.write_text(
        json.dumps(
            {
                "monitoring": {
                    "enabled": True,
                    "intervalSeconds": 120,
                    "outputDir": "metrics",
                }
            }
        )
    )

    config = _load_config(path)

    assert config.monitoring.enabled
    assert config.monitoring.interval_seconds == 120
    assert config.monitoring.output_dir == "metrics"


def test_precision_benchmark_names_are_distinct_when_comparing_precisions() -> None:
    config = PipelineConfig()
    config.inference.benchmark_precisions = ["fp32", "fp16"]

    assert _precision_benchmark_name(config, "nn", "fp32") == "nn-fp32"
    assert _precision_benchmark_name(config, "nn", "fp16") == "nn-fp16"


def test_pipeline_config_reloads_in_place(tmp_path) -> None:
    path = tmp_path / "pipeline.json"
    path.write_text(json.dumps({"simulate": {"games": 10}, "train": {"lr": 5e-5}}))
    config = _load_config(path)
    original = config

    path.write_text(json.dumps({"simulate": {"games": 20}, "train": {"lr": 2e-5}}))
    reloaded = _reload_config(config)

    assert reloaded is original
    assert config.simulate.games == 20
    assert config.train.lr == 2e-5


@pytest.mark.parametrize("milestones", [[400, 200], [200, 200], [0, 200]])
def test_pipeline_rejects_invalid_gen0_milestones(tmp_path, milestones) -> None:
    path = tmp_path / "pipeline.json"
    path.write_text(json.dumps({"gen0Milestones": milestones}))

    with pytest.raises(ValueError, match="gen0Milestones"):
        _load_config(path)


def test_gen0_milestones_use_cumulative_targets(tmp_path, monkeypatch) -> None:
    cfg = PipelineConfig(
        data_dir=str(tmp_path / "data"),
        model_dir=str(tmp_path / "models"),
        results_dir=str(tmp_path / "results"),
        gen0_milestones=[200, 400, 600],
        benchmarks=[BenchmarkConfig(name="nn", games=1, ai=["nn", "greedy"])],
    )
    targets: list[int] = []

    def simulate(*args, target_games_override=None, **kwargs):
        targets.append(target_games_override)

    def train(cfg, gen, root, out_path_override=None, **kwargs):
        out_path_override.parent.mkdir(parents=True, exist_ok=True)
        out_path_override.write_text("model")
        out_path_override.with_suffix(".pt.manifest.json").write_text(json.dumps({
            "version": 1, "architecture": "catan_policy_value_v1", "checkpointVersion": 5,
            "rulesId": RULES_ID,
            "gameConfig": cfg.game_config, "modelConfig": cfg.model_config,
            "files": file_records([out_path_override], out_path_override.parent),
        }))

    def benchmark(cfg, gen, root, url, output_path_for=None, **kwargs):
        path = output_path_for("nn")
        path.parent.mkdir(parents=True, exist_ok=True)
        result = {
            "totalGames": 1,
            "draws": 0,
            "winRates": [{"ai": "nn", "label": "nn", "wins": 1, "rate": 1.0}],
        }
        path.write_text(json.dumps(result))
        return {"nn": result}

    monkeypatch.setattr("gimbur_nn.pipeline._step_simulate", simulate)
    monkeypatch.setattr("gimbur_nn.pipeline._step_train", train)
    monkeypatch.setattr("gimbur_nn.pipeline._step_benchmark", benchmark)
    monkeypatch.setattr("gimbur_nn.pipeline._start_complete_model_server", lambda *a, **k: "url")
    monkeypatch.setattr("gimbur_nn.pipeline._save_bootstrap_progress_chart", lambda *a: True)

    class NoopServer:
        def stop(self):
            pass

    _run_gen0_milestones(cfg, tmp_path, NoopServer(), NoopServer())

    assert targets == [200, 400, 600]
    assert (tmp_path / "models/champions/gen0/model.pt").read_text() == "model"


def test_pipeline_rejects_invalid_explicit_promotion_score(tmp_path) -> None:
    path = tmp_path / "pipeline.json"
    path.write_text(
        json.dumps(
            {
                "promotion": {
                    "enabled": True,
                    "direct": {"minimumScoreVsGreedy": 1.01},
                }
            }
        )
    )

    with pytest.raises(ValueError, match="minimum score versus greedy"):
        _load_config(path)


def test_multiplayer_promotion_requires_complete_blocks(tmp_path) -> None:
    path = tmp_path / "pipeline.json"
    config = {
        "mapConfig": "small", "gameConfig": "small_3p", "simulate": {"players": 3},
        "promotion": {
            "enabled": True, "hybrid": {"enabled": False},
            "direct": {"games": 7, "opponents": ["greedy", "greedy"]},
        },
    }
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="whole 6-game blocks"):
        _load_config(path)
    config["promotion"]["direct"]["games"] = 12
    path.write_text(json.dumps(config))
    assert _load_config(path).promotion.direct.opponents == ["greedy", "greedy"]


def test_promotion_generation_completion_uses_terminal_decision(tmp_path) -> None:
    cfg = PipelineConfig(
        model_dir=str(tmp_path / "models"),
        results_dir=str(tmp_path / "results"),
    )
    cfg.promotion.enabled = True

    assert not _generation_complete(cfg, 2)
    decision = tmp_path / "results/promotion/gen2/generation.json"
    decision.parent.mkdir(parents=True)
    decision.write_text('{"status":"rejected"}')
    assert _generation_complete(cfg, 2)


def test_train_config_loads_value_blending_and_state_sampling() -> None:
    config = _load_section(
        TrainConfig,
        {
            "mctsValueWeightStart": 0.75,
            "mctsValueWeightEnd": 0.25,
            "victoryPointSamplingStatistic": "average",
            "victoryPointSamplingUpperPercentage": 0.25,
        },
    )

    assert config.mcts_value_weight_start == 0.75
    assert config.mcts_value_weight_end == 0.25
    assert config.victory_point_sampling_statistic == "average"
    assert config.victory_point_sampling_upper_percentage == 0.25


def test_simulate_config_loads_parallelism_and_exploration() -> None:
    config = _load_section(
        SimulateConfig,
        {
            "parallelism": 8,
            "maxPendingEvaluations": 16,
            "leafEvaluationTimeoutMs": 250,
            "drainTimeoutMs": 750,
            "maxErrorsPerGame": 3,
            "maxDiscardRate": 0.1,
            "rootDirichletAlpha": 0.4,
            "rootDirichletEpsilon": 0.2,
            "visitTemperature": 0.8,
            "temperatureMoves": 24,
        },
    )

    assert config.parallelism == 8
    assert config.max_pending_evaluations == 16
    assert config.leaf_evaluation_timeout_ms == 250
    assert config.drain_timeout_ms == 750
    assert config.max_errors_per_game == 3
    assert config.max_discard_rate == 0.1
    assert config.root_dirichlet_alpha == 0.4
    assert config.root_dirichlet_epsilon == 0.2
    assert config.visit_temperature == 0.8
    assert config.temperature_moves == 24


def test_serve_config_loads_fractional_batch_window() -> None:
    config = _load_section(
        type(PipelineConfig().serve), {"batchWindowMs": 1.5, "compileModel": True}
    )

    assert config.batch_window_ms == 1.5
    assert config.compile_model
    generated = _build_serve_config(
        serve_cfg=config,
        game_config="mini_2p",
        model_path=Path("model.fp16.pt"),
        model_config="small",
    )
    assert generated["batchWindowMs"] == 1.5
    assert generated["compileModel"] is True


def test_accepted_count_excludes_discarded_files(tmp_path) -> None:
    (tmp_path / "accepted.json").write_text("{}")
    discarded = tmp_path / "discarded"
    discarded.mkdir()
    (discarded / "bad.json").write_text("{}")

    assert _count_json_files(tmp_path) == 1


def test_discard_stop_thresholds(tmp_path) -> None:
    discarded = tmp_path / "discarded"
    discarded.mkdir()
    for index in range(3):
        (discarded / f"{index}.json").write_text("{}")

    sim = SimulateConfig(max_discarded_games=2)
    assert _discard_stop_reason(tmp_path, sim).startswith("discarded games")

    sim = SimulateConfig(max_discarded_games=10, max_consecutive_discards=2)
    assert _discard_stop_reason(tmp_path, sim).startswith("consecutive discards")


def test_step_simulate_writes_discard_policy_config(tmp_path, monkeypatch) -> None:
    cfg = PipelineConfig(
        data_dir=str(tmp_path / "data"),
        model_dir=str(tmp_path / "models"),
        simulate=SimulateConfig(
            games=1,
            max_errors_per_game=3,
            discard_games_with_fallbacks=True,
            max_discard_rate=0.1,
        ),
    )
    monkeypatch.setattr(
        "gimbur_nn.pipeline.subprocess.run",
        lambda *args, **kwargs: type("R", (), {"returncode": 0})(),
    )

    with pytest.raises(ValueError, match="expected 1 accepted"):
        _step_simulate(cfg, 0, tmp_path, None)

    config = json.loads((tmp_path / "models/.configs/simulate_gen0.json").read_text())
    assert config["maxErrorsPerGame"] == 3
    assert config["discardGamesWithFallbacks"] is True
    assert config["maxDiscardRate"] == 0.1
    assert config["greedyPrior"] is True
    assert config["rootDirichletAlpha"] == 0.3
    assert config["rootDirichletEpsilon"] == 0.25
    assert config["visitTemperature"] == 1.0
    assert config["temperatureMoves"] == 30


def test_step_simulate_rejects_untracked_neural_data_precision(tmp_path) -> None:
    cfg = PipelineConfig(
        data_dir=str(tmp_path / "data"),
        model_dir=str(tmp_path / "models"),
        simulate=SimulateConfig(games=2),
    )
    data = tmp_path / "data/gen1"
    data.mkdir(parents=True)
    (data / "game.json").write_text("{}")

    with pytest.raises(RuntimeError, match="predates inference precision tracking"):
        _step_simulate(cfg, 1, tmp_path, "http://localhost:8000")


def test_step_train_passes_value_blending_and_state_sampling(tmp_path, monkeypatch) -> None:
    cfg = PipelineConfig(
        data_dir=str(tmp_path / "data"),
        model_dir=str(tmp_path / "models"),
        train=TrainConfig(
            mcts_value_weight_start=0.75,
            mcts_value_weight_end=0.25,
            victory_point_sampling_statistic="average",
            victory_point_sampling_upper_percentage=0.25,
        ),
    )
    monkeypatch.setattr("gimbur_nn.pipeline._run", lambda *args, **kwargs: None)

    with pytest.raises(RuntimeError, match="did not publish"):
        _step_train(cfg, 0, tmp_path)

    config = json.loads((tmp_path / "models/.configs/train_gen0.json").read_text())
    assert config["mctsValueWeightStart"] == 0.75
    assert config["mctsValueWeightEnd"] == 0.25
    assert config["victoryPointSamplingStatistic"] == "average"
    assert config["victoryPointSamplingUpperPercentage"] == 0.25
    assert "modelType" not in config
    assert "outputMode" not in config


def test_step_train_resumes_incomplete_epoch_checkpoint(tmp_path, monkeypatch) -> None:
    model = tmp_path / "models/gen0.pt"
    checkpoint_dir = tmp_path / "models/gen0_checkpoints"
    checkpoint_dir.mkdir(parents=True)
    model.write_text("best model")
    (checkpoint_dir / "epoch_1.pt").write_text("epoch")
    cfg = PipelineConfig(data_dir=str(tmp_path / "data"), model_dir=str(tmp_path / "models"))
    monkeypatch.setattr("gimbur_nn.pipeline._run", lambda *args, **kwargs: None)

    with pytest.raises(RuntimeError, match="did not publish"):
        _step_train(cfg, 0, tmp_path)

    config = json.loads((tmp_path / "models/.configs/train_gen0.json").read_text())
    assert config["resume"] == str(checkpoint_dir)


def test_step_train_skips_completed_epoch_checkpoint(tmp_path, monkeypatch) -> None:
    model = tmp_path / "models/gen0.pt"
    checkpoint_dir = tmp_path / "models/gen0_checkpoints"
    checkpoint_dir.mkdir(parents=True)
    model.write_text("best model")
    (checkpoint_dir / "epoch_1.pt").write_text("epoch")
    (checkpoint_dir / "training_complete").write_text("1\n")
    cfg = PipelineConfig(data_dir=str(tmp_path / "data"), model_dir=str(tmp_path / "models"))
    manifest = {
        "version": 1,
        "files": file_records([model], model.parent),
        "architecture": "catan_policy_value_v1",
        "rulesId": RULES_ID,
        "checkpointVersion": 5,
        "gameConfig": cfg.game_config,
        "modelConfig": cfg.model_config,
    }
    model.with_suffix(".pt.manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(
        "gimbur_nn.pipeline._run",
        lambda *args, **kwargs: pytest.fail("completed training should be skipped"),
    )

    _step_train(cfg, 0, tmp_path)


def test_ensure_inference_artifacts_exports_missing_fp16(tmp_path, monkeypatch) -> None:
    model = tmp_path / "model.pt"
    model.write_text("fp32")
    cfg = PipelineConfig(model_dir=str(tmp_path))
    cfg.inference.export_fp16 = True
    calls: list[list[str]] = []

    def run(args, **kwargs):
        calls.append(args)
        Path(args[-1]).write_text("fp16")

    monkeypatch.setattr("gimbur_nn.pipeline._run", run)

    _ensure_inference_artifacts(cfg, model, tmp_path)

    assert (tmp_path / "model.fp16.pt").read_text() == "fp16"
    assert calls[0][-4:] == ["--source", str(model), "--out", str(tmp_path / "model.fp16.pt")]


def test_complete_mode_generates_state_sim_and_one_train_config(tmp_path, monkeypatch) -> None:
    cfg = PipelineConfig(
        data_dir=str(tmp_path / "data"),
        model_dir=str(tmp_path / "models"),
        model_config="small",
        simulate=SimulateConfig(games=1),
        train=TrainConfig(batch_size=22, mcts_value_weight_start=0.7),
    )
    monkeypatch.setattr(
        "gimbur_nn.pipeline.subprocess.run",
        lambda *args, **kwargs: type("R", (), {"returncode": 0})(),
    )
    monkeypatch.setattr("gimbur_nn.pipeline._run", lambda *args, **kwargs: None)

    with pytest.raises(ValueError, match="expected 1 accepted"):
        _step_simulate(cfg, 0, tmp_path, None)
    with pytest.raises(RuntimeError, match="did not publish"):
        _step_train(cfg, 0, tmp_path)

    sim = json.loads((tmp_path / "models/.configs/simulate_gen0.json").read_text())
    state = json.loads((tmp_path / "models/.configs/train_gen0.json").read_text())
    assert sim["exportType"] == "GameState"
    assert state["data"] == [str(tmp_path / "data/gen0")]
    assert state["modelConfig"] == "small"
    assert state["batchSize"] == 22
    assert state["maxGames"] == 1
    assert state["mctsValueWeightStart"] == 0.7
    assert "outputMode" not in state


def test_promotion_training_caps_newest_generation_to_exact_target(tmp_path, monkeypatch) -> None:
    cfg = PipelineConfig(
        data_dir=str(tmp_path / "data"),
        model_dir=str(tmp_path / "models"),
        simulate=SimulateConfig(games=75),
        train=TrainConfig(replay_generations=3),
    )
    monkeypatch.setattr("gimbur_nn.pipeline._run", lambda *args, **kwargs: None)

    with pytest.raises(RuntimeError, match="did not publish"):
        _step_train(cfg, 2, tmp_path, max_games_override=150, config_suffix="_attempt1")

    train_config = json.loads(
        (tmp_path / "models/.configs/train_gen2_attempt1.json").read_text()
    )
    assert train_config["maxGames"] == 150
    assert train_config["data"] == [
        str(tmp_path / "data/gen2"),
        str(tmp_path / "data/gen1"),
        str(tmp_path / "data/gen0"),
    ]


def test_complete_mode_resume_requires_valid_manifests_and_content(tmp_path) -> None:
    cfg = PipelineConfig(
        data_dir=str(tmp_path / "data"),
        model_dir=str(tmp_path / "models"),
        results_dir=str(tmp_path / "results"),
        simulate=SimulateConfig(games=1),
        benchmarks=[],
    )
    data = tmp_path / "data/gen0"
    data.mkdir(parents=True)
    game = data / "game.json"
    game.write_text("{}")
    assert not _generation_complete(cfg, 0)
    (tmp_path / "models").mkdir()
    model = tmp_path / "models/gen0.pt"
    model.write_text("weights fixture")
    assert not _generation_complete(cfg, 0)

    manifests = data / ".manifests"
    manifests.mkdir()
    (manifests / "simulation-1.json").write_text(json.dumps({
        "version": 1, "rulesId": RULES_ID, "acceptedGames": 1, "files": file_records([game], data),
    }))
    model.with_suffix(".pt.manifest.json").write_text(json.dumps({
        "version": 1, "architecture": "catan_policy_value_v1", "checkpointVersion": 5,
        "rulesId": RULES_ID,
        "gameConfig": cfg.game_config, "modelConfig": cfg.model_config,
        "files": file_records([model], model.parent),
    }))
    assert _generation_complete(cfg, 0)
    game.write_text("truncated")
    assert not _generation_complete(cfg, 0)
    game.write_text("{}")
    model.write_text("changed")
    assert not _generation_complete(cfg, 0)


def test_summary_preserves_confidence_metadata(tmp_path) -> None:
    cfg = PipelineConfig(results_dir=str(tmp_path))
    results = {
        0: {
            "hybrid": {
                "totalGames": 10000,
                "draws": 0,
                "winRates": [
                    {
                        "ai": "nn-placement-state",
                        "wins": 5100,
                        "rate": 0.51,
                        "confidence95Margin": 0.009796,
                        "worstCaseConfidence95Margin": 0.0098,
                    }
                ],
            }
        }
    }

    _save_summary(cfg, results)

    benchmark = json.loads((tmp_path / "summary.json").read_text())[0]["benchmarks"]["hybrid"]
    assert benchmark["confidence95Margin"]["nn-placement-state"] == 0.009796
    assert benchmark["worstCaseConfidence95Margin"]["nn-placement-state"] == 0.0098


def test_summary_write_is_atomic_and_preserves_list_schema(tmp_path) -> None:
    cfg = PipelineConfig(results_dir=str(tmp_path))

    _save_summary(cfg, {0: {}})

    assert json.loads((tmp_path / "summary.json").read_text()) == [
        {"generation": 0, "benchmarks": {}}
    ]


def test_benchmark_config_loads_parallelism() -> None:
    config = _load_section(BenchmarkConfig, {"parallelism": 12})

    assert config.parallelism == 12


def test_progress_chart_accepts_confidence_error_bars(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    cfg = PipelineConfig(
        results_dir=str(tmp_path),
        benchmarks=[BenchmarkConfig(name="hybrid", ai=["nn-placement-state", "greedy"])],
    )
    results = {
        0: {
            "hybrid": {
                "winRates": {"nn-placement-state": 0.51, "greedy": 0.49},
                "confidence95Margin": {"nn-placement-state": 0.0098},
            }
        }
    }

    assert _save_progress_chart(cfg, results)
    assert (tmp_path / "progress.png").is_file()
