"""Reproduce a failed, resumable multiplayer promotion with identical CPU models."""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import tempfile
from pathlib import Path

import torch
from gimbur_nn.artifacts import sha256_file, write_json_atomic
from gimbur_nn.game_config import CONFIGS_BY_NAME, RULES_ID
from gimbur_nn.pipeline import (
    PipelineConfig,
    PromotionConfig,
    PromotionGateConfig,
    ServeConfig,
    SimulateConfig,
    _candidate_model_path,
    _champion_manifest_path,
    _GimburServerProcess,
    _run_promotion_gates,
    _validate_promotion_config,
)
from gimbur_nn.transformer_model import MODEL_CONFIGS_BY_NAME, GimburTransformer


def find_port_pair() -> int:
    for _ in range(30):
        with socket.socket() as first, socket.socket() as second:
            first.bind(("127.0.0.1", 0))
            port = first.getsockname()[1]
            if port == 65535:
                continue
            try:
                second.bind(("127.0.0.1", port + 1))
            except OSError:
                continue
            return port
    raise RuntimeError("could not reserve adjacent loopback ports")


def run_fixture(directory: Path, preset: str) -> None:
    game = CONFIGS_BY_NAME[preset]
    seats = game.player_count
    cfg = PipelineConfig(
        map_config=game.map_name, game_config=preset, model_config="small", seed=71,
        data_dir=str(directory / "data"), model_dir=str(directory / "models"),
        results_dir=str(directory / "results"), simulate=SimulateConfig(players=seats),
        serve=ServeConfig(port=find_port_pair()),
        promotion=PromotionConfig(
            enabled=True,
            direct=PromotionGateConfig(games=2 * seats, parallelism=2, compare_with_greedy=False,
                                       opponents=["greedy"] * (seats - 1)),
            hybrid=PromotionGateConfig(enabled=False),
        ),
    )
    _validate_promotion_config(cfg)
    candidate = _candidate_model_path(cfg, 1, 0)
    candidate.parent.mkdir(parents=True)
    incumbent = Path(cfg.model_dir) / "incumbent.pt"

    def save_model(path: Path, seed: int) -> None:
        torch.manual_seed(seed)
        model = GimburTransformer(game, MODEL_CONFIGS_BY_NAME["small"])
        torch.save({
            "architecture": "catan_policy_value_v1", "checkpoint_version": 5,
            "game_config": preset, "model_config": "small", "rules_id": RULES_ID,
            "model_state_dict": model.state_dict(),
        }, path)

    save_model(incumbent, 1729)
    shutil.copyfile(incumbent, candidate)
    champion = {"generation": 0, "model": str(incumbent)}
    champion_path = _champion_manifest_path(cfg)
    write_json_atomic(champion_path, champion)
    incumbent_hash = sha256_file(incumbent)
    published_hash = sha256_file(champion_path)
    project = Path(__file__).resolve().parents[1]

    def evaluate() -> dict:
        return _run_promotion_gates(cfg, 1, 0, project, champion, _GimburServerProcess())["direct"]

    completed = evaluate()
    assert completed["confirmation"]["games"] == 2 * seats
    assert completed["confirmation"]["comparisons"]["incumbent"]["gain"] == 0
    assert completed["passed"] is False
    assert evaluate() == completed
    result = Path(completed["confirmation"]["result"])
    attempts = Path(str(result) + ".attempts")
    # Mimic stopping before the last attempt and result completion were committed.
    # Preserve the injected artifacts next to the report to make the fault auditable.
    checkpoint = max(attempts.glob("[!.]*.json"))
    checkpoint.rename(directory / "interrupted-game.json")
    result.with_suffix(".complete.json").rename(directory / "interrupted-completion.json")
    retained = {path.name: sha256_file(path) for path in attempts.glob("*.json")}
    assert evaluate() == completed
    assert {path.name: sha256_file(path) for path in attempts.glob("*.json")
            if path.name in retained} == retained
    save_model(candidate, 1730)
    stale = evaluate()
    assert stale["passed"] is False and "evidence changed" in stale["reason"]
    assert sha256_file(champion_path) == published_hash and sha256_file(incumbent) == incumbent_hash
    write_json_atomic(directory / "failed-gate-report.json", {
        "preset": preset, "incumbentSha256": incumbent_hash, "incumbentRetained": True,
        "confirmation": completed, "changedArtifact": stale,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("small_3p", "standard_4p"), default="small_3p")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path(tempfile.mkdtemp(prefix="gimbur-arena-smoke-"))
    if args.output is not None:
        output.mkdir(parents=True)
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    torch.set_num_threads(1)
    run_fixture(output.resolve(), args.preset)
    print(output / "failed-gate-report.json")
