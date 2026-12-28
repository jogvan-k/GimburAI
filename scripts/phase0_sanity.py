"""Run the non-strength, 40-game Mini phase-0 sanity arena."""

from __future__ import annotations

import argparse
import json
import socket
import time
from dataclasses import replace
from pathlib import Path
from urllib.request import urlopen

from gimbur_nn.allocation import reserve_games
from gimbur_nn.arena import ArenaLineup, plan_arena, score_arena
from gimbur_nn.artifacts import (
    json_digest,
    sha256_file,
    source_digest,
    write_json_atomic,
)
from gimbur_nn.game_config import RULES_ID
from gimbur_nn.pipeline import (
    _load_config,
    _record_game_families,
    _run,
    _ServerProcess,
    _start_complete_model_server,
    _verified_training,
)


def run_sanity(config_path: Path, project: Path, output: Path) -> None:
    cfg = _load_config(config_path)
    if cfg.game_config != "mini_2p" or cfg.generations != 2:
        raise ValueError("sanity requires a completed two-generation Mini pilot configuration")
    model = Path(cfg.model_dir) / "gen1.pt"
    if not _verified_training(model, cfg):
        raise ValueError("no verified generation-1 checkpoint for the sanity arena")
    output.mkdir(parents=True)
    boards = reserve_games(Path(cfg.data_dir) / ".allocation.sqlite3", cfg.seed,
                           "development-arena", 1, "phase0-sanity", 10)
    lineups = [ArenaLineup("random", (1,), 0), ArenaLineup("greedy", (2,), 0)]
    schedule = plan_arena(boards, lineups, seat_count=2)
    labels = ["neural", "random", "greedy"]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        settings = replace(cfg.serve, host="127.0.0.1", port=sock.getsockname()[1])
    server = _ServerProcess()
    try:
        url = _start_complete_model_server(server, cfg, settings, model, project, "fp32")
        digest = sha256_file(model)
        result_path = output / "results.json"
        match = {
            "ai": ["nn-one-ply", "random", "greedy"], "playerLabels": labels,
            "games": len(schedule.allocation), "mapConfig": "mini", "parallelism": 2,
            "maxSimulations": 32, "searchTimeMs": 500, "maxRolloutDepth": 0,
            "nnUrl": url, "modelDigests": {url: digest}, "output": str(result_path),
            "allocation": schedule.allocation, "seatSchedule": schedule.seats,
        }
        manifest = {"rulesId": RULES_ID, "sourceSha256": source_digest(project), "match": match.copy()}
        match["evidenceId"] = json_digest(manifest)
        write_json_atomic(output / "manifest.json", manifest)
        match_path = output / "benchmark.json"
        write_json_atomic(match_path, match)
        start = time.monotonic()
        try:
            _run(
                ["dotnet", "run", "--project", cfg.dotnet_project, "--", "benchmark",
                 "--config", str(match_path)],
                label="Phase-0 sanity: 10 seat-swap pairs each against random and greedy",
                cwd=project,
            )
        except RuntimeError as exc:
            write_json_atomic(output / "report.json", {
                "passed": False, "reason": str(exc), "elapsedSeconds": time.monotonic() - start,
            })
            raise
        elapsed = time.monotonic() - start
        result = json.loads(result_path.read_text())
        assert result["evidenceId"] == match["evidenceId"]
        report = score_arena(schedule, lineups, labels, result, seed=boards[0]["setupSeed"])
        _record_game_families(cfg, "development-arena", result["games"])
        drain_deadline = time.monotonic() + 6
        while True:
            with urlopen(url + "/diagnostics", timeout=2) as response:
                diagnostics = json.load(response)
            queues = diagnostics["queues"]
            if queues["leaf_pending"] == queues["prior_pending"] == 0:
                break
            if time.monotonic() >= drain_deadline:
                raise RuntimeError("sanity arena left outstanding inference requests")
            time.sleep(0.05)
        assert diagnostics["prior"]["batches"] and diagnostics["leaf"]["batches"]
        write_json_atomic(output / "report.json", {
            "passed": True, "meaning": "qualified execution only; no strength comparison",
            "games": report["games"], "draws": report["draws"], "searchVisits": report.get("searchVisits"),
            "seatGains": {name: row["seatGains"] for name, row in report["comparisons"].items()},
            "modelSha256": digest, "resultSha256": sha256_file(result_path),
            "elapsedSeconds": elapsed, "diagnostics": diagnostics,
        })
    finally:
        server.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    run_sanity(args.config.resolve(), args.project_root.resolve(), args.output.resolve())
