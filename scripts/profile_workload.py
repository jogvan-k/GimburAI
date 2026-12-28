"""Measure representative CLI workloads before committing a larger allocation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from urllib.request import Request, urlopen

from gimbur_nn.allocation import reserve_games
from gimbur_nn.artifacts import write_json_atomic
from gimbur_nn.pipeline import MonitoringConfig, PipelineConfig, _MonitorProcess

PROJECT = Path(__file__).resolve().parents[1]
CLI = ["dotnet", str(PROJECT / "src/Gimbur.Cli/bin/Release/net10.0/gimbur.dll")]


def diagnostics(url: str) -> dict:
    with urlopen(url.rstrip("/") + "/diagnostics", timeout=5) as response:
        return json.load(response)


def warm(url: str, state: str) -> None:
    request = Request(
        url.rstrip("/") + "/state/predict",
        data=json.dumps({"states": [state]}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=10) as response:
        if not json.load(response).get("player_win_probabilities"):
            raise RuntimeError("warm-up produced no inference result")


def game_metrics(workload: str, artifact: Path) -> dict:
    if workload == "simulate":
        paths = sorted(artifact.glob("*.json"))
        decisions = search_visits = skipped = 0
        unique: set[bytes] = set()
        for path in paths:
            game = json.loads(path.read_text())
            states = game["states"]
            for state in states:
                if not state["actions"]:
                    continue
                decisions += 1
                skipped += int(not state["simulations"] and state["valueTarget"] is None)
                serialized = game["board"]["serialized"] + "|" + state["serializedState"]
                unique.add(hashlib.blake2b(serialized.encode(), digest_size=16).digest())
            search_visits += sum(state["searchVisits"] for state in states)
        return {
            "acceptedGames": len(paths), "decisions": decisions, "searchVisits": search_visits,
            "duplicateDecisions": decisions - len(unique), "unsearchedDecisions": skipped,
            "bytes": sum(path.stat().st_size for path in paths),
        }
    result = json.loads(artifact.read_text())
    return {
        "acceptedGames": result["totalGames"] - result["timeouts"] - result["invalidGames"],
        "timeouts": result["timeouts"], "invalidGames": result["invalidGames"],
        "searchVisits": sum(game["searchVisits"] for game in result["games"]),
        "decisions": sum(game["decisions"] for game in result["games"]),
        "bytes": artifact.stat().st_size,
    }


def memory_peaks(directory: Path) -> dict:
    columns = ("memory_used_mib", "gpu_memory_used_mib", "gimbur_rss_mib", "inference_rss_mib")
    peaks = dict.fromkeys(columns)
    for path in directory.glob("*.csv"):
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                for key in columns:
                    if row.get(key):
                        value = float(row[key])
                        peaks[key] = max(value, peaks[key] or 0.0)
    return peaks


def profile(args: argparse.Namespace) -> None:
    settings = json.loads(args.config.read_text())
    if "seatSchedule" in settings:
        raise ValueError("profile a representative roster without reusing a confirmatory schedule")
    url = args.inference_url
    warm_state = args.warm_state.read_text().strip() if args.warm_state else None
    if url and not warm_state:
        raise ValueError("an inference profile requires a real serialized state to warm up")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True)
    cpus = len(os.sched_getaffinity(0))
    concurrency = [value for value in args.concurrency if 0 < value <= cpus]
    if not concurrency:
        raise ValueError("no requested concurrency level fits the available CPUs")
    for parallelism in concurrency:
        directory = args.output / f"{args.workload}-{parallelism}"
        directory.mkdir()
        artifact = directory / ("games" if args.workload == "simulate" else "arena.json")
        resolved = settings | {"games": args.games, "parallelism": parallelism, "verbosity": "quiet"}
        if url:
            if set(resolved.get("nnUrls", [])) - {url}:
                raise ValueError("profile requires one inference endpoint for the monitored model")
            resolved["nnUrl"] = url
        allocation = reserve_games(
            args.output / "allocation.sqlite3", args.seed,
            "training" if args.workload == "simulate" else "development-arena",
            0, directory.name, args.games + max(50, args.games // 2),
        )
        resolved["allocation"] = allocation
        if args.workload == "simulate":
            resolved.update(export=str(artifact), exportFormat="json", oversample=1)
        else:
            resolved["output"] = str(artifact)
        config = directory / "workload.json"
        write_json_atomic(config, resolved)
        monitoring = directory / "monitoring"
        monitor_cfg = PipelineConfig(monitoring=MonitoringConfig(True, 1, str(monitoring)))
        if url and warm_state:
            warm(url, warm_state)
        before = diagnostics(url) if url else {}
        monitor = _MonitorProcess(monitor_cfg, directory.name, url)
        start = time.monotonic()
        try:
            subprocess.run([*CLI, args.workload, "--config", str(config)], cwd=PROJECT, check=True)
        finally:
            seconds = time.monotonic() - start
            monitor.stop()
        after = diagnostics(url) if url else {}
        report = game_metrics(args.workload, artifact)
        accepted = report["acceptedGames"]
        report.update({
            "concurrency": parallelism,
            "elapsedSeconds": seconds,
            "acceptedGamesPerHour": accepted * 3600 / seconds,
            "visitsPerSecond": report["searchVisits"] / seconds,
            "bytesPerAcceptedGame": report["bytes"] / accepted if accepted else None,
            "memoryPeaksMiB": memory_peaks(monitoring),
            "inferenceBefore": before,
            "inferenceAfter": after,
        })
        if args.training_stats:
            epochs = [json.loads(line) for line in args.training_stats.read_text().splitlines()]
            report["trainingSamplesPerSecond"] = epochs[-1]["metrics"]["trainSamplesPerSecond"]
        write_json_atomic(directory / "profile.json", report)
        print(f"{directory.name}: {accepted} accepted games in {seconds:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=("simulate", "benchmark"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 8, 16])
    parser.add_argument("--inference-url")
    parser.add_argument("--warm-state", type=Path)
    parser.add_argument("--training-stats", type=Path)
    profile(parser.parse_args())
