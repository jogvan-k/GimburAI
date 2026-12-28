"""Run a small CPU-only smoke test using the CLI, trainer and inference entry points."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from http.client import HTTPConnection
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from gimbur_nn.allocation import reserve_games
from gimbur_nn.game_config import CONFIGS_BY_NAME, RULES_ID
from gimbur_nn.state_tokenizer import StateTokenizer

PROJECT = Path(__file__).resolve().parents[1]
CLI = ["dotnet", str(PROJECT / "src/Gimbur.Cli/bin/Release/net10.0/gimbur.dll")]
ENV = os.environ | {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
PRESETS = ("mini_2p", "small_2p", "small_3p", "standard_3p", "standard_4p")


def run(args: list[str], *, failure: str | None = None) -> None:
    result = subprocess.run(
        args, cwd=PROJECT, env=ENV, capture_output=True, text=True, timeout=240, check=False
    )
    if failure is None and result.returncode == 0:
        return
    if failure is not None and result.returncode != 0 and failure in result.stderr:
        return
    raise RuntimeError(
        f"Unexpected exit {result.returncode}: {args}\n{result.stdout}\n{result.stderr}"
    )


def interrupt_after_commit(args: list[str], committed: Path, log: Path) -> None:
    """Kill an owned process just after an atomic artifact becomes visible."""
    with log.open("w") as output:
        process = subprocess.Popen(args, cwd=PROJECT, env=ENV, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 60
            while not committed.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.005)
            if not committed.exists() or process.poll() is not None:
                raise AssertionError(f"could not interrupt after publishing {committed}")
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)


def wait_for_json(server: subprocess.Popen, url: str) -> dict:
    for _ in range(100):
        if server.poll() is not None:
            raise RuntimeError(f"Inference exited with {server.returncode}")
        try:
            with urlopen(url, timeout=1) as response:
                return json.load(response)
        except URLError:
            time.sleep(0.1)
    raise RuntimeError(f"Service did not become available at {url}")


def check_action_admission(state: str, inference_url: str, map_name: str, seats: int) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        action_url = f"http://127.0.0.1:{sock.getsockname()[1]}"
    assembly = PROJECT / "src/Gimbur.Server/bin/Release/net10.0/Gimbur.Server.dll"
    server = subprocess.Popen(
        ["dotnet", str(assembly), "--urls", action_url],
        cwd=PROJECT, env=ENV | {"InferenceModels__fixture": inference_url},
    )

    def payload(overrides: dict) -> bytes:
        return json.dumps({
            "state": state, "config": map_name, "playerCount": seats, "rulesId": RULES_ID,
            "searchTimeMs": 500, "maxRolloutDepth": 3, "maxSimulations": 2,
        } | overrides).encode()

    def choose(overrides: dict, status: int) -> dict:
        request = Request(action_url + "/choose-action", data=payload(overrides),
                          headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=6) as response:
                assert response.status == status
                return json.load(response)
        except HTTPError as error:
            assert error.code == status, error.read()
            return {}

    try:
        wait_for_json(server, action_url + "/health")
        diagnostics = inference_url + "/diagnostics"
        with urlopen(diagnostics, timeout=2) as response:
            initial = json.load(response)["prior"]["batches"]
        choose({"aiMode": "mcts-nn-ai", "modelId": "unknown"}, 400)
        choose({"maxSimulations": 10_001}, 400)
        choose({"rulesId": "old-rules"}, 400)
        choose({"state": "x" * 18_000}, 413)
        overfilled = state.split("|")
        overfilled[7] = "/".join(["Z0000", *(["00000"] * (seats - 1))])
        choose({"state": "|".join(overfilled)}, 400)
        with urlopen(diagnostics, timeout=2) as response:
            assert json.load(response)["prior"]["batches"] == initial
        action = choose({"aiMode": "mcts-nn-ai", "modelId": "fixture"}, 200)
        assert 0 < action["totalSimulations"] <= 2 and action["priorNodesRequested"] > 0
        assert action["leafEvaluationStates"] > 0
        assert action["evaluationFailures"] == 0
        for mode, expected_prior, expected_leaf in (
            ("prior-only", True, False), ("value-only", False, True),
        ):
            guided = choose({"aiMode": "mcts-nn-ai", "modelId": "fixture", "guidanceMode": mode}, 200)
            assert bool(guided["priorNodesRequested"]) == expected_prior
            assert bool(guided["leafEvaluationStates"]) == expected_leaf
            assert guided["evaluationFailures"] == 0
        sections = state.split("|")
        sections[3] = "+d"
        sections[7] = "/".join(["00000", "30030", *(["00000"] * (seats - 2))])
        sections[11] = "2-0_0"
        discard = choose({"state": "|".join(sections)}, 200)
        assert discard["actionName"] == "DiscardResource" and discard["arg1"] in (1, 4)

        with urlopen(diagnostics, timeout=2) as response:
            initial = json.load(response)["prior"]["batches"]
        connection = HTTPConnection(action_url.removeprefix("http://"), timeout=2)
        try:
            connection.request("POST", "/choose-action", payload({
                "aiMode": "mcts-nn-ai", "modelId": "fixture",
                "searchTimeMs": 5000, "maxSimulations": 10000,
            }), headers={"Content-Type": "application/json"})
            for _ in range(100):
                with urlopen(diagnostics, timeout=2) as response:
                    if json.load(response)["prior"]["batches"] > initial:
                        break
                time.sleep(0.01)
            else:
                raise AssertionError("abandoned action search did not start inference")
            assert connection.sock is not None
            connection.sock.shutdown(socket.SHUT_RDWR)
        finally:
            connection.close()

        for _ in range(250):
            with urlopen(action_url + "/diagnostics", timeout=2) as response:
                action_metrics = json.load(response)
            with urlopen(diagnostics, timeout=2) as response:
                queues = json.load(response)["queues"]
            if (action_metrics["cancelledSearches"] == 1 and action_metrics["activeSearches"] == 0
                and action_metrics["priorOutstanding"] == action_metrics["leafOutstanding"] == 0
                and queues["prior_pending"] == queues["leaf_pending"] == 0):
                break
            time.sleep(0.01)
        else:
            raise AssertionError(f"disconnect failed to drain: {action_metrics}, {queues}")
    finally:
        server.terminate()
        server.wait(timeout=10)


def check_wire_record(record: dict, tokenizer: StateTokenizer) -> None:
    boards = [record["board"]["serialized"], *record["board"]["permutations"]]
    for state in record["states"]:
        variants = [state["serializedState"], *state["permutations"]]
        actor = state["playerTurn"]
        for board, variant in zip(boards, variants, strict=True):
            serialized = board + "|" + variant
            assert tokenizer.acting_player(serialized) == actor
            canonical = tokenizer.canonicalize(serialized)
            assert tokenizer.acting_player(canonical) == 1
        for action in state["actions"]:
            action_names = [action["action"], *action["permutations"]]
            wire_indices = [action["policyIndex"], *action["permutationPolicyIndices"]]
            python_indices = [
                tokenizer.validate_stage_policy_index(
                    state["stage"], tokenizer.action_policy_index(name, actor)
                ) for name in action_names
            ]
            assert len(action_names) == len(boards)
            assert python_indices == wire_indices, (state["stage"], action["action"])
            if action["action"] == "Roll":
                assert [item["weight"] for item in action["outcomes"]] == [
                    1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1,
                ]


def smoke(directory: Path, preset: str) -> None:
    game = CONFIGS_BY_NAME[preset]
    data = directory / "data"
    allocation = reserve_games(directory / "allocation.sqlite3", 42, "training", 0, "smoke", 8)
    config = directory / "simulate.json"
    simulation = {
        "players": game.player_count,
        "mapConfig": game.map_name,
        "games": 1,
        "export": str(data),
        "exportFormat": "json",
        "maxSimulations": 4,
        "maxRolloutDepth": 4,
        "searchTimeMs": 60_000,
        "parallelism": 1,
        "verbosity": "quiet",
        "allocation": allocation,
    }
    simulate = [*CLI, "simulate", "--config", str(config)]
    if preset == "mini_2p":
        config.write_text(json.dumps(simulation | {"games": 2}))
        first = data / f"{allocation[0]['gameId']}.json"
        interrupt_after_commit(simulate, first, directory / "interrupted-simulate.log")
        assert len(list(data.glob("*.json"))) == 1
    else:
        config.write_text(json.dumps(simulation))
        run(simulate)
    original = next(data.glob("*.json"))
    digest = hashlib.sha256(original.read_bytes()).hexdigest()
    config.write_text(json.dumps(simulation | {"games": 2, "parallelism": 2}))
    run(simulate)
    assert len(list(data.glob("*.json"))) == 2
    assert hashlib.sha256(original.read_bytes()).hexdigest() == digest

    checkpoint = directory / "model.pt"
    args = ["--game-config", preset, "--model-config", "small"]
    training = [
        sys.executable, "-m", "gimbur_nn.train", *args,
        "--epochs", "1", "--batch-size", "16", "--val-split", "0",
    ]
    bad_game = directory / "bad.json"
    bad_game.write_text(json.dumps(json.loads(original.read_text()) | {"version": 999}))
    run([*training, "--data", str(bad_game), "--out", str(checkpoint)],
        failure="unsupported game export schema")
    assert not checkpoint.exists()
    # Use a single bounded batch of real exported decisions at every board size.
    # Resumption above still operates on the untouched full game records.
    batch_data = directory / "training-batch"
    batch_data.mkdir()
    for entry in data.glob("*.json"):
        record = json.loads(entry.read_text())
        check_wire_record(record, StateTokenizer(game))
        states_per_game = 8 // (1 + len(record["board"]["permutations"]))
        record["states"] = record["states"][:states_per_game]
        (batch_data / entry.name).write_text(json.dumps(record))
    checkpoint_dir = directory / "epochs"
    train_batch = [*training, "--data", str(batch_data)]
    if preset == "mini_2p":
        # The epoch boundary must restore optimizer, dropout and loader state together.
        import torch

        resumed = directory / "resumed.pt"
        uninterrupted = directory / "uninterrupted.pt"
        interrupt_after_commit(
            [*train_batch, "--epochs", "2", "--out", str(checkpoint),
             "--checkpoint-dir", str(checkpoint_dir)],
            checkpoint_dir / "epoch_1.pt", directory / "interrupted-train.log",
        )
        assert not (checkpoint_dir / "epoch_2.pt").exists()
        run([*train_batch, "--epochs", "2", "--out", str(resumed), "--resume", str(checkpoint_dir)])
        run([*train_batch, "--epochs", "2", "--out", str(uninterrupted)])
        resumed_weights = torch.load(resumed, map_location="cpu", weights_only=True)["model_state_dict"]
        uninterrupted_weights = torch.load(
            uninterrupted, map_location="cpu", weights_only=True
        )["model_state_dict"]
        assert resumed_weights.keys() == uninterrupted_weights.keys()
        assert all(torch.equal(tensor, uninterrupted_weights[name])
                   for name, tensor in resumed_weights.items())
        changed = directory / "changed-input.json"
        old = json.loads(next(batch_data.glob("*.json")).read_text())
        old["seed"] += 1
        changed.write_text(json.dumps(old))
        rejected = directory / "rejected-resume.pt"
        run([
            *training, "--data", str(changed), "--epochs", "2", "--out", str(rejected),
            "--resume", str(checkpoint_dir),
        ], failure="epoch checkpoint training inputs or settings have changed")
        assert not rejected.exists()
    else:
        run([*train_batch, "--out", str(checkpoint), "--checkpoint-dir", str(checkpoint_dir)])

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    result = directory / "benchmark.json"
    bench = [
        *CLI, "benchmark", "--games", "2", "--map-config", game.map_name,
        "--ai", "nn", *(["greedy"] * (game.player_count - 1)),
        "--seed", "7919", "--parallelism", "1", "--nn-url", endpoint, "--output", str(result),
        "--verbosity", "quiet",
    ]
    server = subprocess.Popen(
        [sys.executable, "-m", "gimbur_nn.serve", *args, "--model", str(checkpoint),
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=PROJECT, env=ENV,
    )
    try:
        identity = wait_for_json(server, endpoint + "/metadata")
        assert identity["rules_id"] == RULES_ID
        assert identity["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        other_map = "small" if game.map_name == "mini" else "mini"
        mismatch_export = directory / "incompatible.jsonl"
        run([
            *CLI, "simulate", "--games", "1", "--players", "2", "--map-config", other_map,
            "--prior", "--nn-url", endpoint, "--export", str(mismatch_export),
        ], failure="Inference metadata 'game_config'")
        assert not mismatch_export.exists()
        run(bench)
        observed = json.loads(result.read_text())
        assert observed["totalGames"] == 2
        assert observed["invalidGames"] == 0
        assert all(game["nnRequests"] > 0 for game in observed["games"])
        recorded = json.loads(original.read_text())
        serialized = recorded["board"]["serialized"] + "|" + recorded["states"][0]["serializedState"]
        check_action_admission(serialized, endpoint, game.map_name, game.player_count)
    finally:
        server.terminate()
        server.wait(timeout=10)

    result.unlink()
    run(bench, failure="not reachable")
    assert not result.exists()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="mini_2p")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="gimbur-cpu-smoke-") as temporary:
        smoke(Path(temporary), args.preset)
    print(f"{args.preset} CPU smoke passed: resume, schema rejection, reload, arena and outage.")
