"""Artifact identity helpers for the controller and inference entry points."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .allocation import GameAllocation
from .game_config import RULES_ID


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def json_digest(value: Any) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(json.dumps(data, indent=2) + "\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def file_records(paths: Iterable[Path], directory: Path) -> list[dict[str, str]]:
    return [
        {"path": path.relative_to(directory).as_posix(), "sha256": sha256_file(path)}
        for path in sorted(paths)
    ]


def source_digest(project: Path) -> str:
    sources = (
        path
        for root in (project / "src", project / "python/gimbur_nn")
        for path in root.rglob("*")
        if path.suffix in {".cs", ".fs", ".csproj", ".fsproj", ".py"}
        and not {"bin", "obj", "__pycache__"}.intersection(path.relative_to(root).parts)
    )
    return json_digest(file_records(sources, project))


def verify_files(manifest_path: Path, directory: Path) -> dict | None:
    try:
        manifest = json.loads(manifest_path.read_text())
        if manifest["version"] != 1 or not manifest["files"]:
            return None
        root = directory.resolve()
        for record in manifest["files"]:
            path = (directory / record["path"]).resolve()
            if not path.is_relative_to(root) or sha256_file(path) != record["sha256"]:
                return None
        return manifest
    except (OSError, ValueError, KeyError, TypeError):
        return None


def inspect_simulation(
    directory: Path,
    allocation: list[GameAllocation],
    target_games: int,
    map_name: str,
    players: int,
) -> tuple[dict, set[str]]:
    """Verify identities and counts before a simulation can be reused."""
    expected = {game["gameId"]: game for game in allocation}
    accepted: dict[int, Path] = {}
    families: set[str] = set()
    states = 0
    for path in directory.glob("*.json"):
        game = json.loads(path.read_text())
        identity = expected.get(path.stem)
        if (
            identity is None or game.get("allocation") != identity
            or game.get("seed") != identity["setupSeed"] or game.get("version") != 1
            or game.get("rulesId") != RULES_ID
            or game.get("players") != players or game.get("map") != map_name
            or not isinstance(game.get("states"), list) or not game["states"]
            or not isinstance(game.get("setupFamily"), str) or not game.get("board")
        ):
            raise ValueError(f"invalid or unallocated simulation export: {path}")
        index = game.get("acceptedIndex")
        if type(index) is not int or index <= 0 or index in accepted:
            raise ValueError(f"invalid simulation acceptance sequence: {path}")
        accepted[index] = path
        if index <= target_games:
            families.add(game["setupFamily"])
            states += len(game["states"])
    if set(accepted) != set(range(1, len(accepted) + 1)) or len(accepted) < target_games:
        raise ValueError(
            f"expected {target_games} accepted simulation games; found {len(accepted)}"
        )
    rejected = sorted((directory / "discarded").glob("*.json"))
    accepted_ids = {path.stem for path in accepted.values()}
    for path in rejected:
        game = json.loads(path.read_text())
        identity = expected.get(path.stem)
        if identity is None or game.get("allocation") != identity or path.stem in accepted_ids:
            raise ValueError(f"invalid rejected simulation attempt: {path}")
    prefix = [accepted[index] for index in range(1, target_games + 1)]
    return {
        "version": 1,
        "rulesId": RULES_ID,
        "acceptedGames": target_games,
        "rejectedAttempts": len(rejected),
        "states": states,
        "files": file_records(prefix + rejected, directory),
        "allocationSha256": json_digest(allocation),
    }, families
