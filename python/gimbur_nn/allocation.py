"""Run-scoped allocation shared by the pipeline and the CLI runners."""

from __future__ import annotations

import secrets
import sqlite3
import uuid
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from typing import TypedDict

_SEED_SPACE = (1 << 31) - 1
_SPLITS = {"training", "validation", "development-arena", "confirmatory-arena"}


class GameAllocation(TypedDict):
    runId: str
    split: str
    generation: int
    scope: str
    attempt: int
    gameId: str
    setupSeed: int


def _setup_seed(position: int, seed: int) -> int:
    # A permutation of 31-bit seeds: xor-shifts and odd multipliers are bijective.
    # Exclude Int32.MaxValue, which aliases zero in the seeded .NET Random.
    value = position
    while True:
        value = (value + seed) & _SEED_SPACE
        value = ((value ^ (value >> 16)) * 0x45D9F3B) & _SEED_SPACE
        value = ((value ^ (value >> 16)) * 0x45D9F3B) & _SEED_SPACE
        value ^= value >> 16
        if value != _SEED_SPACE:
            return value


def reserve_games(
    ledger: Path,
    seed: int | None,
    split: str,
    generation: int,
    scope: str,
    count: int,
    *,
    include_previously_reserved: bool = False,
) -> list[GameAllocation]:
    """Persist and return the first ``count`` attempts in a logical workload."""
    if split not in _SPLITS or generation < 0 or not scope or not 0 < count <= _SEED_SPACE:
        raise ValueError("invalid game allocation request")
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(ledger, timeout=30)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            """CREATE TABLE IF NOT EXISTS run (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                id TEXT NOT NULL, seed INTEGER NOT NULL
            )"""
        )
        db.execute(
            """CREATE TABLE IF NOT EXISTS games (
                ordinal INTEGER PRIMARY KEY,
                split TEXT NOT NULL, generation INTEGER NOT NULL, scope TEXT NOT NULL,
                attempt INTEGER NOT NULL, seed INTEGER NOT NULL UNIQUE,
                UNIQUE (split, generation, scope, attempt)
            )"""
        )
        run = db.execute("SELECT id, seed FROM run WHERE singleton = 1").fetchone()
        if run is None:
            run = uuid.uuid4().hex, secrets.randbelow(_SEED_SPACE) if seed is None else seed
            db.execute("INSERT INTO run VALUES (1, ?, ?)", run)
        run_id, run_seed = run
        if seed is not None and run_seed != seed:
            raise ValueError("configured seed differs from the persisted allocation seed")

        key = (split, generation, scope)
        predicate = "split = ? AND generation = ? AND scope = ?"
        (allocated,) = db.execute(
            f"SELECT COUNT(*) FROM games WHERE {predicate}", key
        ).fetchone()
        if count > allocated:
            (start,) = db.execute("SELECT COALESCE(MAX(ordinal) + 1, 0) FROM games").fetchone()
            if start + count - allocated > _SEED_SPACE:
                raise ValueError("setup seed allocation exhausted")
            db.executemany(
                "INSERT INTO games VALUES (?, ?, ?, ?, ?, ?)",
                (
                    (ordinal, *key, attempt, _setup_seed(ordinal, run_seed))
                    for ordinal, attempt in enumerate(range(allocated + 1, count + 1), start)
                ),
            )
        return [
            GameAllocation(
                runId=run_id,
                split=split,
                generation=generation,
                scope=scope,
                attempt=attempt,
                gameId=f"{run_id}-{ordinal}",
                setupSeed=setup_seed,
            )
            for ordinal, attempt, setup_seed in db.execute(
                f"""SELECT ordinal, attempt, seed FROM games WHERE {predicate}
                    AND attempt <= ? ORDER BY attempt""",
                (*key, max(count, allocated) if include_previously_reserved else count),
            )
        ]


def register_setup_families(ledger: Path, split: str, families: Iterable[str]) -> None:
    """Persist setup ownership across windows; reject a cross-split collision atomically."""
    if split not in _SPLITS:
        raise ValueError("invalid setup family split")
    with closing(sqlite3.connect(ledger, timeout=30)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            """CREATE TABLE IF NOT EXISTS setup_families (
                family TEXT PRIMARY KEY, split TEXT NOT NULL
            )"""
        )
        for family in set(families):
            if len(family) != 64:
                raise ValueError(f"invalid setup family digest {family!r}")
            db.execute("INSERT OR IGNORE INTO setup_families VALUES (?, ?)", (family, split))
            (owner,) = db.execute(
                "SELECT split FROM setup_families WHERE family = ?", (family,)
            ).fetchone()
            if owner != split:
                raise ValueError(f"setup family {family} belongs to {owner}, not {split}")
