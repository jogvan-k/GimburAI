"""Matched arena schedules and board-level confirmatory statistics."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from itertools import permutations

from .allocation import GameAllocation


class MatchedGame(GameAllocation):
    boardId: str


@dataclass(frozen=True)
class ArenaLineup:
    name: str
    # Roster indices excluding candidate (0) and, for multiplayer, reference (1).
    opponents: tuple[int, ...]
    minimum_gain: float


@dataclass(frozen=True)
class ArenaSchedule:
    allocation: list[MatchedGame]
    seats: list[list[int]]
    # A comparison has one indexed focal-seat list per matched board.
    comparisons: dict[str, list[list[tuple[int, int | None, int]]]]


def plan_arena(
    boards: list[GameAllocation], lineups: list[ArenaLineup], seat_count: int
) -> ArenaSchedule:
    """Expand reserved boards into complete seat swaps or paired focal-seat blocks."""
    if seat_count not in (2, 3, 4) or not boards or not lineups:
        raise ValueError("arena needs boards and lineups for two to four seats")
    if len({lineup.name for lineup in lineups}) != len(lineups):
        raise ValueError("arena comparison names must be unique")
    allocation: list[MatchedGame] = []
    seats: list[list[int]] = []
    comparisons: dict[str, list[list[tuple[int, int | None, int]]]] = {
        lineup.name: [] for lineup in lineups
    }
    orders: dict[str, list[tuple[int, ...]]] = {}
    for lineup in lineups:
        if (len(set(lineup.opponents)) != seat_count - 1
            or len(lineup.opponents) != seat_count - 1
            or min(lineup.opponents) < (1 if seat_count == 2 else 2)):
            raise ValueError(f"invalid opponents for {lineup.name}")
        orders[lineup.name] = list(permutations(lineup.opponents))

    def add_game(board: GameAllocation, slot: int, lineup: list[int]) -> int:
        index = len(allocation)
        allocation.append(MatchedGame(
            **(board | {"attempt": index + 1, "gameId": f"{board['gameId']}-{slot}"}),
            boardId=board["gameId"],
        ))
        seats.append(lineup)
        return index

    for board_index, board in enumerate(boards):
        slot = 0
        for lineup in lineups:
            order = orders[lineup.name][board_index % len(orders[lineup.name])]
            block = []
            for focal in range(seat_count):
                candidate = list(order)
                candidate.insert(focal, 0)
                a = add_game(board, slot, candidate)
                slot += 1
                b = None
                if seat_count > 2:
                    reference = candidate.copy()
                    reference[focal] = 1
                    b = add_game(board, slot, reference)
                    slot += 1
                block.append((a, b, focal))
            comparisons[lineup.name].append(block)
    return ArenaSchedule(allocation, seats, comparisons)


def score_arena(
    schedule: ArenaSchedule,
    lineups: list[ArenaLineup],
    labels: list[str],
    result: dict,
    *,
    seed: int,
    resamples: int = 10_000,
    comparison_count: int | None = None,
) -> dict:
    """Verify all game identities before resampling complete board blocks."""
    rows = result.get("games", [])
    by_id = {(row.get("allocation") or {}).get("gameId"): row for row in rows}
    if len(rows) != len(schedule.allocation) or len(by_id) != len(rows):
        raise ValueError("arena result has missing, duplicate, or extra games")
    winners: list[int] = []
    families: dict[str, str] = {}
    seat_count = len(schedule.seats[0])
    for allocated, seats in zip(schedule.allocation, schedule.seats, strict=True):
        row = by_id.get(allocated["gameId"], {})
        if (row.get("allocation") != allocated or row.get("seed") != allocated["setupSeed"]
            or row.get("seatLabels") != [labels[index] for index in seats]):
            raise ValueError(f"arena result does not match {allocated['gameId']}")
        kind = (row.get("outcome") or {}).get("kind")
        winner = row.get("winnerSeat")
        if (kind not in ("win", "draw") or row.get("evaluationFailures", 0)
            or type(winner) is not int or not 0 <= winner <= seat_count
            or (winner == 0) != (kind == "draw")):
            raise ValueError(f"invalid arena outcome for {allocated['gameId']}")
        family = row.get("setupFamily")
        if not family or families.setdefault(allocated["boardId"], family) != family:
            raise ValueError(f"matched games have inconsistent setups for {allocated['boardId']}")
        winners.append(winner)

    def focal_score(game: int, focal: int) -> float:
        return float(winners[game] == focal + 1) if winners[game] else 1 / seat_count

    differences = []
    seat_differences = []
    for lineup in lineups:
        block_differences = []
        for block in schedule.comparisons[lineup.name]:
            block_differences.append([
                focal_score(a, focal) - (0.5 if b is None else focal_score(b, focal))
                for a, b, focal in block
            ])
        differences.append([sum(block) / seat_count for block in block_differences])
        seat_differences.append([sum(seat) / len(seat) for seat in zip(*block_differences)])

    board_count = len(differences[0])
    rng = random.Random(seed)
    estimates: list[list[float]] = [[] for _ in lineups]
    for _ in range(resamples):
        sample = rng.choices(range(board_count), k=board_count)
        for gains, sampled in zip(differences, estimates, strict=True):
            sampled.append(sum(gains[index] for index in sample) / board_count)

    comparisons = comparison_count if comparison_count is not None else len(lineups)
    if comparisons < len(lineups):
        raise ValueError("comparison count cannot exclude declared lineups")
    alpha = 0.05 / comparisons
    summaries = {}
    for lineup, gains, sampled, seats in zip(lineups, differences, estimates, seat_differences):
        gain = math.fsum(gains) / board_count
        lower = sorted(sampled)[max(0, math.ceil(alpha * resamples) - 1)]
        seat_regression = any(score < -0.05 for score in seats)
        summaries[lineup.name] = {
            "gain": gain,
            "lowerBound": lower,
            "minimumGain": lineup.minimum_gain,
            "seatGains": seats,
            "seatRegression": seat_regression,
            "passed": gain >= lineup.minimum_gain and lower > 0 and not seat_regression,
        }
    return {
        "passed": all(item["passed"] for item in summaries.values()),
        "boards": board_count,
        "games": len(winners),
        "draws": winners.count(0),
        "searchVisits": sum(row.get("searchVisits", 0) for row in rows),
        "bootstrapResamples": resamples,
        "perComparisonAlpha": alpha,
        "comparisons": summaries,
    }
