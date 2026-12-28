from __future__ import annotations

import pytest

from gimbur_nn.allocation import reserve_games
from gimbur_nn.arena import ArenaLineup, plan_arena, score_arena


@pytest.mark.parametrize("seats", [2, 3, 4])
def test_matched_arena_balances_focal_seats_and_verifies_games(tmp_path, seats) -> None:
    boards = reserve_games(tmp_path / "arena.sqlite3", 42, "confirmatory-arena", 1, "test", 6)
    opponents = (1,) if seats == 2 else tuple(range(2, seats + 1))
    lineup = ArenaLineup("incumbent", opponents, 0.02)
    labels = [f"competitor-{index}" for index in range(max(opponents) + 1)]
    schedule = plan_arena(boards, [lineup], seats)
    assert schedule == plan_arena(boards, [lineup], seats)
    expected = 12 if seats == 2 else 6 * 2 * seats
    assert len(schedule.allocation) == expected
    assert len({game["gameId"] for game in schedule.allocation}) == expected
    assert len({game["setupSeed"] for game in schedule.allocation}) == 6
    for block in schedule.comparisons["incumbent"]:
        assert [focal for _, _, focal in block] == list(range(seats))
        for candidate, reference, focal in block:
            assert schedule.seats[candidate][focal] == 0
            if reference is not None:
                assert schedule.seats[reference][focal] == 1
                assert schedule.seats[candidate][:focal] == schedule.seats[reference][:focal]
                assert (
                    schedule.seats[candidate][focal + 1:] == schedule.seats[reference][focal + 1:]
                )

    results = {"games": [
        {
            "allocation": game,
            "seed": game["setupSeed"],
            "seatLabels": [labels[index] for index in lineup],
            "winnerSeat": 1 + lineup.index(0) if 0 in lineup else 1 + lineup.index(opponents[0]),
            "setupFamily": game["boardId"],
            "outcome": {"kind": "win"},
        }
        for game, lineup in zip(schedule.allocation, schedule.seats, strict=True)
    ]}
    report = score_arena(schedule, [lineup], labels, results, seed=42, resamples=100)
    assert report["passed"]
    assert report["comparisons"]["incumbent"]["gain"] == (0.5 if seats == 2 else 1)
    assert report["comparisons"]["incumbent"]["lowerBound"] > 0
    results["games"][0]["evaluationFailures"] = 1
    with pytest.raises(ValueError, match="invalid arena outcome"):
        score_arena(schedule, [lineup], labels, results, seed=42, resamples=100)

    results["games"][0].pop("evaluationFailures")
    for row in results["games"]:
        row["outcome"] = {"kind": "draw"}
        row["winnerSeat"] = 0
    report = score_arena(schedule, [lineup], labels, results, seed=42, resamples=100)
    assert not report["passed"]
    assert report["comparisons"]["incumbent"]["gain"] == 0
    results["games"].pop()
    with pytest.raises(ValueError, match="missing, duplicate, or extra"):
        score_arena(schedule, [lineup], labels, results, seed=42, resamples=100)
