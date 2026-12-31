"""
Data loader for training on JSONL files exported by ``gimbur simulate --export``.

Each JSONL line represents one game.  The loader expands each state entry
into ``(1 + n_permutations) * n_players`` training samples by combining
board symmetry permutations with player rotation.

Each sample is a ``(token_ids, player_value_target)`` pair where:

- ``token_ids`` is the tokenized compact state rotated so the target
  player occupies the player-1 slot.
- ``player_value_target`` blends normalized MCTS wins with the final winner,
  then rotates consistently with the serialized player identities.

The train/val/test split is performed at the **game** level so that all
samples derived from a single game belong to exactly one split.

Usage::

    from gimbur_nn.data_loader import load_games, split_games, SimulationDataset

    games = load_games("exports/")
    train_games, val_games, test_games = split_games(games, val=0.1, test=0.1)
    train_ds = SimulationDataset(train_games, game_cfg)
    loader = torch.utils.data.DataLoader(train_ds, batch_size=64, shuffle=True)
"""

from __future__ import annotations

import json
import math
import random
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch.utils.data import Dataset

from .state_tokenizer import StateTokenizer

if TYPE_CHECKING:
    from .game_config import GameConfig

_STRIP = str.maketrans("", "", "|/")

SampleGroup = tuple[int, str, int]


@dataclass
class SampleCounts:
    games_before: Counter[SampleGroup] = field(default_factory=Counter)
    states_before: Counter[SampleGroup] = field(default_factory=Counter)
    games_after: Counter[SampleGroup] = field(default_factory=Counter)
    samples_after: Counter[SampleGroup] = field(default_factory=Counter)

    def report(self) -> list[dict]:
        return [
            {
                "generation": key[0], "stage": key[1], "seat": key[2],
                "gamesBefore": self.games_before[key], "statesBefore": self.states_before[key],
                "gamesAfter": self.games_after[key], "samplesAfter": self.samples_after[key],
            }
            for key in sorted(self.states_before)
        ]


def _compact(human_readable: str) -> str:
    """Strip ``|`` and ``/`` separators to produce the compact form."""
    return human_readable.translate(_STRIP)


def _normalize_wins(wins: list[float], player_count: int) -> torch.Tensor | None:
    """Normalize valid MCTS wins to a player distribution."""
    if len(wins) != player_count:
        return None
    target = torch.tensor(wins, dtype=torch.float64)
    if target.shape != (player_count,) or not torch.isfinite(target).all() or (target < 0).any():
        raise ValueError("MCTS wins must be finite nonnegative counts in absolute seat order")
    total = target.sum()
    if not torch.isfinite(total):
        raise ValueError("MCTS wins sum must be finite")
    if total <= 0:
        return None
    return (target / total).float()


def _value_distribution(values: list[float], player_count: int) -> torch.Tensor:
    target = torch.tensor(values, dtype=torch.float64)
    if target.shape != (player_count,) or not torch.isfinite(target).all():
        raise ValueError("value distribution must have one finite entry per seat")
    if (target < 0).any() or (target > 1).any() or abs(target.sum().item() - 1.0) > 1e-6:
        raise ValueError("value distribution entries must be in [0, 1] and sum to one")
    return target.float()


def _value_target(
    wins: list[float],
    winner: object,
    player_count: int,
    mcts_value_weight: float,
    *,
    terminal_target: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Blend MCTS evidence and a valid 1-based terminal winner."""
    if not 0.0 <= mcts_value_weight <= 1.0:
        raise ValueError("mcts_value_weight must be between 0 and 1")

    mcts_target = _normalize_wins(wins, player_count)
    if terminal_target is None and type(winner) is int and 1 <= winner <= player_count:
        terminal_target = torch.zeros(player_count, dtype=torch.float32)
        terminal_target[winner - 1] = 1.0

    if mcts_target is None:
        return terminal_target
    if terminal_target is None:
        return mcts_target
    return mcts_value_weight * mcts_target + (1.0 - mcts_value_weight) * terminal_target


def rotate_player_target(target: torch.Tensor, player_turn: int) -> torch.Tensor:
    """Rotate an original-player target so the acting player's slot is first."""
    if not 1 <= player_turn <= target.numel():
        raise ValueError("playerTurn must identify a target player slot")
    return torch.roll(target, shifts=-(player_turn - 1))


def _scheduled_mcts_value_weight(
    turn_number: int,
    total_turns: int,
    start: float,
    end: float,
) -> float:
    """Linearly interpolate the MCTS blend by turn / exported total turns."""
    if not 0.0 <= start <= 1.0 or not 0.0 <= end <= 1.0:
        raise ValueError("MCTS value weights must be between 0 and 1")
    progress = min(max(turn_number / max(1, total_turns), 0.0), 1.0)
    return start + (end - start) * progress


def _select_state_entries(
    games: list[dict],
    statistic: str,
    upper_percentage: float,
) -> list[list[dict]]:
    """Select full-game roots using dataset-level total-VP bucket caps."""
    if statistic not in ("median", "average"):
        raise ValueError("victory_point_sampling_statistic must be 'median' or 'average'")
    if upper_percentage < 0:
        raise ValueError("victory_point_sampling_upper_percentage must be non-negative")

    buckets: dict[int, list[tuple[int, int]]] = {}
    mandatory: set[tuple[int, int]] = set()
    for game_index, game in enumerate(games):
        states = game["states"]
        # Adaptive VP sampling requires authoritative score metadata. Older
        # exports without scores are excluded from current full-state replay.
        if any(not (state.get("scores") or []) for state in states):
            continue
        if states:
            mandatory.add((game_index, len(states) - 1))
        post_placement_index = next(
            (
                state_index
                for state_index, state in enumerate(states)
                if state["turnNumber"] == 1 and state["stage"] == "r"
            ),
            None,
        )
        if post_placement_index is not None:
            mandatory.add((game_index, post_placement_index))

        for state_index, state in enumerate(states):
            scores = state["scores"]
            total_victory_points = math.floor(sum(float(score) for score in scores))
            buckets.setdefault(total_victory_points, []).append((game_index, state_index))

    if not buckets:
        return [[] for _ in games]

    bucket_sizes = [len(identities) for identities in buckets.values()]
    reference = (
        statistics.median(bucket_sizes) if statistic == "median" else statistics.fmean(bucket_sizes)
    )
    cap = math.ceil(reference * (1 + upper_percentage))
    dataset_seed = ":".join(str(game.get("seed", "")) for game in games)
    selected: set[tuple[int, int]] = set()
    for total_victory_points, identities in buckets.items():
        if len(identities) <= cap:
            selected.update(identities)
            continue

        required = mandatory.intersection(identities)
        selected.update(required)
        available = max(0, cap - len(required))
        candidates = [identity for identity in identities if identity not in required]
        rng = random.Random(f"{dataset_seed}:{total_victory_points}")
        selected.update(rng.sample(candidates, min(available, len(candidates))))

    return [
        [
            state
            for state_index, state in enumerate(game["states"])
            if (game_index, state_index) in selected
        ]
        for game_index, game in enumerate(games)
    ]


# ── Loading games ────────────────────────────────────────────────────


def load_games(path: str | Path | list[str | Path]) -> list[dict]:
    """Load game records from a JSONL file, JSON file, or a directory.

    Supported inputs:

    - A single ``.jsonl`` file — each line is one game JSON object.
    - A single ``.json`` file — the file contains one game JSON object.
    - A directory containing ``.jsonl`` and/or ``.json`` files.

    Args:
        path: A ``.jsonl`` file, a ``.json`` file, or a directory
            containing one or more of either.

    Returns:
        A list of parsed game dicts.
    """
    if isinstance(path, list):
        return [game for item in path for game in load_games(item)]

    p = Path(path)
    if p.is_dir():
        jsonl_files = sorted(p.glob("*.jsonl"))
        json_files = sorted(p.glob("*.json"))
    elif p.suffix == ".json":
        jsonl_files = []
        json_files = [p]
    else:
        # Assume JSONL (covers .jsonl and any other extension).
        jsonl_files = [p]
        json_files = []

    games: list[dict] = []

    def add_game(game: object, source: Path) -> None:
        if not isinstance(game, dict):
            raise ValueError(f"expected a game object in {source}")
        version = game.get("version", 1)
        if type(version) is not int or version != 1:
            raise ValueError(f"unsupported game export schema {version!r} in {source}")
        games.append(game)

    # Load JSONL files (one game per line).
    for f in jsonl_files:
        with f.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                add_game(json.loads(line), f)

    # Load per-game JSON files (one game per file).
    for f in json_files:
        with f.open() as fh:
            add_game(json.load(fh), f)

    if p.is_dir() and games and all("acceptedIndex" in game for game in games):
        # A gen-0 milestone is a prefix of the accepted games, regardless of
        # dispatch order or when earlier, interrupted attempts finish.
        games.sort(key=lambda game: game["acceptedIndex"])
    return games


# ── Splitting ────────────────────────────────────────────────────────


def split_games(
    games: list[dict],
    *,
    val: float = 0.1,
    test: float = 0.0,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split games into train / val / test sets.

    The split is performed at the **game** level so samples from the
    same game never leak across sets.

    Args:
        games: Full list of game dicts.
        val: Fraction of games for validation (0 to skip).
        test: Fraction of games for test (0 to skip).
        seed: Random seed for reproducibility.

    Returns:
        ``(train_games, val_games, test_games)`` — three disjoint lists.
    """
    if val < 0 or test < 0 or val + test > 1.0:
        msg = f"val ({val}) + test ({test}) must be in [0, 1]"
        raise ValueError(msg)

    n = len(games)
    indices = list(range(n))
    random.Random(seed).shuffle(indices)

    n_test = int(n * test)
    n_val = int(n * val)

    test_idx = indices[:n_test]
    val_idx = indices[n_test : n_test + n_val]
    train_idx = indices[n_test + n_val :]

    return (
        [games[i] for i in train_idx],
        [games[i] for i in val_idx],
        [games[i] for i in test_idx],
    )


# ── Sample expansion ────────────────────────────────────────────────


def expand_games(
    games: list[dict],
    cfg: GameConfig,
    *,
    tokenizer: StateTokenizer | None = None,
    mcts_value_weight_start: float = 0.9,
    mcts_value_weight_end: float = 0.1,
    victory_point_sampling_statistic: str = "median",
    victory_point_sampling_upper_percentage: float = 0.10,
    counts: SampleCounts | None = None,
    terminal_values_only: bool = False,
    terminal_labels: list[torch.Tensor] | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Expand games into acting-player-canonical policy/value samples.

    Each game's states are expanded via symmetry permutations and player
    rotation.

    Args:
        games: List of parsed game dicts.
        cfg: Game configuration matching the exported data.
    Returns:
        ``(token_ids, value_target, policy_target, legal_mask)`` tuples.
    """
    if tokenizer is None:
        tokenizer = StateTokenizer(cfg)
    samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    n_players = cfg.player_count
    selected_entries = _select_state_entries(
        games,
        victory_point_sampling_statistic,
        victory_point_sampling_upper_percentage,
    )
    for game, state_entries in zip(games, selected_entries, strict=True):
        generation = (game.get("allocation") or {}).get("generation", -1)
        sampled: Counter[SampleGroup] = Counter()
        if counts is not None:
            original = Counter(
                (generation, state["stage"], state["playerTurn"]) for state in game["states"]
            )
            counts.states_before.update(original)
            counts.games_before.update(original.keys())
        _process_game(
            game,
            cfg,
            n_players,
            samples,
            tokenizer,
            mcts_value_weight_start,
            mcts_value_weight_end,
            state_entries,
            generation,
            sampled if counts is not None else None,
            terminal_values_only,
            terminal_labels,
        )
        if counts is not None:
            counts.samples_after.update(sampled)
            counts.games_after.update(sampled.keys())
    return samples


def _process_game(
    game: dict,
    cfg: GameConfig,
    n_players: int,
    samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    tokenizer: StateTokenizer,
    mcts_value_weight_start: float,
    mcts_value_weight_end: float,
    state_entries: list[dict],
    generation: int,
    sampled: Counter[SampleGroup] | None,
    terminal_values_only: bool,
    terminal_labels: list[torch.Tensor] | None,
) -> None:
    """Expand one game record into training samples."""
    board_serialized: str = game["board"]["serialized"]
    board_permutations: list[str] = game["board"]["permutations"]
    winner = game.get("winner")
    outcome = game.get("outcome")
    terminal_target = None
    if outcome is not None:
        kind = outcome["kind"]
        if kind == "invalid":
            raise ValueError("invalid game cannot supply training targets")
        if kind in {"win", "draw"}:
            terminal_target = _value_distribution(outcome["utilities"], n_players)
            if kind == "win" and (type(winner) is not int or not 1 <= winner <= n_players
                                  or terminal_target[winner - 1].item() != 1.0):
                raise ValueError("terminal utilities disagree with the declared winner")
            if kind == "draw" and winner != 0:
                raise ValueError("draw cannot declare a winner")
        elif kind != "timeout" or winner != 0 or outcome.get("utilities") is not None:
            raise ValueError("invalid game outcome metadata")

    final_target = _value_target([], winner, n_players, 0.0, terminal_target=terminal_target)
    final_by_seat = None
    if terminal_labels is not None:
        final_by_seat = [
            rotate_player_target(final_target, seat)
            if final_target is not None else torch.full((n_players,), float("nan"))
            for seat in range(1, n_players + 1)
        ]

    for state_entry in state_entries:
        exact_value = state_entry.get("valueTarget")
        wins: list[float] = state_entry.get("wins") or []
        if wins and len(wins) != n_players:
            raise ValueError("MCTS wins must have one entry per seat")
        state_serialized: str = state_entry["serializedState"]
        state_permutations: list[str] = state_entry["permutations"]

        # Identity combo + one combo per symmetry permutation.
        board_variants = [board_serialized, *board_permutations]
        state_variants = [state_serialized, *state_permutations]
        if len(board_variants) != len(state_variants):
            raise ValueError("board and decision state have different symmetry counts")

        if exact_value is not None:
            target = _value_distribution(exact_value, n_players)
        elif terminal_values_only:
            target = final_target
        else:
            weight = _scheduled_mcts_value_weight(
                state_entry["turnNumber"],
                game.get("turns", 0),
                mcts_value_weight_start,
                mcts_value_weight_end,
            )
            target = _value_target(wins, winner, n_players, weight, terminal_target=terminal_target)
        if target is None:
            continue
        actions = state_entry.get("actions", [])
        visits = [action.get("visits", 0) for action in actions]
        if any(type(count) is not int or count < 0 for count in visits):
            raise ValueError("action visits must be nonnegative integers")
        total_visits = sum(visits)
        player_turn = int(state_entry["playerTurn"])
        rotated_target = rotate_player_target(target, player_turn)

        for variant_idx, (board_str, state_str) in enumerate(
            zip(board_variants, state_variants, strict=True)
        ):
            # Reconstruct full human-readable form, then compact.
            full_hr = board_str + "|" + state_str
            if tokenizer.acting_player(full_hr) != player_turn:
                raise ValueError("exported acting seat differs from its serialized state")
            compact = _compact(full_hr)
            rotated = tokenizer.rotate_player_state(compact, player_turn)
            token_ids = tokenizer.tokenize(rotated)
            policy = torch.zeros(tokenizer.policy_size, dtype=torch.float32)
            legal_indices: list[int] = []
            if total_visits:
                for action, visit_count in zip(actions, visits):
                    action_identifier = str(
                        action["action"]
                        if variant_idx == 0
                        else action["permutations"][variant_idx - 1]
                    )
                    policy_index = tokenizer.action_policy_index(action_identifier, player_turn)
                    wire_indices = action.get("permutationPolicyIndices")
                    wire_index = (
                        action.get("policyIndex") if variant_idx == 0
                        else wire_indices[variant_idx - 1] if wire_indices is not None else None
                    )
                    if wire_index is not None and wire_index != policy_index:
                        raise ValueError("exported policy index differs from the action identifier")
                    tokenizer.validate_stage_policy_index(state_entry["stage"], policy_index)
                    legal_indices.append(policy_index)
                    policy[policy_index] += visit_count / total_visits
            legal_mask = tokenizer.stage_legal_mask(state_entry["stage"], legal_indices)
            samples.append((token_ids, rotated_target, policy, legal_mask))
            if terminal_labels is not None and final_by_seat is not None:
                terminal_labels.append(final_by_seat[player_turn - 1])
        if sampled is not None:
            sampled[(generation, state_entry["stage"], player_turn)] += len(state_variants)


# ── Legacy convenience (used by tests) ───────────────────────────────


def load_samples(
    path: str | Path,
    cfg: GameConfig,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Load and expand all samples from a JSONL file.

    Convenience wrapper: ``load_games(path)`` → ``expand_games(…)``.
    """
    tok = StateTokenizer(cfg)
    return expand_games(load_games(path), cfg, tokenizer=tok)


# ── Dataset ──────────────────────────────────────────────────────────


def _balanced_build_trade_weights(masks: torch.Tensor, cfg: GameConfig) -> torch.Tensor:
    """Split choice-row policy weight equally between build/trade and other choices."""
    choices = masks.sum(dim=1) > 1
    offsets = cfg.policy_offsets
    build_trade = masks[:, offsets.buy_trade : offsets.play_dev_card].any(dim=1)
    build_trade_choices = choices & build_trade
    other_choices = choices & ~build_trade
    build_trade_count = int(build_trade_choices.sum())
    other_count = int(other_choices.sum())
    weights = torch.ones(len(masks))
    if build_trade_count and other_count:
        weight_per_group = (build_trade_count + other_count) / 2
        weights[build_trade_choices] = weight_per_group / build_trade_count
        weights[other_choices] = weight_per_group / other_count
    return weights


class SimulationDataset(Dataset[tuple[torch.Tensor, ...]]):
    """PyTorch dataset backed by a list of game records.

    Expands games into samples on construction and holds them in memory.
    Each item contains tokens, value and policy targets, and a legal mask.

    Args:
        games: List of parsed game dicts (from :func:`load_games`).
        cfg: Game configuration matching the exported data.
    """

    def __init__(
        self,
        games: list[dict],
        cfg: GameConfig,
        *,
        mcts_value_weight_start: float = 0.9,
        mcts_value_weight_end: float = 0.1,
        victory_point_sampling_statistic: str = "median",
        victory_point_sampling_upper_percentage: float = 0.10,
        terminal_values_only: bool = False,
        include_terminal_labels: bool = False,
        balance_build_trade: bool = False,
    ) -> None:
        tok = StateTokenizer(cfg)
        self.sample_counts = SampleCounts()
        self._terminal_labels: list[torch.Tensor] | None = [] if include_terminal_labels else None
        raw = expand_games(
            games,
            cfg,
            tokenizer=tok,
            mcts_value_weight_start=mcts_value_weight_start,
            mcts_value_weight_end=mcts_value_weight_end,
            victory_point_sampling_statistic=victory_point_sampling_statistic,
            victory_point_sampling_upper_percentage=victory_point_sampling_upper_percentage,
            counts=self.sample_counts,
            terminal_values_only=terminal_values_only,
            terminal_labels=self._terminal_labels,
        )
        self._tokens = [sample[0] for sample in raw]
        self._value_targets = [sample[1] for sample in raw]
        self._policy_targets = [sample[2] for sample in raw]
        self._legal_masks = [sample[3] for sample in raw]
        self._policy_weights = (
            _balanced_build_trade_weights(torch.stack(self._legal_masks), cfg)
            if balance_build_trade and self._legal_masks else None
        )

    def __len__(self) -> int:
        return len(self._tokens)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        sample = (
            self._tokens[idx],
            self._value_targets[idx],
            self._policy_targets[idx],
            self._legal_masks[idx],
        )
        if self._terminal_labels is not None:
            sample = (*sample, self._terminal_labels[idx])
        if self._policy_weights is not None:
            sample = (*sample, self._policy_weights[idx])
        return sample
