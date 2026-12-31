"""
Training loop for the complete Catan policy/value model.

Reads data exported by ``gimbur simulate --export``, expands states via
symmetry permutations and player rotation, and trains the model to predict
a per-player win distribution using soft-target cross entropy.

``--data`` may point to a single ``.jsonl`` file, a single ``.json``
file, **or** a directory containing any mix of ``.jsonl`` and ``.json``
files.  The pipeline's default export format writes one ``.json`` file
per game into a directory.

Usage::

    # Train a state model until val loss plateaus (default: patience=5)
    python -m gimbur_nn.train \
        --data exports/ \
        --game-config mini_2p \
        --model-config small \
        --out model.pt

    # Train from a JSON config file
    python -m gimbur_nn.train \
        --config train_config.json

    # Train with per-epoch checkpointing for recovery
    python -m gimbur_nn.train \
        --data exports/ \
        --game-config mini_2p \
        --model-config small \
        --out model.pt \
        --checkpoint-dir checkpoints/
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .artifacts import file_records, json_digest, write_json_atomic
from .data_loader import SimulationDataset, load_games, split_games
from .game_config import CONFIGS_BY_NAME, RULES_ID, GameConfig
from .loss_config import masked_soft_target_cross_entropy, soft_target_cross_entropy
from .training_metrics import EpochMetrics
from .transformer_model import (
    MODEL_CONFIGS_BY_NAME,
    GimburTransformer,
)

# ── Config file helpers ──────────────────────────────────────────────


def _strip_json_comments(text: str) -> str:
    """Remove single-line // comments from JSON text (outside strings)."""
    lines = []
    for line in text.splitlines():
        in_string = False
        escape = False
        for i, ch in enumerate(line):
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
            elif ch == "/" and not in_string and i + 1 < len(line) and line[i + 1] == "/":
                line = line[:i].rstrip()
                break
        lines.append(line)
    return "\n".join(lines)


def _to_snake(camel: str) -> str:
    """Convert camelCase to snake_case."""
    return re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", camel).lower()


def _load_config(path: Path) -> dict[str, object]:
    """Read a JSON config file (with // comment support) and return a dict.

    Keys are left in their original camelCase form.
    """
    text = _strip_json_comments(path.read_text())
    return json.loads(text)


# ── Config keys recognised in the JSON file (camelCase → snake_case) ─
_CONFIG_KEYS: dict[str, str] = {
    "data": "data",
    "gameConfig": "game_config",
    "modelConfig": "model_config",
    "out": "out",
    "resume": "resume",
    "epochs": "epochs",
    "patience": "patience",
    "batchSize": "batch_size",
    "seed": "seed",
    "lr": "lr",
    "valSplit": "val_split",
    "validationData": "validation_data",
    "testSplit": "test_split",
    "logInterval": "log_interval",
    "checkpointDir": "checkpoint_dir",
    "checkpointRetention": "checkpoint_retention",
    "completionManifest": "completion_manifest",
    "sourceSha256": "source_sha256",
    "maxGames": "max_games",
    "valueLossWeight": "value_loss_weight",
    "policyLossWeight": "policy_loss_weight",
    "policyRowWeighting": "policy_row_weighting",
    "mctsValueWeightStart": "mcts_value_weight_start",
    "mctsValueWeightEnd": "mcts_value_weight_end",
    "valueTargetMode": "value_target_mode",
    "victoryPointSamplingStatistic": "victory_point_sampling_statistic",
    "victoryPointSamplingUpperPercentage": "victory_point_sampling_upper_percentage",
}

# Attributes whose CLI type is Path.
_PATH_ATTRS = {"out", "resume", "checkpoint_dir", "validation_data", "completion_manifest"}


def _apply_config(args: argparse.Namespace, config: dict[str, object]) -> None:
    """Set *args* attributes from *config* without overriding explicit CLI values.

    Only keys listed in ``_CONFIG_KEYS`` are considered.  Values that
    were **not** provided on the command line (i.e. still at their
    parser default) are set from the config dict.

    Because ``argparse`` does not expose which values were explicitly
    provided, we compare against the parser defaults.  This means a CLI
    arg that happens to equal the default will **not** override a
    config-file value — but that is an acceptable trade-off since the
    user can always re-specify the value on the command line.
    """
    defaults = _ARG_DEFAULTS

    for json_key, attr in _CONFIG_KEYS.items():
        if json_key not in config:
            continue

        current = getattr(args, attr, None)
        default = defaults.get(attr)

        # If the CLI value differs from the default, the user explicitly
        # provided it — keep the CLI value.
        if current != default:
            continue

        value = config[json_key]
        if attr == "data" and isinstance(value, list):
            value = [Path(str(item)) for item in value]
        elif attr == "data" and value is not None:
            value = Path(str(value))
        elif attr in _PATH_ATTRS and value is not None:
            value = Path(str(value))
        setattr(args, attr, value)


# ── Argument parsing ─────────────────────────────────────────────────


def _build_dataset(
    games: list[dict], game_cfg, args: argparse.Namespace, *, balance_build_trade: bool = False,
) -> SimulationDataset:
    return SimulationDataset(
        games,
        game_cfg,
        mcts_value_weight_start=args.mcts_value_weight_start,
        mcts_value_weight_end=args.mcts_value_weight_end,
        victory_point_sampling_statistic=args.victory_point_sampling_statistic,
        victory_point_sampling_upper_percentage=args.victory_point_sampling_upper_percentage,
        terminal_values_only=args.value_target_mode == "terminal-only",
        include_terminal_labels=args.checkpoint_dir is not None,
        balance_build_trade=balance_build_trade,
    )


def _limit_games(games: list[dict], max_games: int | None) -> list[dict]:
    """Return exactly the configured number of games when a limit is set."""
    if max_games is None:
        return games
    if max_games <= 0:
        raise ValueError("maxGames must be positive")
    if len(games) < max_games:
        raise ValueError(
            f"requested exactly {max_games:,} games, but only {len(games):,} are available"
        )
    return games[:max_games]


def _load_training_games(
    data: str | Path | list[str | Path], max_games: int | None
) -> list[dict]:
    """Limit the newest input while retaining every configured replay generation."""
    if not isinstance(data, list):
        return _limit_games(load_games(data), max_games)
    if not data:
        return []
    selected: list[dict] = []
    for index, path in enumerate(data):
        games = load_games(path)
        if index == 0:
            selected.extend(_limit_games(games, max_games))
        elif max_games is None:
            selected.extend(games)
        else:
            selected.extend(games[:max_games])
    return selected


def _load_frozen_validation(training: list[dict], validation_path: Path) -> list[dict]:
    validation = load_games(validation_path)
    if not validation or any(
        (game.get("allocation") or {}).get("split") != "validation" for game in validation
    ):
        raise ValueError("frozen validation data must come from a validation allocation")
    training_families = {game.get("setupFamily") for game in training}
    validation_families = {game.get("setupFamily") for game in validation}
    if None in training_families | validation_families:
        raise ValueError("frozen validation requires canonical setup family IDs")
    if training_families & validation_families:
        raise ValueError("training and validation setup families overlap")
    return validation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GimburTransformer on simulation data.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to a JSON config file. CLI args override config values.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to a JSONL file, a JSON file, or a directory of JSONL/JSON files.",
    )
    parser.add_argument(
        "--game-config",
        type=str,
        default=None,
        choices=sorted(CONFIGS_BY_NAME),
        help="Game configuration preset.",
    )
    parser.add_argument("--validation-data", type=Path, help="Frozen validation game records.")
    parser.add_argument(
        "--model-config",
        type=str,
        default=None,
        choices=sorted(MODEL_CONFIGS_BY_NAME),
        help="Model size preset.",
    )
    parser.add_argument("--value-loss-weight", type=float, default=1.0)
    parser.add_argument("--policy-loss-weight", type=float, default=1.0)
    parser.add_argument(
        "--policy-row-weighting", choices=("uniform", "balanced-build-trade"), default="uniform",
        help="Optionally balance build/trade and other choice rows in the training policy loss.",
    )
    parser.add_argument("--mcts-value-weight-start", type=float, default=0.9)
    parser.add_argument("--mcts-value-weight-end", type=float, default=0.1)
    parser.add_argument("--value-target-mode", choices=("blend", "terminal-only"), default="blend")
    parser.add_argument(
        "--victory-point-sampling-statistic",
        choices=["median", "average"],
        default="median",
    )
    parser.add_argument("--victory-point-sampling-upper-percentage", type=float, default=0.10)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("model.pt"),
        help="Output checkpoint path (default: model.pt).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help=(
            "Resume training. A .pt file loads model weights only. "
            "A directory loads the last epoch checkpoint (model + optimizer state)."
        ),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory for per-epoch checkpoints and stats.jsonl.",
    )
    parser.add_argument(
        "--checkpoint-retention",
        type=int,
        default=2,
        help="Number of latest epoch checkpoints to retain (0 keeps all).",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=None,
        help="Use exactly the first N loaded games; fail if fewer are available.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=0,
        help="Max training epochs (0 = unlimited, stop only via patience).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Stop after N epochs with no val loss improvement (requires --val-split > 0).",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.1,
        help="Fraction of games to hold out for validation (0 to disable).",
    )
    parser.add_argument(
        "--test-split",
        type=float,
        default=0.0,
        help="Fraction of games to hold out for testing (0 to disable).",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=50,
        help="Print training loss every N batches (0 to disable).",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Seed model, data split and shuffling."
    )
    parser.set_defaults(completion_manifest=None, source_sha256=None)
    return parser.parse_args()


# Capture parser defaults for _apply_config.
_ARG_DEFAULTS: dict[str, object] = {
    "config": None,
    "data": None,
    "game_config": None,
    "model_config": None,
    "out": Path("model.pt"),
    "resume": None,
    "checkpoint_dir": None,
    "checkpoint_retention": 2,
    "max_games": None,
    "epochs": 0,
    "patience": 5,
    "batch_size": 64,
    "seed": 42,
    "lr": 1e-4,
    "val_split": 0.1,
    "validation_data": None,
    "test_split": 0.0,
    "log_interval": 50,
    "value_loss_weight": 1.0,
    "policy_loss_weight": 1.0,
    "policy_row_weighting": "uniform",
    "mcts_value_weight_start": 0.9,
    "mcts_value_weight_end": 0.1,
    "value_target_mode": "blend",
    "victory_point_sampling_statistic": "median",
    "victory_point_sampling_upper_percentage": 0.10,
}


# ── Checkpoint helpers ───────────────────────────────────────────────


def _find_latest_epoch_checkpoint(directory: Path) -> Path | None:
    """Return the ``epoch_N.pt`` file with the highest N, or ``None``."""
    best: tuple[int, Path] | None = None
    for p in directory.glob("epoch_*.pt"):
        stem = p.stem  # e.g. "epoch_12"
        parts = stem.split("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            n = int(parts[1])
            if best is None or n > best[0]:
                best = (n, p)
    return best[1] if best is not None else None


def _save_epoch_checkpoint(
    path: Path,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    best_val_loss: float,
    epochs_without_improvement: int,
    loader_rng: torch.Generator,
    device: torch.device,
    training_signature: str | None = None,
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "architecture": "catan_policy_value_v1",
            "checkpoint_version": 5,
            "rules_id": RULES_ID,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "epochs_without_improvement": epochs_without_improvement,
            "training_signature": training_signature,
            "rng_state": {
                "python": random.getstate(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                "loader": loader_rng.get_state(),
            },
        },
        temporary,
    )
    temporary.replace(path)


def _restore_rng_state(
    states: dict, loader_rng: torch.Generator, device: torch.device
) -> None:
    if (states["cuda"] is not None) != (device.type == "cuda"):
        raise ValueError("epoch checkpoint RNG state requires the same device type")
    random.setstate(states["python"])
    torch.set_rng_state(states["torch"].cpu())
    loader_rng.set_state(states["loader"].cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state(states["cuda"].cpu(), device)


def _prune_epoch_checkpoints(directory: Path, retention: int) -> None:
    if retention <= 0:
        return
    checkpoints = []
    for path in directory.glob("epoch_*.pt"):
        suffix = path.stem.removeprefix("epoch_")
        if suffix.isdigit():
            checkpoints.append((int(suffix), path))
    for _, path in sorted(checkpoints)[:-retention]:
        path.unlink()


def _save_final_model(
    path: Path,
    model: torch.nn.Module,
    args: argparse.Namespace,
) -> None:
    """Save the final/best model checkpoint with metadata.

    The on-disk format is a dict containing ``model_state_dict`` plus
    metadata fields that downstream consumers need to reconstruct the model.
    """
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "architecture": "catan_policy_value_v1",
            "checkpoint_version": 5,
            "rules_id": RULES_ID,
            "model_state_dict": model.state_dict(),
            "model_config": args.model_config,
            "game_config": args.game_config,
        },
        temporary,
    )
    temporary.replace(path)


def _load_model_state(path: Path, device: torch.device) -> dict:
    """Load a player-value checkpoint and reject incompatible architectures."""
    raw = torch.load(path, map_location=device, weights_only=False)
    if (
        not isinstance(raw, dict)
        or "model_state_dict" not in raw
        or raw.get("architecture") != "catan_policy_value_v1"
        or raw.get("checkpoint_version") != 5
    ):
        raise ValueError("incompatible checkpoint; expected architecture 'catan_policy_value_v1'")
    if raw.get("rules_id") != RULES_ID:
        raise ValueError(f"incompatible checkpoint rules; expected {RULES_ID}")
    return raw


def _validate_game_contract(games: list[dict], config: GameConfig) -> None:
    map_aliases = {"mini": {"mini", "m"}, "small": {"small", "sm"}, "standard": {"standard", "s"}}
    for game in games:
        if game.get("rulesId") != RULES_ID:
            raise ValueError(f"incompatible game rules; expected {RULES_ID}")
        map_name = game.get("map")
        if (game.get("players") != config.player_count or not isinstance(map_name, str)
            or map_name.lower() not in map_aliases[config.map_name]):
            raise ValueError(f"game map or seat count does not match {config.name}")


def _training_signature(args: argparse.Namespace, *partitions: list[dict]) -> str:
    # Audit the exact ordered games, even when a file is replaced without changing
    # its name. Epoch count and output/monitoring paths may change when resuming.
    runtime_keys = {
        "config", "data", "out", "resume", "checkpoint_dir", "checkpoint_retention",
        "max_games", "epochs", "log_interval", "validation_data",
    }
    parameters = {key: getattr(args, key) for key in _ARG_DEFAULTS if key not in runtime_keys}
    if parameters["policy_row_weighting"] == "uniform":
        # Preserve signatures of checkpoints made before this opt-in was added.
        del parameters["policy_row_weighting"]
    return json_digest({
        "parameters": parameters,
        "source": args.source_sha256,
        "torchVersion": str(torch.__version__),
        "partitions": [[json_digest(game) for game in partition] for partition in partitions],
    })


def _append_epoch_stats(
    stats_path: Path,
    epoch: int,
    train_loss: float,
    val_loss: float | None,
    train_value_loss: float,
    train_policy_loss: float,
    val_value_loss: float | None,
    val_policy_loss: float | None,
    is_best: bool,
    elapsed_s: float,
    metrics: dict | None = None,
) -> None:
    entry: dict[str, object] = {
        "epoch": epoch,
        "train_loss": round(train_loss, 6),
        "train_value_loss": round(train_value_loss, 6),
        "train_policy_loss": round(train_policy_loss, 6),
    }
    if val_loss is not None:
        entry["val_loss"] = round(val_loss, 6)
    if val_value_loss is not None:
        entry["val_value_loss"] = round(val_value_loss, 6)
    if val_policy_loss is not None:
        entry["val_policy_loss"] = round(val_policy_loss, 6)
    entry["best"] = is_best
    entry["elapsed_s"] = round(elapsed_s, 2)
    if metrics is not None:
        entry["metrics"] = metrics
    with stats_path.open("a") as fh:
        fh.write(json.dumps(entry) + "\n")


# ── Training epoch ───────────────────────────────────────────────────


def _run_epoch(
    model: GimburTransformer,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    log_interval: int,
    epoch: int,
    phase: str,
    value_loss_weight: float = 1.0,
    policy_loss_weight: float = 1.0,
    metrics: EpochMetrics | None = None,
    weighted_policy_rows: bool = False,
) -> tuple[float, float, float]:
    """Run one epoch (train or eval).

    When *optimizer* is ``None`` the model runs in eval mode with no
    gradient updates (validation).

    Each batch contains state tokens, a player value distribution, a dense policy
    target, and a legal-action mask. Loss weights control
    the contribution of the value and masked soft-policy losses.

    Returns the mean loss over the epoch.
    """
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_value_loss = 0.0
    total_policy_loss = 0.0
    total_samples = 0
    ctx = torch.no_grad() if not is_train else torch.enable_grad()
    with ctx:
        for batch_idx, batch in enumerate(loader):
            token_ids = batch[0].to(device)

            output = model(token_ids)

            value_targets = batch[1].to(device)
            policy_targets = batch[2].to(device)
            value_loss = soft_target_cross_entropy(output["value"], value_targets)
            legal_mask = batch[3].to(device)
            policy_loss = masked_soft_target_cross_entropy(
                output["policy"], policy_targets, legal_mask,
                row_weights=batch[-1].to(device) if weighted_policy_rows else None,
            )
            loss = value_loss_weight * value_loss + policy_loss_weight * policy_loss
            if metrics is not None:
                metrics.record(token_ids, output["value"], batch[4].to(device),
                               output["policy"], policy_targets, legal_mask)

            if is_train:
                assert optimizer is not None
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            batch_size = token_ids.shape[0]
            total_loss += loss.item() * batch_size
            total_value_loss += value_loss.item() * batch_size
            total_policy_loss += policy_loss.item() * batch_size
            total_samples += batch_size

            if is_train and log_interval > 0 and (batch_idx + 1) % log_interval == 0:
                avg = total_loss / total_samples
                print(
                    f"  [{phase}] epoch {epoch} | batch {batch_idx + 1} | "
                    f"loss {loss.item():.4f} (running avg {avg:.4f})"
                )

    if total_samples == 0:
        return 0.0, 0.0, 0.0
    return (
        total_loss / total_samples,
        total_value_loss / total_samples,
        total_policy_loss / total_samples,
    )


# ── Main ─────────────────────────────────────────────────────────────


def main() -> None:
    args = parse_args()

    # ── Apply config file if provided ────────────────────────────────
    if args.config is not None:
        config = _load_config(args.config)
        _apply_config(args, config)

    # Validate required arguments.
    if args.data is None:
        raise SystemExit("Error: --data is required (via CLI or config file).")
    if args.game_config is None:
        raise SystemExit("Error: --game-config is required (via CLI or config file).")
    if args.model_config is None:
        raise SystemExit("Error: --model-config is required (via CLI or config file).")
    if args.value_target_mode not in {"blend", "terminal-only"}:
        raise SystemExit("Error: valueTargetMode must be blend or terminal-only.")
    if args.policy_row_weighting not in {"uniform", "balanced-build-trade"}:
        raise SystemExit("Error: policyRowWeighting must be uniform or balanced-build-trade.")
    balance_build_trade = args.policy_row_weighting == "balanced-build-trade"

    game_cfg = CONFIGS_BY_NAME[args.game_config]
    model_cfg = MODEL_CONFIGS_BY_NAME[args.model_config]

    # ── Device ───────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    loader_rng = torch.Generator().manual_seed(args.seed ^ 0x4907)

    # ── Model ────────────────────────────────────────────────────────
    model = GimburTransformer(game_cfg, model_cfg)

    # ── Resume handling ──────────────────────────────────────────────
    start_epoch = 0
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    resume_optimizer_state: dict | None = None
    resume_rng_state: dict | None = None
    resume_signature: str | None = None

    if args.resume is not None:
        resume_path = args.resume
        if resume_path.is_dir():
            # Directory: find latest epoch checkpoint.
            ckpt_file = _find_latest_epoch_checkpoint(resume_path)
            if ckpt_file is None:
                raise SystemExit(
                    f"Error: --resume directory {resume_path} contains no epoch_*.pt checkpoints."
                )
            ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
            if ckpt.get("architecture") != "catan_policy_value_v1":
                raise SystemExit(
                    "Error: incompatible checkpoint; expected architecture 'catan_policy_value_v1'"
                )
            if ckpt.get("checkpoint_version") != 5:
                raise SystemExit("Error: incompatible checkpoint; expected version 5")
            if ckpt.get("rules_id") != RULES_ID:
                raise SystemExit(f"Error: incompatible checkpoint rules; expected {RULES_ID}")
            model.load_state_dict(ckpt["model_state_dict"])
            resume_optimizer_state = ckpt["optimizer_state_dict"]
            resume_rng_state = ckpt.get("rng_state")
            resume_signature = ckpt.get("training_signature")
            if resume_rng_state is None:
                print("Epoch checkpoint predates RNG tracking; this resume is not exact.")
            start_epoch = ckpt["epoch"]
            best_val_loss = ckpt["best_val_loss"]
            epochs_without_improvement = ckpt["epochs_without_improvement"]
            print(
                f"Resumed from checkpoint {ckpt_file} "
                f"(epoch {start_epoch}, best_val_loss {best_val_loss:.4f})"
            )
        else:
            # .pt file: load model weights only (handles both legacy and new format).
            try:
                ckpt = _load_model_state(resume_path, device)
            except ValueError as exc:
                raise SystemExit(f"Error: {exc}") from exc
            model.load_state_dict(ckpt["model_state_dict"])
            print(f"Resumed model weights from {resume_path}")

    model.to(device)

    param_count = sum(p.numel() for p in model.parameters())
    print(
        f"Model: {args.model_config} for {args.game_config} "
        f"({param_count:,} parameters) on {device}"
    )

    # ── Data ─────────────────────────────────────────────────────────
    print(f"Loading games from {args.data} ...")
    t0 = time.monotonic()
    try:
        all_games = _load_training_games(args.data, args.max_games)
        _validate_game_contract(all_games, game_cfg)
    except ValueError as exc:
        raise SystemExit(f"Error: {exc}.") from exc
    elapsed = time.monotonic() - t0
    print(f"Loaded {len(all_games):,} games in {elapsed:.1f}s")
    if args.max_games is not None:
        replay_games = len(all_games) - args.max_games
        print(
            f"Using exactly {args.max_games:,} newest games plus "
            f"up to {args.max_games:,} games per replay generation "
            f"({replay_games:,} replay games)"
        )

    if not all_games:
        print("No games found — nothing to train on.")
        return

    # ── Game-level train / val / test split ──────────────────────────
    if args.validation_data is not None:
        if args.test_split:
            raise SystemExit("Error: frozen validation requires a separate test suite.")
        train_games, test_games = all_games, []
        try:
            val_games = _load_frozen_validation(train_games, args.validation_data)
            _validate_game_contract(val_games, game_cfg)
        except ValueError as exc:
            raise SystemExit(f"Error: {exc}.") from exc
    else:
        train_games, val_games, test_games = split_games(
            all_games, val=args.val_split, test=args.test_split, seed=args.seed
        )

    signature = _training_signature(args, train_games, val_games, test_games)
    if resume_signature is not None and resume_signature != signature:
        raise SystemExit("Error: epoch checkpoint training inputs or settings have changed.")

    train_dataset = _build_dataset(
        train_games, game_cfg, args, balance_build_trade=balance_build_trade,
    )
    print(f"Train: {len(train_games):,} games -> {len(train_dataset):,} samples")

    val_dataset: SimulationDataset | None = None
    if val_games:
        val_dataset = _build_dataset(val_games, game_cfg, args)
        print(f"Val:   {len(val_games):,} games -> {len(val_dataset):,} samples")

    test_dataset: SimulationDataset | None = None
    if test_games:
        test_dataset = _build_dataset(test_games, game_cfg, args)
        print(f"Test:  {len(test_games):,} games -> {len(test_dataset):,} samples")

    if len(train_dataset) == 0:
        print("No training samples — nothing to train on.")
        return

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=loader_rng,
    )
    val_loader: DataLoader | None = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
        )

    # ── Optimizer ────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    if resume_optimizer_state is not None:
        optimizer.load_state_dict(resume_optimizer_state)
        print("Restored optimizer state from checkpoint.")
    if resume_rng_state is not None:
        _restore_rng_state(resume_rng_state, loader_rng, device)

    # ── Checkpoint directory setup ───────────────────────────────────
    checkpoint_dir: Path | None = args.checkpoint_dir
    stats_path: Path | None = None
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        stats_path = checkpoint_dir / "stats.jsonl"

    # ── Training loop ────────────────────────────────────────────────
    max_epochs = args.epochs if args.epochs > 0 else None
    epoch = start_epoch

    while max_epochs is None or epoch < max_epochs:
        if epoch > 0 and val_loader is not None and epochs_without_improvement >= args.patience:
            print(f"Early stopping: no val loss improvement for {args.patience} epochs")
            break
        epoch += 1

        t_start = time.monotonic()
        train_metrics = EpochMetrics(game_cfg) if stats_path is not None else None
        val_metrics = EpochMetrics(game_cfg) if stats_path is not None and val_loader else None

        train_loss, train_value_loss, train_policy_loss = _run_epoch(
            model,
            train_loader,
            device,
            optimizer,
            args.log_interval,
            epoch,
            "train",
            value_loss_weight=args.value_loss_weight,
            policy_loss_weight=args.policy_loss_weight,
            metrics=train_metrics,
            weighted_policy_rows=balance_build_trade,
        )

        label = f"{epoch}/{max_epochs}" if max_epochs else str(epoch)
        msg = (
            f"Epoch {label} | train loss {train_loss:.4f} "
            f"(value {train_value_loss:.4f}, policy {train_policy_loss:.4f})"
        )

        is_best = False
        val_loss: float | None = None
        val_value_loss: float | None = None
        val_policy_loss: float | None = None
        if val_loader is not None:
            val_loss, val_value_loss, val_policy_loss = _run_epoch(
                model,
                val_loader,
                device,
                None,
                0,
                epoch,
                "val",
                value_loss_weight=args.value_loss_weight,
                policy_loss_weight=args.policy_loss_weight,
                metrics=val_metrics,
            )
            msg += (
                f" | val loss {val_loss:.4f} "
                f"(value {val_value_loss:.4f}, policy {val_policy_loss:.4f})"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                is_best = True
                _save_final_model(args.out, model, args)
                msg += " (best, saved)"
            else:
                epochs_without_improvement += 1
        else:
            _save_final_model(args.out, model, args)
            is_best = True

        elapsed = time.monotonic() - t_start
        msg += f" | {elapsed:.1f}s"
        print(msg)

        # ── Per-epoch checkpoint ─────────────────────────────────────
        if checkpoint_dir is not None:
            ckpt_path = checkpoint_dir / f"epoch_{epoch}.pt"
            _save_epoch_checkpoint(
                ckpt_path, epoch, model, optimizer, best_val_loss, epochs_without_improvement,
                loader_rng, device,
                signature,
            )
            _prune_epoch_checkpoints(checkpoint_dir, args.checkpoint_retention)
            assert stats_path is not None
            _append_epoch_stats(
                stats_path,
                epoch,
                train_loss,
                val_loss,
                train_value_loss,
                train_policy_loss,
                val_value_loss,
                val_policy_loss,
                is_best,
                elapsed,
                {
                    "train": train_metrics.report() if train_metrics is not None else None,
                    "validation": val_metrics.report() if val_metrics is not None else None,
                    "trainSamplesPerSecond": len(train_dataset) / elapsed,
                },
            )

    print(f"Training complete ({epoch} epochs). Checkpoint at {args.out}")

    # ── Test evaluation ──────────────────────────────────────────────
    if test_dataset is not None and len(test_dataset) > 0:
        test_loader: DataLoader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
        )
        # Reload best checkpoint for test evaluation (handles both legacy and new format).
        ckpt = _load_model_state(args.out, device)
        model.load_state_dict(ckpt["model_state_dict"])
        test_loss, test_value_loss, test_policy_loss = _run_epoch(
            model,
            test_loader,
            device,
            None,
            0,
            0,
            "test",
            value_loss_weight=args.value_loss_weight,
            policy_loss_weight=args.policy_loss_weight,
        )
        print(
            f"Test loss: {test_loss:.4f} "
            f"(value {test_value_loss:.4f}, policy {test_policy_loss:.4f})"
        )

    if args.completion_manifest is not None:
        checkpoint = _load_model_state(args.out, torch.device("cpu"))
        if (checkpoint.get("game_config") != args.game_config
            or checkpoint.get("model_config") != args.model_config):
            raise RuntimeError("checkpoint metadata does not match the training configuration")
        write_json_atomic(
            args.completion_manifest,
            {
                "version": 1,
                "architecture": checkpoint["architecture"],
                "checkpointVersion": checkpoint["checkpoint_version"],
                "rulesId": RULES_ID,
                "gameConfig": args.game_config,
                "modelConfig": args.model_config,
                "sourceSha256": args.source_sha256,
                "trainingSignature": signature,
                "resolvedConfig": json.loads(json.dumps(vars(args), default=str)),
                "files": file_records([args.out], args.out.parent),
                "trainingGames": len(train_games),
                "trainingSamples": len(train_dataset),
                "trainingSampleBreakdown": train_dataset.sample_counts.report(),
                "validationGames": len(val_games),
                "validationSamples": len(val_dataset) if val_dataset is not None else 0,
                "validationSampleBreakdown": (
                    val_dataset.sample_counts.report() if val_dataset is not None else []
                ),
                "trainingGameIds": [
                    (game.get("allocation") or {}).get("gameId") for game in train_games
                ],
                "validationGameIds": [
                    (game.get("allocation") or {}).get("gameId") for game in val_games
                ],
            },
        )
    if checkpoint_dir is not None:
        (checkpoint_dir / "training_complete").write_text(f"{epoch}\n")


if __name__ == "__main__":
    main()
