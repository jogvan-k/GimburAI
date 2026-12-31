from __future__ import annotations

import math

import pytest
import torch

from gimbur_nn.game_config import MINI_2P
from gimbur_nn.state_tokenizer import StateTokenizer
from gimbur_nn.training_metrics import EpochMetrics


def test_policy_metrics_exclude_value_only_rows_and_brier_excludes_timeouts() -> None:
    config = MINI_2P
    stage_position = 3 * config.tile_count + config.port_count + 2
    tokens = torch.zeros(3, config.state_token_size, dtype=torch.int)
    tokens[:, stage_position] = StateTokenizer(config).vocab["r"]
    metrics = EpochMetrics(config)
    logits = torch.zeros(3, config.policy_size)
    targets = torch.zeros_like(logits)
    legal = torch.zeros_like(logits, dtype=torch.bool)
    build = config.policy_offsets.buy_trade
    trade = config.policy_offsets.play_dev_card - 1
    end_turn = config.policy_offsets.controls + 1
    logits[0, [build, 0]] = torch.tensor([1.0, 10.0])
    legal[0, [build, trade, end_turn]] = True
    targets[0, build] = 1.0
    legal[2, end_turn] = True
    targets[2, end_turn] = 1.0
    metrics.record(
        tokens,
        torch.zeros((3, 2)),
        torch.tensor([[1.0, 0.0], [float("nan"), float("nan")], [float("nan"), float("nan")]]),
        logits,
        targets,
        legal,
    )

    report = metrics.report()
    assert report["terminalSamples"] == 1
    assert report["valueBrier"] == pytest.approx(0.5)
    assert report["policyByStage"]["r"]["samples"] == 2
    row = report["choicePolicyByStage"]["r"]
    assert row["samples"] == 1
    assert row["legalTop1"] == 1.0
    assert row["loss"] == pytest.approx(math.log1p(2 * math.exp(-1)))
    assert row["preMaskLegalMass"] == pytest.approx(
        (2 + math.e) / (config.policy_size - 2 + math.e + math.exp(10))
    )
    assert report["choicePolicyByGroup"] == dict.fromkeys(
        ("buildAvailable", "bankTradeAvailable", "endTurnAvailable"), row
    )
