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
    tokens = torch.zeros(2, config.state_token_size, dtype=torch.int)
    tokens[:, stage_position] = StateTokenizer(config).vocab["r"]
    metrics = EpochMetrics(config)
    metrics.record(
        tokens,
        torch.zeros((2, 2)),
        torch.tensor([[1.0, 0.0], [float("nan"), float("nan")]]),
        torch.tensor([[1.0, 0.0, 10.0], [0.0, 0.0, 0.0]]),
        torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        torch.tensor([[True, True, False], [False, False, False]]),
    )

    report = metrics.report()
    assert report["terminalSamples"] == 1
    assert report["valueBrier"] == pytest.approx(0.5)
    row = report["policyByStage"]["r"]
    assert row["samples"] == 1
    assert row["legalTop1"] == 1.0
    assert row["loss"] == pytest.approx(math.log1p(math.exp(-1)))
    assert row["preMaskLegalMass"] == pytest.approx((1 + math.e) / (1 + math.e + math.exp(10)))
