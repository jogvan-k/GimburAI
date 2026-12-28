from __future__ import annotations

import random
from pathlib import Path

import torch

from gimbur_nn.train import _prune_epoch_checkpoints, _restore_rng_state, _save_epoch_checkpoint


def test_prune_epoch_checkpoints_keeps_latest_files(tmp_path: Path) -> None:
    for epoch in (1, 2, 3, 4):
        (tmp_path / f"epoch_{epoch}.pt").write_text(str(epoch))
    (tmp_path / "epoch_5.pt.tmp").write_text("partial")

    _prune_epoch_checkpoints(tmp_path, retention=2)

    assert sorted(path.name for path in tmp_path.glob("epoch_*.pt")) == [
        "epoch_3.pt",
        "epoch_4.pt",
    ]
    assert (tmp_path / "epoch_5.pt.tmp").is_file()


def test_epoch_checkpoint_restores_training_and_loader_randomness(tmp_path: Path) -> None:
    model = torch.nn.Sequential(torch.nn.Dropout(0.4), torch.nn.Linear(3, 1))
    optimizer = torch.optim.AdamW(model.parameters())
    loader_rng = torch.Generator().manual_seed(7)
    device = torch.device("cpu")

    def update() -> list[int]:
        data = torch.arange(18, dtype=torch.float).reshape(6, 3)
        order = torch.randperm(len(data), generator=loader_rng)
        for sample in data[order]:
            optimizer.zero_grad()
            loss = model(sample).square().sum() * random.random()
            loss.backward()
            optimizer.step()
        return order.tolist()

    update()
    path = tmp_path / "epoch_1.pt"
    _save_epoch_checkpoint(path, 1, model, optimizer, 1.0, 0, loader_rng, device)
    expected_order = update()
    expected_params = [parameter.detach().clone() for parameter in model.parameters()]

    checkpoint = torch.load(path, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    _restore_rng_state(checkpoint["rng_state"], loader_rng, device)
    assert update() == expected_order
    for actual, expected in zip(model.parameters(), expected_params, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
