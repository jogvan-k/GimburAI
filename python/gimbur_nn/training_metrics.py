"""Per-epoch training metrics in the serialized decision-stage space."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import torch

from .game_config import GameConfig
from .loss_config import masked_policy_terms
from .state_tokenizer import StateTokenizer


@dataclass
class StagePolicyMetrics:
    samples: int = 0
    loss: float = 0.0
    correct: float = 0.0
    legal_mass: float = 0.0


class EpochMetrics:
    def __init__(self, config: GameConfig) -> None:
        self._stage_index = 3 * config.tile_count + config.port_count + 2
        self._tokens = {index: token for token, index in StateTokenizer(config).vocab.items()}
        self._stages: dict[str, StagePolicyMetrics] = defaultdict(StagePolicyMetrics)
        self._terminal_samples = 0
        self._brier = 0.0

    @torch.no_grad()
    def record(
        self, tokens: torch.Tensor, value_logits: torch.Tensor, terminal_labels: torch.Tensor,
        policy_logits: torch.Tensor, policy_targets: torch.Tensor, legal_mask: torch.Tensor,
    ) -> None:
        terminal = torch.isfinite(terminal_labels).all(dim=-1)
        self._terminal_samples += int(terminal.sum().item())
        probabilities = value_logits[terminal].float().softmax(dim=-1)
        self._brier += (probabilities - terminal_labels[terminal]).square().sum().item()
        valid, masked, losses = masked_policy_terms(
            policy_logits.float(), policy_targets, legal_mask,
        )
        if not losses.numel():
            return
        targets = policy_targets[valid]
        predicted = masked.argmax(dim=-1, keepdim=True)
        correct = targets.gather(1, predicted).squeeze(1) == targets.max(dim=-1).values
        raw_mass = (policy_logits[valid].float().softmax(dim=-1) * legal_mask[valid]).sum(dim=-1)
        stage_ids = tokens[valid, self._stage_index].tolist()
        terms = torch.stack([losses, correct.to(losses.dtype), raw_mass], dim=1).tolist()
        for stage, (loss, hit, mass) in zip(stage_ids, terms, strict=True):
            row = self._stages[self._tokens[stage]]
            row.samples += 1
            row.loss += loss
            row.correct += hit
            row.legal_mass += mass

    def report(self) -> dict:
        return {
            "terminalSamples": self._terminal_samples,
            "valueBrier": self._brier / self._terminal_samples if self._terminal_samples else None,
            "policyByStage": {
                stage: {
                    "samples": row.samples,
                    "loss": row.loss / row.samples,
                    "legalTop1": row.correct / row.samples,
                    "preMaskLegalMass": row.legal_mass / row.samples,
                }
                for stage, row in sorted(self._stages.items())
            },
        }
