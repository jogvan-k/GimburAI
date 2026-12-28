"""Verify exported C# state, action and rotation fixtures with the Python tokenizer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from gimbur_nn.data_loader import rotate_player_target
from gimbur_nn.game_config import CONFIGS_BY_NAME, RULES_ID
from gimbur_nn.state_tokenizer import StateTokenizer

PRESETS = {"mini_2p", "small_2p", "small_3p", "standard_3p", "standard_4p"}


def verify(path: Path) -> int:
    cfg = CONFIGS_BY_NAME[path.stem]
    tokenizer = StateTokenizer(cfg)
    fixture = json.loads(path.read_text())
    assert fixture["rulesId"] == RULES_ID
    for row in fixture["entries"]:
        actor = row["actor"]
        stage = row["stage"]
        states = [row["state"], *(
            board + "|" + rest for board, rest in zip(
                row["rotatedBoards"], row["rotatedStates"], strict=True
            )
        )]
        torch.testing.assert_close(
            rotate_player_target(torch.tensor(row["values"]), actor),
            torch.tensor(row["canonicalValues"]),
        )
        for variant, state in enumerate(states):
            assert tokenizer.acting_player(state) == actor
            assert tokenizer.tokenize(tokenizer.canonicalize(state)).numel() == cfg.state_token_size
            legal = []
            for action in row["actions"]:
                names = [action["name"], *action["rotatedNames"]]
                indices = [action["policyIndex"], *action["rotatedIndices"]]
                index = tokenizer.action_policy_index(names[variant], actor)
                assert index == indices[variant]
                legal.append(tokenizer.validate_stage_policy_index(stage, index))
                weights = [item["Weight"] for item in action["outcomes"]]
                assert weights and all(weight > 0 for weight in weights)
                if action["name"] == "Roll":
                    assert weights == [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1]
                if names[variant].startswith("ChooseRobberVictim:Player"):
                    victim = int(names[variant].split("Player", 1)[1])
                    for anchor in range(1, cfg.player_count + 1):
                        rotated_victim = (victim - anchor) % cfg.player_count + 1
                        rotated_actor = (actor - anchor) % cfg.player_count + 1
                        assert tokenizer.action_policy_index(
                            f"ChooseRobberVictim:Player{rotated_victim}", rotated_actor
                        ) == index
            assert len(legal) == len(set(legal))
            assert int(tokenizer.stage_legal_mask(stage, legal).sum()) == len(legal)
    return len(fixture["entries"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture_dir", type=Path)
    args = parser.parse_args()
    paths = {path.stem: path for path in args.fixture_dir.glob("*.json")}
    assert set(paths) == PRESETS, paths.keys()
    for preset in sorted(paths):
        print(f"{preset}: verified {verify(paths[preset])} decision fixtures")
