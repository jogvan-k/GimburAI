# Repository review execution log

## Latest verification

- Passed 594 .NET tests, 261 Python tests, the Release build, Ruff, and `git diff --check`. Verified 78 wire fixtures and CPU smoke runs across all five simulator presets. Small 3-player and Standard 4-player promotion smoke runs retained the incumbent and rejected stale evidence after the model weights changed behind the same URL.
- Mini phase 0 verified 100 bootstrap games, 20 independently allocated validation games, and the Gen0 checkpoint. The original Gen1 run stopped after six consecutive rejections. A separate serial retry with one pending leaf evaluation is in progress. B3 remains open pending the verified Gen1 checkpoint, 20 trace replays, and the 40-game sanity arena.

## Earlier checkpoints

- Started from clean `main`. Baseline: 563 .NET and 241 Python tests passed in the CPU environment.
- A1/A5: persisted the shared allocation ledger, stable acceptance order, board-family ownership and optional frozen validation. Simulate/benchmark CLI restart and replacement regressions passed; matched and sealed arena scheduling remain open.
- A2: replayed two fixed-visit mini games under serial and parallel self-play, including the selected chance outcomes and legal-action order. The Python epoch checkpoint regression reproduces the next shuffle and optimizer update exactly on CPU.
- A3: Kjarni now consumes explicit terminal utilities; Catan checks the saved turn owner and exports wins, timeouts and invalid games separately. Target validation rejects malformed exact distributions. Broader adjudication fixtures remain open.
- A4: both direct endpoints use actor-canonical input; asymmetric outputs agree for every actor/target pair across six presets. Call-path audit found no repository baseline using the scalar endpoint. See `python/tests/test_serve.py`.
- A6/S1: scoped prior mailboxes, bounded work and request deadlines, and switched the loopback action service to configured model IDs. The CPU smoke rejects unknown model IDs, oversized requests and excess budgets with zero prior traffic. The full disconnect-and-drain gate remains open.
- B1/B2: added content manifests, loaded checkpoint digests and the CPU smoke workflow. A verified mini restart retained one training game (100 samples), one frozen validation game (82 samples) and the checkpoint byte-for-byte. An earlier two-generation probe completed 2+2 games; both neural games timed out and the leaf path was suppressed. Fixed the guidance routing and verified both prior and leaf traffic in the current smoke. The 100+100 pilot and promotion gates remain unrun.
- R2: ran both named regressions and recorded the BUG-002 and BUG-009 closures in `bugs/README.md`.
- Latest verification: 568 .NET tests, 257 Python tests, Release build, CPU smoke, Ruff and `git diff --check` passed.
