# GimburAI

GimburAI is an experimental Settlers of Catan game-playing system built around
multiplayer Monte Carlo Tree Search and a transformer policy/value model. It
contains a reusable F# search engine, a C# Catan rules implementation, simulation
and benchmark tools, a terminal UI, and a PyTorch self-play pipeline.

The project is research software. The training and evaluation infrastructure is
functional, but the rules engine and search API still have known limitations. See
[Current Limitations](#current-limitations) before treating it as a rules-exact
Catan implementation.

## Highlights

- Multiplayer, stochastic MCTS with PUCT-style neural priors
- Explicit weighted chance outcomes for dice, card draws, and robber steals
- Mini, small, and standard board topologies
- Complete fixed-width policy vocabulary across placement and normal play
- Transformer with per-player value and complete-policy heads
- Parallel self-play export with rotational board augmentation
- Automated simulate, train, benchmark, and champion-promotion pipeline
- Direct-policy, successor-value, greedy, random, MCTS, and NN-guided MCTS players
- Interactive terminal UI for human and AI-controlled games

## Repository Layout

| Path | Purpose |
|---|---|
| [`src/Kjarni`](src/Kjarni) | Game-agnostic F# MCTS engine |
| [`src/Gimbur`](src/Gimbur) | C# Catan rules, board model, state serialization, and NN adapters |
| [`src/Gimbur.Cli`](src/Gimbur.Cli) | Self-play simulation and AI benchmark CLI |
| [`src/Gimbur.Server`](src/Gimbur.Server) | HTTP action-selection service |
| [`src/Gimbur.Tui`](src/Gimbur.Tui) | Interactive terminal game and board renderer |
| [`python/gimbur_nn`](python/gimbur_nn) | PyTorch model, data loader, serving, and training pipeline |
| [`tests`](tests) | NUnit/FsUnit test projects |
| [`python/tests`](python/tests) | Pytest suite |
| [`docs`](docs) | Protocol, topology, MCTS, export, and pipeline documentation |

## Status

### Implemented

- [x] Mini, small, and standard board topology and randomized setup
- [x] Initial placement and normal-play action state machine
- [x] Roads, settlements, cities, robber actions, bank/port trades, and development cards
- [x] Multiplayer stochastic MCTS and tree reuse between played actions
- [x] Asynchronous NN prior and leaf-evaluation pipelining
- [x] Full-state serialization and complete action-policy mapping
- [x] Parallel JSON/JSONL self-play export and topology-preserving rotations
- [x] Full-state policy/value transformer training and HTTP inference
- [x] Model-backed generation-N self-play and replay-window training
- [x] Automated benchmark, promotion, checkpoint recovery, and win-rate charts
- [x] Direct-policy and batched successor-value players, including weighted chance EV
- [x] AI-vs-AI benchmarks with seat rotation and confidence margins
- [x] Human/AI terminal UI

### Planned Or Partial

- [ ] Rules-exact finite resource bank and production shortages
- [ ] Player-selected discards after rolling seven
- [ ] Complete Longest Road invalidation and rules regression coverage
- [ ] Explicit generic terminal-outcome contract in Kjarni
- [ ] Transposition table and thread-safe parallel shared-tree search
- [ ] Stable public MCTS result/interface contract
- [ ] Fixed cross-generation validation corpus and saturation detection
- [ ] Elo ratings and training-loss plots
- [ ] Distributed/Azure self-play execution
- [ ] JSettlers state/action adapter and external tournaments
- [ ] CNN and hybrid architecture experiments
- [ ] Colonist.io integration

Detailed known issues are tracked as reports in [`bugs/`](bugs/README.md).

## Requirements

- .NET SDK 10.0
- Python 3.11 or newer
- PyTorch 2.0 or newer
- CUDA is optional, but recommended for training and high-throughput inference

## Build And Test

```bash
dotnet build
dotnet test

cd python
python -m pip install -e ".[serve,pipeline,dev]"
python -m pytest tests/ -v
python -m ruff check gimbur_nn tests
```

## Quick Start

### Simulate Games

Generate complete policy/value training records on the mini map:

```bash
dotnet run --project src/Gimbur.Cli -- simulate \
  --games 10 \
  --map-config mini \
  --players 2 \
  --search-time 500 \
  --max-simulations 200 \
  --export training.jsonl
```

JSONL output contains one game object per line. Each game contains its board,
searched roots, legal actions, action visits, value targets, and rotational
permutations. See the [simulation export schema](docs/simulation-export.md).

For the complete list of simulation options:

```bash
dotnet run --project src/Gimbur.Cli -- simulate --help
```

### Benchmark Players

```bash
dotnet run --project src/Gimbur.Cli -- benchmark \
  --games 1000 \
  --map-config mini \
  --ai nn greedy \
  --nn-url http://127.0.0.1:8000
```

Available players include `random`, `greedy`, `mcts`, `nn`, `nn-value`,
`nn-one-ply`, `server-mcts`, and `server-mcts-nn`, plus placement/main-game
phase variants. Use `benchmark --help` for the authoritative list.

### Train A Model

From the `python/` directory:

```bash
python -m gimbur_nn.train \
  --data ../training.jsonl \
  --game-config mini_2p \
  --model-config small \
  --out model.pt \
  --epochs 30
```

| Component | Supported configurations |
| --- | --- |
| Python model and tokenizer | `mini_2p`, `small_2p`, `small_3p`, `standard_2p`, `standard_3p`, `standard_4p` |
| C# simulator | Mini: 2 seats; Small: 2–3 seats; Standard: 3–4 seats |
| Promotion | Matched schedules support two to four seats. No preset has passed the full strength qualification gate. |

Model presets are `small`, `medium`, and `large`. The current model and search
see the full game state, including other players' hidden cards. Bank and port
trading are implemented; negotiated player-to-player trading is unavailable.

### Serve A Model

```bash
python -m gimbur_nn.serve \
  --model model.pt \
  --game-config mini_2p \
  --model-config small \
  --host 127.0.0.1 \
  --port 8000
```

The Python server exposes direct policy/value prediction, asynchronous MCTS prior
collection, batched leaf evaluation, health, checkpoint metadata, and diagnostics. Model
checkpoints use architecture `catan_policy_value_v1` and checkpoint version 5.

### Run The Self-Play Pipeline

```bash
python -m gimbur_nn.pipeline \
  --config ../pipeline.example.json
```

The pipeline manages generation-zero milestones, NN-guided self-play, replay,
training, FP16 inference artifacts, benchmarks, promotion gates, monitoring, and
resume detection. Configuration and artifact details are documented in the
[pipeline guide](docs/pipeline.md) and [`pipeline.example.json`](pipeline.example.json).

### Run The Terminal UI

```bash
dotnet run --project src/Gimbur.Tui
```

The TUI supports mini, small, and standard maps and per-seat Human, Greedy,
MCTS, NN-policy, and NN-value controllers.

## Architecture

### Search

Kjarni stores a value vector with one component per player. Deterministic actions
produce one successor; stochastic actions expose weighted successors. PUCT uses
optional policy priors, while asynchronous value requests can be batched by the
Python inference service. Self-play can apply root Dirichlet noise and sample
played actions from root visits without modifying exported model priors.

Kjarni currently pipelines asynchronous evaluations within a single search loop;
it does not implement thread-safe parallel mutation of one shared search tree.

### Policy And Value Model

`catan_policy_value_v1` consumes a fixed-length serialized full game state and
returns:

```text
value:  [batch, players]
policy: [batch, complete_policy_width]
```

Player identities are rotated so the acting player occupies canonical slot one.
C# remains authoritative for legal actions. Training uses normalized MCTS root
visits for policy targets and per-player resolved/MCTS value distributions for
value targets.

### Symmetry

Export applies only topology- and port-preserving rotations:

- Mini: five non-identity C6 rotations
- Small: one C2 rotation
- Standard: two C3 rotations

Reflections are intentionally excluded because they do not preserve the indexed
port layout.

## Current Limitations

- Timed searches can finish different numbers of simulations across runs. Use
  fixed visits and controlled inference when checking seed reproducibility.
- Full-state serialization is suitable for current model input but is not a
  lossless persistence format for every diagnostic field.
- There is no transposition table or thread-safe parallel shared-tree search.
- The automated training loop is operational, but monotonic model improvement is
  not guaranteed and trained checkpoints are not distributed with the repository.

## Documentation

- [MCTS algorithm](docs/mcts-algorithm.md)
- [Complete policy/value model](docs/complete-policy-value-model.md)
- [State and action serialization](docs/state-action-serialization.md)
- [Simulation export schema](docs/simulation-export.md)
- [Self-play pipeline](docs/pipeline.md)
- [Board topology reference](docs/topology-reference.md)
- [Distributed simulation plan](DISTRIBUTED_SIMULATION_PLAN.md)

## Project Scope

GimburAI is an independent research project and is not affiliated with Catan
Studio, Asmodee, or the creators of Settlers of Catan. Catan is a trademark of
its respective owners.
