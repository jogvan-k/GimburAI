# Self-Play Training Pipeline

The pipeline is current-only and trains the complete `catan_policy_value_v1`
full-state policy/value model described in
[complete-policy-value-model.md](complete-policy-value-model.md). Placement-only,
combined dual-model, and placement-and-state pipeline modes are not supported.

## Generation Flow

Each generation simulates complete full-state roots, trains one model, then runs
the configured benchmarks. Generation N resumes from generation N-1 and uses it
for neural priors during simulation.

```text
pipeline/data/genN/*.json
pipeline/data/.allocation.sqlite3
pipeline/models/genN.pt
pipeline/models/genN.pt.manifest.json
pipeline/results/genN/{benchmark}.json
```

### Gen-0 Milestone Sweep

Set `gen0Milestones` to cumulative counts such as
`[200, 400, 600, 800, 1000]`. One shared `data/gen0` directory is extended only
by the games missing from the next target. Each milestone trains a separate
model from scratch on all accumulated games and runs the full benchmark suite.
Each milestone adds a full training and benchmark run to the budget. Keep the
allocation database with the data: it records the run and setup seed for each
attempt. An interruption can retry an unrecorded attempt with the same ID;
recorded rejections consume their IDs. Milestones keep the accepted-game prefix.

Models and results are stored under `models/bootstrap/{games}` and
`results/bootstrap/{games}`. The pipeline writes `bootstrap-summary.json` and
`bootstrap-progress.png`. The final milestone becomes the Gen-0 champion, then
normal processing continues at Gen 1. Existing milestone artifacts are reused
after interruption.

Run from the repository root:

```bash
python -m gimbur_nn.pipeline --config pipeline.json
```

The JSON config accepts `//` comments. See
[`pipeline.example.json`](../pipeline.example.json) for all commonly used fields.
The top-level model fields are `mapConfig`, `gameConfig`, and `modelConfig`; there
are no model-type, architecture, placement-model, or training-mode selectors.

### Small CPU check and mini pilot

To check the real CLI, train and serve commands on CPU, run `dotnet build -c Release`
and `python scripts/cpu_smoke.py` with the Python package and `serve` extras installed.
The [mini pilot recipe](plan/RepositoryReviewExecution.md#pilot-recipe) uses 100
accepted games per generation and a separate seat-balanced arena. Use fresh run
directories, FP32 on loopback, and disable milestones, benchmarks, baselines and
promotion for its two generations. The simulation defaults are Dirichlet alpha
`0.3`, mix `0.25`, and visit temperature `1` for the first `30` searched moves.

## Training

The `train` section controls epochs, patience, batch size, learning rate, data
splits, replay generations, value blending, victory-point sampling, and value and
policy loss weights. Training always consumes full-state samples and always
optimizes both heads. Checkpoints require version 5 and architecture
`catan_policy_value_v1`.

Set `train.validationGames` to provision a frozen validation suite from its own
allocation. It replaces `valSplit` for model selection and is reused unchanged
across replay windows. Setup-family IDs are canonical under the board rotations;
the controller rejects observed cross-split family overlaps. The training log
and checkpoint manifest include actual game and sample counts.

`train.valueTargetMode` is `blend` by default. `terminal-only` uses realized
game outcomes and exact solved values; it skips timeout rows without either.
Epoch stats report stage-level policy loss, legal top-1, pre-mask legal mass,
sample throughput and value Brier score against the observed terminal outcomes.
They also report policy metrics restricted to positions with multiple legal
actions, by stage and by availability of a build, bank trade or end turn.
These action groups can overlap.

`train.policyRowWeighting` defaults to `uniform`. `balanced-build-trade`
allocates half the choice-row policy weight to states with a legal buy, build
or bank trade, and half to other states with multiple legal actions, when both
groups are present. It preserves the total choice-row weight, trains the value
head on the original samples, and leaves validation and checkpoint selection
unweighted. The standalone trainer also accepts `--policy-row-weighting`.

## Serving

The pipeline starts `gimbur_nn.serve` with one model. Serving exposes full-state
parent policy/value prediction and state leaf-value batching under `/state/...`.
There are no placement endpoints or placement model arguments.

The optional `inference` section can export an inference-only FP16 checkpoint
beside each FP32 training checkpoint (`model.fp16.pt`). FP32 remains authoritative
for training and resume. `simulationPrecision` selects the model used for neural
self-play, `benchmarkPrecisions` runs separately named benchmark variants, and
`promotionPrecision` selects the model used by promotion gates. FP16 serving
requires CUDA.

`serve.batchWindowMs` optionally waits after the first queued prior or leaf
request arrives, allowing nearby requests to share one GPU batch. `0` disables
the window; fractional millisecond values are supported.

`serve.compileModel` compiles the CUDA inference model with `torch.compile` and
dynamic batch shapes, then performs a one-state warmup before the health endpoint
becomes available. Startup can take several minutes on the first compilation.

`GET /metadata` identifies the checkpoint digest, architecture, presets and
precision actually loaded by Python. The pipeline checks this on startup.
Gimbur.Server is a separate loopback action service: configure model IDs on the
server with `InferenceModels__<id>=http://127.0.0.1:8000`. For the default ID,
use `InferenceModels__default`; custom lineups can set `serverModelIds` in their
benchmark config. The controller supplies IDs for the inference processes it starts.
Neural MCTS benchmarks and action requests accept `guidanceMode` (`combined`,
`prior-only`, or `value-only`). The mode is part of the promotion evidence.

The optional `monitoring` section starts a pipeline-managed resource monitor for
each simulation, training, and benchmark subprocess. It writes append-only CSV
records for utilization over each configured interval, including system/process
CPU and memory, NVIDIA GPU utilization/power/temperature, and inference
`/diagnostics` deltas when available. `intervalSeconds: 120` records two-minute
intervals and flushes a final partial interval when a step stops. The first CSV
column is an ISO-8601 UTC timestamp and each file includes a stable header row.

## Promotion And Benchmarks

Promotion remains optional. Generation 0 bootstraps the champion. The direct
and hybrid gates then compare candidates on frozen matched boards:

- At two seats, each board is played with both seat assignments. The candidate's
  score is compared with 50%.
- At three or four seats, `opponents` lists one frozen AI kind per non-focal
  seat. Repeated kinds receive distinct labels. Candidate and incumbent each
  play every focal seat against the same ordered opponents, and the order
  changes across board blocks. A draw gives each seat `1/N`.
- `games` is the confirmatory game count **per lineup** and must be divisible
  by 2 at two seats or by `2 × N` at larger tables. An optional positive
  `developmentGames` reserves a separate screen with the same block rules.
- The incumbent comparison requires at least a two-point gain and a positive
  one-sided 95% lower bound from 10,000 board bootstrap samples. Additional
  comparisons share the resampled boards and use a Bonferroni correction.
  Timeouts, invalid games and detected fallback evaluations fail the suite.

Match manifests include resolved seats, paired seeds, model identities and search
budgets. Completed evidence is checksummed; a changed model or configuration
requires a new suite rather than reusing the old results. A failed gate retains
the incumbent; `maxRetries` can schedule another candidate on fresh allocations.

`python scripts/arena_smoke.py --preset small_3p --output /path/to/new-run`
reproduces a failed gate with two identical models. Use `standard_4p` for the
four-seat version. Both preserve the incumbent, test partial-result resume,
and reject changed weights at the same URL.

Normal benchmarks run after training and write one result per configured entry.
`summary.json` and `progress.png` track results across generations. Baseline
benchmarks, chart-only regeneration, resume detection, and per-generation
checkpoint recovery remain supported.

## Resume

Without `--start-gen`, the pipeline resumes at the first generation missing any
of these markers:

1. The simulation manifest under `data/genN/.manifests/` verifies the accepted
   game files and recorded allocation for the configured target.
2. `models/genN.pt` matches its training completion manifest.
3. Every configured benchmark result exists.

Use `--start-gen N` to override detection or `--chart-only` to regenerate the
progress chart from existing results. Keep legacy exports in a separate directory
if you need to inspect them; unverified files cannot complete a new run.

## Rules reference

For `catan-finite-bank-discard-v1`, the independent reference is the
[2025 CATAN base-game rulebook](https://catan.com/sites/default/files/2025-03/CN3081%20CATAN%E2%80%93The%20Game%20Rulebook%20secure%20%281%29.pdf)
and the [base-game FAQ](https://catan.com/faq/basegame). The Standard fixtures
check production shortages, discard rounding and threshold equality, interrupted
roads and incumbent ties, and victory on the player's own turn.

Mini and Small deliberately scale thresholds and supply. All presets omit
negotiated trading and serialize full information. Discards are resolved clockwise
starting with the roller; each resource choice stays private in the TUI. The
simulator's Year of Plenty takes the last available card if only one remains.
Runner timeouts are reported separately from rule outcomes.

## Workload calibration

Before expanding a qualified run, use its representative simulator and benchmark
configs with the Release CLI. Use fresh profiler directories, separate from the
training and confirmatory allocations:

```sh
dotnet build -c Release
python scripts/profile_workload.py simulate --config simulation.json --seed 42 --output profile-sim
python scripts/profile_workload.py benchmark --config benchmark.json --seed 43 --output profile-arena
```

The profiler defaults to 100 games each at concurrency 1, 4, 8 and 16, skipping
concurrency levels above the host's available CPUs. For neural work, provide
`--inference-url` and `--warm-state` (a serialized state for that model). The
profiles record accepted games/hour, actual visits, bytes/game, sampled memory
peaks and before/after inference diagnostics. Pass `--training-stats` to add the
latest sample throughput from an epoch's `stats.jsonl`.

### Mini capacity calibration (2026-12-30)

CPU-only measurements used the frozen Mini Gen1 checkpoint, a 64-visit cap, and
500 ms per decision. Each row targeted 100 games. These runs size workloads;
they do not supply training or promotion evidence for Phase 1.

| Workload | Workers | Accepted / rejected | Games/hour | Total search visits | Leaf p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arena | 1 | 100 / 0 | 130 | 278,372 | 97 ms |
| Arena | 4 | 100 / 0 | 299 | 108,401 | 78 ms |
| Arena | 8 | 100 / 0 | 628 | 47,524 | 257 ms |
| Self-play | 1 | 100 / 0 | 9.5 | 1,186,262 | 84 ms |
| Self-play | 4 | 100 / 1 | 24.5 | 525,413 | 99 ms |
| Self-play | 8 | 0 / 6 | — | — | — |

The eight-worker self-play run stopped at the consecutive-discard guardrail:
734 leaf timeouts and 33 fallbacks across six rejected attempts. At four
workers, mean self-play visits per recorded decision fell from 16.6 to 5.4 and
gameplay timeouts rose from 5 to 14 among the 100 accepted exports. The higher
throughput settings therefore cannot be treated as equal-search comparisons.
The serial setting was the only self-play profile with no inference rejection.

Serial self-play extrapolates to roughly 52.5 CPU-host hours and 1.62 GB of JSON
per 500 neural games; four workers extrapolate to 20.4 hours and 2.17 GB at
the lower achieved search budget. Peak sampled host RAM for those runs was
3.1–3.2 GiB; per-process RSS was unavailable. Raw profiles and guardrail records
are under `retry-serial-pending1/phase1-profile/` in the local pilot run root.
D1 remains open: the failed eight-worker run, equal-search calibration and
training-memory sizing have not been qualified.

A matched follow-up played eight games per setting on the same four board
blocks against greedy, with a 64-visit cap and a 10-second decision ceiling.
Serial completed 8/8 valid games in 418 seconds and achieved exactly 64
visits on all 587 neural search decisions. Four workers returned only 2/8
valid games in 633 seconds; six attempts were rejected by the inference
failure guardrail. Both inference servers drained, but the four-worker run
does not qualify as an equal-search comparison. Artifacts are in
`equal-search-calibration/` in the local pilot run.

A training-memory check verified and loaded 400 distinct recorded Mini games,
expanded 617,190 replay samples plus 9,816 frozen validation samples, and ran
32 training and 32 validation batches without publishing a model. Process RSS
peaked at 2,571 MiB after loading, 4,266 MiB after expansion, and 5,118 MiB after
batch execution. Training throughput was 24.9 samples/second. Scaling that
single peak by the sample count gives about 8.1 GiB per million augmented
training samples, a planning estimate rather than a measured peak at that
size. The 70% RAM threshold is about 21.9 GiB on this host. The measurement and
input digests are in `training-rss-calibration/` in the local pilot run.

A fresh serial sizing run verified **100/100 arena games** across 50 seat-swap
pairs, at 87.9 games/hour. It achieved 64 visits on all 5,664 neural searches
with no fallbacks and zero outstanding inference requests. The separate
eight-game self-play preflight accepted all eight with no rejections, applied
121,863 leaf evaluations without errors or fallbacks, and drained both queues.
It ran at 7.8 games/hour and averaged 31.5 **new** visits per decision with the
64-visit cap and 10-second ceiling. Unlike the one-ply arena player, self-play
reuses the search tree. The exported `simulations` field includes inherited
visits: 3,849 of 3,895 roots reached 64 total visits, and the other 46 were
solved earlier. No decision reached the time ceiling. The results are in
`serial-fixed-visit-sizing/`.

At that self-play rate, 100 games would take about 13 hours, with roughly 18
hours as an upper planning estimate from the observed variation across the
eight games. That margin did not fit the original pilot window. D1 remains
open for representative self-play at a
qualified search budget at that point.

With the extended compute budget, a matched 12-game-per-setting self-play
trial compared one and two workers on identical setup seeds at the same
64-visit cap. Both arms completed all games, drained both queues, and reached
64 total root visits or solved early on every decision. Serial ran at 6.90
games/hour versus 6.16 for two workers; leaf p95 was 83 ms versus 90 ms. Two
workers handled more decisions on these seeds (8,436 versus 6,576), so this is
a measured game-throughput comparison, without a claim about equal search
work or strength.

**Mini D1 qualification (2026-12-31).** Serial self-play accepted 100/100
games in 16.63 hours (6.01 games/hour), including four labeled gameplay
timeouts. No game had an inference error or fallback. Both queues drained
after applying 2,002,478 leaf evaluations. At the 64-visit cap and 10-second
ceiling, 63,535 search roots reached the cap and 367 resolved early; none
remained unresolved below it. The run added 2,010,396 visits (33.6/s) and
recorded 17,119 duplicate positions among 63,902 decision rows. Prior/leaf
p95 was 17.8/82.5 ms and mean batch occupancy was 1.00/3.36. Game files and
their fresh allocations verified in `qualified-self-play-sizing/workers-1/`.

Plan for serial self-play and use the same serial 64-visit budget for both
arena competitors. At the measured rates, 500 neural self-play games alone
take about **83 host hours** and **1.46 GB** of JSON; 1,200 arena games take
about **14 host hours** at the measured 87.9 games/hour. These estimates
exclude bootstrap, training, confirmation and runtime margin. Even a single
500-game neural generation does not fit the remaining compute window.

### Mini value-target calibration (2026-12-30)

Both runs started from the verified Mini Gen1 weights and trained for two
epochs with the same seed, batch size 16, learning rate `1e-4`, and 32
serial profiling games. They used the same independently allocated 20-game
validation split (9,816 samples). The two epoch-2 checkpoints reloaded on CPU.

| Target | Training samples | Epoch-2 terminal-outcome Brier | Epoch-2 policy loss | Training time |
| --- | ---: | ---: | ---: | ---: |
| Blended | 40,518 | 0.23159 | 0.52232 | 56.7 min |
| Terminal only | 39,192 | 0.44971 | 0.52200 | 55.5 min |

The blended run had a lower Brier score; the aggregate policy losses were
similar. The terminal-only trainer omitted 1,326 rows without terminal targets
from a game that reached the turn cap, so this first comparison also measures
the effect of different training rows. Both runs' stage-level policy loss,
masked legal top-1, and pre-mask legal mass are in their `checkpoints/stats.jsonl`
files under `value-target-calibration-frozen-validation/` in the local pilot
run.

A wins-only control used the same 31 completed training games and 40,500
samples in both arms. After two epochs, the blended Brier score was **0.22474**
versus **0.54459** for terminal-only; validation policy loss was 0.52664 versus
0.52019. Sample-weighted legal top-1 was about 82% for both, and pre-mask legal
mass was 3.77% versus 3.33%. Each arm took about 56–57 minutes. Both checkpoint
manifests and training/validation memberships verified. The control supports
keeping blended targets for the next qualification run. Its artifacts are in
`value-target-calibration-wins-only/`. These calibrations do not establish
strength on their own.

### Mini three-generation training qualification (2026-12-31)

The blended-target run verified 24 games per replay generation and a separate
20-game frozen validation set. After sampling and rotations, the 79,446
training samples were 33,624 Gen0 (42.3%), 24,702 Gen1 (31.1%), and 21,120
Gen2 (26.6%); equal game caps gave unequal sample shares. The training games
recorded 601,212 applied leaf evaluations with no inference errors or fallbacks.

Training took 6.49 hours and stopped after epoch 7, five epochs without
improvement. The retained epoch-2 model reloaded on CPU and matched its
manifest (`d66ea999a372d2cc213e8f28fba134bc242453a1b87a773a7f6cf3bb5c745917`).
On 9,816 validation samples, it had loss 0.92137, terminal-outcome Brier
0.24202, and policy loss 0.50896. Sample-weighted masked legal top-1 was
84.68%, with 3.59% pre-mask legal mass. The full breakdown across 15 validation
stages, resolved config and checkpoint manifest are in
`three-generation-training-qualification/` in the local pilot run.

This verifies the Mini training settings. The checkpoint remains a training
artifact; no promotion or Phase 1 allocation was made.
