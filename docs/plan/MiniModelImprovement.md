# Improving two-player Mini

The fixed-64-visit Gen1 benchmark won 35 of 100 games against greedy. It won
23/50 from seat 1 and 12/50 from seat 2. Across the 50 seat-swapped boards it
won both games on 6 boards, split 23, and lost both on 21. Descriptive 95%
intervals from resampling whole board pairs are 26–44% for the overall win rate
and 4–40 percentage points for the seat gap. This was a sizing arena;
the result keeps the larger-map gate closed. D2 has a verified checkpoint, but
the training qualification did not measure its full-game strength. It also
does not beat Gen1's recorded validation loss (0.92137 vs. 0.91450 on the same
frozen split).

The source measurements are `serial-fixed-visit-sizing/arena-1/results.json`,
`models/gen1_checkpoints/stats.jsonl`, and
`three-generation-training-qualification/` under the serial pilot run.
The arena interval uses 10,000 resamples of the 50 board pairs.

## What the replay says

- **The aggregate policy metric is dominated by forced decisions.** On the
  frozen split, 5,400 of 9,696 rotated policy samples had just one legal
  action. They provide no policy gradient under the legal-only softmax. D2's
  masked top-1 drops from **84.68% to 65.43%** on the 4,296 samples with a
  choice. For build/trade choices it scores **64.18%**; always ending the turn
  matches the visit leader or ties it **74.77%** of the time on those same
  rows. This exposes the bias of the teacher agreement metric. It does not
  establish which moves win games. Report multi-action metrics separately for
  setup, bank trades, builds, and end turn. Low pre-mask legal mass is not by
  itself a strength diagnosis: C# renormalizes over legal actions.
- **Setup has little independent supervision.** Mini has one initial settlement
  and road per seat. The D2 training set has 144 settlement decisions from 72
  boards, expanded to 864 samples by rotation. Sampling retained 81 of 144 road
  decisions before rotation. In the 24 Gen1 pilot games used by D2, seat 1 had
  24 legal settlement sites but gave a visit to only 1.21 on average. In the
  24 capped-64 Gen2 games the average rose to 3.88 of 24.
  The runs differ in more than the visit cap; the comparison shows limited
  coverage in both, not the causal effect of doubling visits.
- **The search can reinforce its first evaluated move.** Unvisited edges start
  at zero in `src/Kjarni/MCTS/Algorithm.fs`; a first visit can raise an edge's
  value to around 0.5. With a uniform prior over 24 sites and exploration
  constant √2, an unvisited site's bonus is at most about 0.47 in a 64-visit
  search. A visited site can therefore remain ahead even if another site is
  better. Real priors and values vary. Compare root-action coverage and win
  rate before attributing the result to the network architecture.

### Checkpoint comparison on the frozen split

All three checkpoints were evaluated on the same rotated validation samples.
Top-1 columns exclude forced decisions and count a tie with the teacher's visit
leader as correct. Brier is against terminal game outcomes; lower is better.

| Checkpoint | Choice top-1 (4,296) | Build/trade choice top-1 (1,974) | Terminal Brier (9,816) | Normal-play Brier (9,444) |
| --- | ---: | ---: | ---: | ---: |
| Gen0 | 70.74% | 72.59% | 0.27876 | 0.27111 |
| Gen1 | 66.20% | 64.89% | 0.23531 | 0.22570 |
| D2 | 65.43% | 64.18% | 0.24202 | 0.23275 |

Gen0 most closely matches the policy targets, which came from non-neural
search; Gen1 best predicts the terminal result. D2 improves first-settlement
agreement over Gen1 (50.42% vs. 37.92%) without a measured gain in the
placement-only screen below. Keep Gen0 as a policy reference and Gen1 as the
value reference when testing guidance modes. These results do not rank the
checkpoints by win rate.

## Placement-only development screen

Each arm used the same 16 fresh boards with seat swaps. The focal player used
the listed setup strategy and greedy for normal play; the opponent used greedy
throughout. The setup families were disjoint from the sizing arena, frozen
validation, and the checked training exports. Both neural arms reached 64
visits for each of the two setup choices in every game.

| Focal setup | Wins / 32 | Seat 1 | Seat 2 | Change vs. greedy setup (paired 95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Greedy control | 16 | 13/16 | 3/16 | — |
| Gen1 + search | 16 | 10/16 | 6/16 | 0 pp (−18.75 to +18.75) |
| D2 + search | 15 | 10/16 | 5/16 | −3.13 pp (−18.75 to +12.50) |

The paired setup screen shows no clear overall advantage for either checkpoint.
Greedy also exhibited a large first-seat advantage on these boards, so the
larger arena's seat gap cannot be attributed to the neural model alone. The
placement result makes normal play and value guidance the next places to
isolate. It does not rule out a setup improvement.

All 96 games in the warmed screen were valid; the neural arms had no fallback
or queue failures, and both inference queues drained. The first, cold attempt
lost a game to the inference guardrail and is excluded in full. Both attempts
are preserved in the local run's `diagnostics/mini-placement-screen*` directories.

## Order of experiments

1. **Separate the model from the search.** Run Gen1 and the retained D2
   checkpoint against the same frozen greedy player on fresh, seat-swapped
   boards. Hold the 64-visit budget, depth, timing, exploration, rules, and
   information access fixed. Add `nn-one-ply-main-game` against greedy to
   complement the placement-only screen. If needed, use prior-only and
   value-only on the same development boards; prior-only uses score-based leaf
   evaluation at depth zero rather than neural values. At the measured serial
   arena rate, two 32-game full-game arms cost about 44 minutes before warm-up
   and runtime margin. Use this size to screen, not to decide promotion.
2. **If setup is weak, test wider search before retraining.** Keep the checkpoint
   and setup visit cap fixed and give each legal setup action an initial visit
   before normal PUCT. Compare opening strength against greedy and log root
   coverage. If it helps, use that search as a teacher in a matched training
   trial on new boards and test the resulting models on separate boards.
   Rotations augment a board but do not add independent outcomes.
3. **If normal play is weak, put policy weight on consequential choices.** With
   the same train split, initialization, batch schedule, and blended value
   target, change only how policy rows are weighted. Keep forced rows for the
   value head; balance multi-action policy rows with a legal build or bank
   trade against other choice rows, keeping the aggregate policy-loss weight
   fixed. Use a matched arena to decide whether to retain the change.

Use the development results to choose a single candidate for the existing
[arena contract and larger-map gate](RepositoryReviewExecution.md#arena-contract-c6).
Stay on Mini until a predeclared confirmatory match clears the **strictly
greater than 50%** greedy win threshold and the existing promotion conditions
are met.

## Active Mini development allocation

- **Checkpoint and guidance screen:** 16 fresh seat-swap pairs per arm. Compare
  Gen1 and D2 during normal play and through the full game. Compare Gen1
  combined, prior-only, and value-only in normal play; include Gen0 prior-only
  as a policy reference and greedy-versus-greedy as the seat control. Use one
  serial worker, the frozen greedy opponent, and the same 64-visit cap. Record
  actual visits, per-seat wins, paired board intervals, and inference failures.
- **Paired training experiment:** two epochs per arm, with the same Gen1
  initialization, 24 games per replay generation, 20 frozen validation games,
  blended value targets, shuffle seed, and batch size. Compare uniform policy
  weighting with `balanced-build-trade`. Select checkpoints using the same
  unweighted validation loss and audit sample membership and checkpoint digests.
- **Candidate screen:** use a second fresh 16-pair schedule to measure both
  trained arms and the frozen Gen1 reference during normal play, against greedy.
  Compare the candidate with the control on paired boards. This allocation
  provides development evidence only; it cannot clear the larger-map or
  promotion gate.

### Checkpoint screen: combined guidance

Each arm completed all 32 games on the same 16 fresh seat-swap pairs. Every
neural search reached 64 visits, with no inference failures or fallbacks and
both queues drained. The phase-only arms used greedy for setup.

| Checkpoint and scope | Wins / 32 | Seat 1 | Seat 2 | 64-visit searches |
| --- | ---: | ---: | ---: | ---: |
| Gen1, normal play | 12 | 10/16 | 2/16 | 2,525 |
| D2, normal play | 10 | 8/16 | 2/16 | 3,268 |
| Gen1, full game | 11 | 9/16 | 2/16 | 1,968 |
| D2, full game | 2 | 0/16 | 2/16 | 2,388 |

D2 was 6.25 percentage points behind Gen1 in normal play (descriptive paired
95% interval: −28.13 to +15.63) and 28.13 points behind in the full game
(−46.88 to −9.38). On these same boards, adding D2's setup to its normal play
reduced its win rate by 25 points (−43.75 to −6.25). The earlier placement-only
screen used greedy after setup; its result does not generalize to D2 handling
both phases. Retain Gen1 as the reference and keep candidate comparisons in
normal play until there is evidence to justify a full-game follow-up.

### Checkpoint screen: guidance modes

These normal-play arms shared the same boards and used greedy setup. Times
exclude warm-up. Paired intervals resample complete board pairs.

| Checkpoint and guidance | Wins / 32 | Seat 1 | Seat 2 | Total visits | Time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gen1 combined | 12 | 10/16 | 2/16 | 161,600 | 41.2 min |
| Gen1 prior-only | 14 | 9/16 | 5/16 | 270,464 | 75.1 min |
| Gen1 value-only | 14 | 11/16 | 3/16 | 169,024 | 37.0 min |
| Gen0 prior-only | 11 | 7/16 | 4/16 | 242,944 | 56.4 min |

Gen1 prior-only and value-only each gained 6.25 percentage points over
combined, with intervals of −12.50 to +28.13 and −15.63 to +28.13,
respectively. Gen0 prior-only was 9.38 points behind Gen1 prior-only
(−28.13 to +6.25). No guidance change is supported by this screen. Gen1
value-only is the cheaper single-head candidate for a follow-up.

All 256 games in the checkpoint screen were valid. Routing matched the
configured modes and both queues drained with no failures. The original
postprocessor flagged both prior-only arms because it treated every prior
request as a root search. Prior-only also requests priors below the root.
The audit verified the raw games and allocations, routing, and total visits;
exact per-root visit parity remains unverified for the single-head arms. The
original output and separate audit are preserved in
`diagnostics/mini-checkpoint-screen/` under the local pilot run.

### Build/trade weighting: training results

Both two-epoch runs used the same 79,446 training samples and 9,816 frozen
validation samples. Their checkpoint digests, resolved settings, and split
membership verified. The uniform control exactly reproduced D2's weights.
The weighted arm gave 10,506 build/trade choice rows a weight of 1.1593 and
13,854 other choice rows a weight of 0.8792, preserving total choice weight.

| Policy row weighting | Best epoch | Validation loss | Terminal Brier | Build/trade choice top-1 |
| --- | ---: | ---: | ---: | ---: |
| Uniform control | 2 | 0.92137 | 0.24202 | 64.18% |
| Balanced build/trade | 2 | 0.92467 | 0.24566 | 63.37% |

The balanced weighting did not improve the audited validation metrics. The
candidate screen will test whether it nonetheless helps against greedy. The
training runs took 2.09 and 2.07 hours, respectively, and their artifacts are
in `diagnostics/mini-policy-ablation/` under the local pilot run.

### Build/trade weighting: candidate arena

All three arms used greedy setup and combined guidance in normal play. The
audit found that one of the 16 scheduled board families was in the Gen0 model's
training manifest. Gen0 is an ancestor of all three checkpoints. The original
96 games are preserved; the held-out comparison excludes both games from that
board in every arm. The other 15 families were disjoint from the checked
training, validation, and prior development schedules.

| Checkpoint | Held-out wins / 30 | Seat 1 | Seat 2 | Full schedule wins / 32 |
| --- | ---: | ---: | ---: | ---: |
| Frozen Gen1 | 12 | 9/15 | 3/15 | 14 |
| Uniform control | 10 | 5/15 | 5/15 | 12 |
| Balanced build/trade | 5 | 2/15 | 3/15 | 6 |

On the held-out pairs, balanced weighting lost **16.67 percentage points**
against the uniform control (descriptive paired 95% interval: −30.00 to
−3.33), and 23.33 points against Gen1 (−43.33 to −3.33). The full schedule
gives the same direction. Keep uniform weighting and the frozen Gen1
reference. These are development results; no candidate was promoted.

The audit verified the three checkpoint digests, the benchmark binary, and
the schedule. All 96 games were valid with no draws, timeouts, or inference
failures. The three arms performed 3,013, 3,998, and 4,141 root searches,
respectively, all at 64 visits. Prior and leaf routing matched combined
guidance and both queues drained. The raw results and held-out audit are in
`diagnostics/mini-policy-ablation/arena/` under the local pilot run.

**Next one-factor test:** keep Gen1 and greedy setup fixed and compare
value-only with combined guidance in normal play. Record completed root
searches independently of prior requests and verify 64 visits per root in
both arms. Check setup-family disjointness against the full checkpoint
lineage before play. At the measured rates, 32 seat-swap pairs per arm would
cost about 2.6 serial hours before warm-up and runtime margin. This is a
development test of guidance, with no new training required.

The follow-up allocates 32 board pairs per arm. It probes canonical setup
families before neural play and excludes any family in the frozen Gen0/Gen1
lineage, validation, or previous development arena inputs. Benchmark JSON now
reports `searchesByNewVisits`, a histogram of the new visits completed per
search. Forced moves that bypass search are not counted. These two arms
disable tree reuse, so 64 new visits means 64 total visits at every root.

### Gen1 guidance follow-up (2027-01-01)

Both arms played greedy on the same 32 fresh seat-swapped Mini boards, using
greedy setup and the frozen Gen1 checkpoint for normal play. The audit verified
the benchmark binaries and model digest, and checked that the board families
were disjoint from the Gen0/Gen1 training lineage, frozen validation, and the
listed prior development arenas.

| Guidance | Wins / 64 | Seat 1 | Seat 2 | Searches at 64 visits | Arena time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Combined | 31 (48.44%) | 20/32 | 11/32 | 4,425 | 54.3 min |
| Value-only | 30 (46.88%) | 18/32 | 12/32 | 3,884 | 46.0 min |

Value-only was **1.56 percentage points behind** combined (descriptive paired
95% interval: **−15.63 to +12.50**). It finished 15.3% faster on this schedule
and performed fewer searches. This is a fixed-visit result; it does not
establish a strength difference or an equal-time advantage. Both queues
drained without failures, routing matched the two configurations, and all
128 games were valid with no draws, timeouts, or fallbacks. The allocation,
preflight probe, and audit are in `diagnostics/mini-guidance-follow-up/`.

Retain combined guidance as the Gen1 reference. The next strength experiment
should change the teacher's search signal rather than repeat the unsuccessful
policy reweighting. Start with a fixed-64 development ablation that gives each
legal setup action an initial visit before normal PUCT. Keep the checkpoint,
normal-play guidance, and greedy opponent fixed; record setup action coverage
and paired full-game wins. Use the changed search to generate training labels
only if it gives a useful competitive signal. The two-player Mini gate remains
closed.

### Opening coverage development allocation

Compare `nn-one-ply` and `nn-one-ply-cover-setup` against greedy on the same
32 fresh Mini board pairs, with Gen1 and combined guidance throughout.
During setup only, the candidate prioritizes eligible root actions without a
completed visit. It uses the same search budget and selection score within
that group, then resumes ordinary search once each action has been visited.
The audit checks the 64-visit histogram and legal versus visited setup actions
before comparing paired full-game wins.

### Opening coverage result (2027-01-01)

| Gen1 setup search | Wins / 64 | Seat 1 | Seat 2 | Visited / legal setup actions | 64-visit searches | Arena time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 34 (53.13%) | 22/32 | 12/32 | 1,598/1,598 | 4,347 | 53.6 min |
| First visit before revisit | 34 (53.13%) | 22/32 | 12/32 | 1,598/1,598 | 4,348 | 53.8 min |

The winner was the same in every matched game. Both arms covered all legal
setup placements by visit 64: 1,408 settlement and 190 road actions per arm.
First-visit ordering did not improve coverage or win rate at this budget.
Keep default Gen1 search and do not generate training labels with this change.

The audit matched the model and benchmark binaries, confirmed that all 32
board families were disjoint from the frozen Gen0/Gen1 training lineage,
validation, and prior development schedules, and verified all 128 games.
There were no draws, timeouts, fallbacks, or queue failures. The schedule,
per-game coverage, and paired audit are in `diagnostics/mini-opening-coverage/`.

Gen1's 34/64 is a development result; it does not clear the confirmatory Mini
gate. The next one-factor development test can vary the full-game visit cap
(64 vs. 128) with Gen1 and combined guidance fixed. Measure win rate and time
on fresh pairs before spending compute to generate higher-budget teacher data.

### Visit-budget development allocation

The paired screen uses 32 fresh Mini boards per arm. The focal player is frozen
Gen1 with combined guidance throughout, against the same greedy opponent on
both seats. The only change is the visit cap (64 or 128); both arms use the
same 10-second decision ceiling and disable tree reuse. Preflight checks both
checkpoint generations, frozen validation, and prior development boards for
setup-family overlap. Audit per-search visit histograms, failures, per-seat
wins, paired win differences, and wall time before interpreting the result.

If the 128-visit arm shows a useful paired gain without inference failures,
qualify a small matched teacher-data pilot at 64 and 128 visits on identical
training setup seeds, time the two workloads, and test the resulting models
at the same inference budget. More search at play time is not evidence that
the weights improved. If the screen is inconclusive, retain 64 visits and
the frozen checkpoint; do not generate a full new self-play batch from it.
Any finalist must face a separate, predeclared confirmation on fresh two-player
Mini boards. Do not combine these development games with that allocation.

### Visit-budget result (2027-01-01)

| Gen1 visit cap | Wins / 64 | Seat 1 | Seat 2 | Searches at the exact cap | Arena time |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 | 24 (37.50%) | 17/32 | 7/32 | 4,178 | 50.6 min |
| 128 | 27 (42.19%) | 19/32 | 8/32 | 3,887 | 95.5 min |

The paired gain at 128 visits was **4.69 percentage points** (descriptive
board-paired 95% interval: **−9.38 to +18.75**). It took **1.89×** as long,
and neither arm beat greedy on this allocation. This is insufficient evidence
to justify a higher-budget teacher pilot. Keep 64 visits and frozen Gen1 as
the reference. No new teacher games or checkpoints were produced.

The audit matched the model, binaries and resolved benchmark settings, and
verified all 32 setup families were disjoint from the frozen training lineage,
validation, and prior development allocations. All 128 games were valid with
no draws, timeouts, fallbacks or inference queue failures. Every search hit its
assigned cap. Artifacts and the paired audit are in `diagnostics/mini-visit-budget/`.

For a future model-quality experiment, change the opponents that supply the
training positions rather than raising the visit budget: compare homogeneous
Gen1 self-play with Gen1 playing frozen greedy on matched new seeds and seats.
Keep the teacher search, replay size, value-target settings and evaluation
budget fixed. This tests whether training covers the decisions that matter
against the gate opponent. Use a distinct held-out development schedule for
the comparison and another fresh allocation for confirmation.

### Opponent-source development pilot

Use 10 fresh two-player Mini setup families, each with the designated Gen1
teacher in both seats. Play 20 games per arm, serially: Gen1 self-play and
Gen1 versus frozen benchmark greedy. Use matched setup and environment seeds
and the qualified Gen1 teacher settings (combined guidance, a 64-total-visit
cap, default setup search, tree reuse, and the same exploration settings).
Check the canonical families against both checkpoint generations' complete
training memberships, frozen validation, prior development arenas, and the
capacity games before generation. Record the model, rules, source and binary
digests and preserve raw replay files, including any failed attempts.

Only positive-visit policy rows from the designated Gen1 seat with a valid
value target enter the new replay. Greedy moves remain in the raw game with
zero search visits. Within each matched board, seat and total-VP bucket,
sample the smaller available row count in both arms without replacement,
then apply the same training and symmetry settings. Audit seeded replay,
new and total root visits, solved roots, inference failures, queue drain,
and generation time before fitting. Train two epochs from frozen Gen1 with
uniform policy weighting, blended value targets, the same 48 older replay
games, and the same 20-game validation split. Check the effective sample
count is equal before comparing the models.

Screen both checkpoints and frozen Gen1 in full games against frozen greedy
on 16 fresh seat-swapped pairs with a common 64-visit cap. Verify that the
arena families are disjoint from training, validation and past development
allocations. Compare raw wins by seat and whole-board paired differences;
use the screen to decide whether either recipe merits further development.
The screen does not supply confirmatory games or authorize promotion.

#### First self-play batch audit (2027-01-02)

The first 10 self-play games were accepted in 107.4 minutes (6 wins from
seat 1, 4 from seat 2). Seeded replay verified all 6,887 legal moves.
Of the corresponding search roots, 6,838 reached 64 total visits and 49
solved early. The roots contained 438,791 total visits, of which 216,741
were newly searched. The games recorded no inference errors or fallbacks.

The runner stopped after this batch because its audit treated every server
queue cancellation as a failure. Search cleanup explicitly cancels unused
prior requests. The server reported 3,706 such cancellations, zero pending
requests in either queue, and zero rejects, expirations, failures, or leaf
cancellations. Preserve the original counters and reuse the audited games.
The recovery runner reports prior cleanup separately and retains the other
queue and per-game gates, with the same allocations, models, and binaries.

#### First matched seat audit (2027-01-02)

The 10 Gen1-versus-greedy games with Gen1 in seat 1 matched the audited
self-play games' setup seeds and canonical families. Gen1 won five. This
was teacher-data generation, with exploration enabled. Seeded replay
verified all 5,993 legal moves; the 3,094 greedy moves carried no search
visits. Of the 2,899 Gen1 roots, 2,879 reached 64 total visits and 20 solved
early, for 184,592 total visits and 157,895 new visits. Both queues drained
with no failures, rejects, expirations, or leaf cancellations; 1,495 prior
requests were cancelled during cleanup. No games were discarded.

The mixed batch took 77.9 minutes versus 107.4 minutes for self-play on
these seeds. Matching within each board's total-VP buckets leaves 1,346
eligible seat-1 policy rows per arm before trainer sampling and symmetry
expansion. Seat-2 generation is required before fitting either model.

#### Generation complete (2027-01-02)

All 40 scheduled games were accepted and all 24,748 legal moves replayed.
Self-play had 19 wins and one labeled turn-limit timeout. With exploration
enabled, Gen1 won 8/20 against greedy (5/10 in seat 1, 3/10 in seat 2).
These are teacher-game outcomes, separate from the held-out screen.

| Replay source | Searches at 64 total visits | Solved below 64 | Total visits | New visits | Generation time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Self-play | 12,703 | 91 | 814,968 | 401,288 | 200.0 min |
| Gen1 vs. greedy | 5,604 | 22 | 359,004 | 311,725 | 153.8 min |

The 6,328 greedy moves carried zero search visits. All batches had zero
game-level inference errors or fallbacks; both server queues drained with
zero rejects, expirations, failures, or leaf cancellations. The server
logged 9,855 explicit prior cleanup cancellations across the two server
lifetimes. The audit verified raw and derived export digests against the
frozen allocation, source, rules, model, and binary identities.

Matching left 2,683 new policy rows per arm before trainer sampling (1,346
for seat 1 and 1,337 for seat 2). The existing VP sampler selects 11,649 rows
in each arm, for 69,894 samples after symmetry expansion. It selects 635
pilot rows in self-play and 628 in the greedy-opponent arm, with a corresponding
seven-row difference in the common replay counts. The final sample budgets
match; the final replay composition is slightly different. Training started
with the same 48 older replay games and the frozen 9,816-sample validation set.

#### Matched fits complete (2027-01-02)

| Replay source | Epoch 1 validation loss | Epoch 2 validation loss | Retained epoch | Fit time |
| --- | ---: | ---: | ---: | ---: |
| Self-play | 0.91613 | 0.95471 | 1 | 97.0 min |
| Gen1 vs. greedy | 0.94529 | 0.92872 | 2 | 96.2 min |

Both completion manifests verified, including identical training sample
counts, fit settings, initialization and frozen validation membership.
The candidate checkpoint digests begin `637f56b2de44` (self-play) and
`e3f5e7b3498a` (Gen1 vs. greedy). The arena preflight selected 16 distinct
board families, disjoint from the training lineage and frozen validation.
The lower validation loss favors self-play; only the held-out games can
show whether either checkpoint improves play against greedy.

#### Arena at the compute cutoff (2027-01-02)

The serial job stopped at the authorized 08:31:11 UTC cutoff. The frozen
Gen1 reference completed its 16 seat-swapped pairs against greedy: **13/32
wins (40.6%)**, with **9/16** from seat 1 and **4/16** from seat 2. All 32
games were valid and all 1,436 searches used exactly 64 new visits. Both
queues drained without errors. The arm took 17.7 minutes. The board-bootstrap
one-sided 95% lower bound for its gain over 50% was −21.9 percentage points.

The self-play checkpoint recorded 31/32 games, comprising 15 complete pairs
and one game of the last pair. It won 9 of those 31 recorded games (6/16 from
seat 1 and 3/15 from seat 2). The saved records show 2,933 searches at exactly
64 new visits, with 39.4 minutes of recorded game time and no recorded failed
attempts. The final result and inference-queue snapshots were never written.
The greedy-opponent checkpoint's arena arm had not started. These partial
records are preserved in `diagnostics/mini-opponent-source-recovery/arena/`
alongside `cutoff-audit.json`; no between-checkpoint paired estimate is reported.

The pilot produced two verified checkpoints but did not complete the
opponent-source comparison. Retain frozen Gen1 as the reference. The
confirmatory Mini win-rate gate remains unmet, and Phase 1 remains unallocated.

#### Arena resumed (2027-01-02)

After the compute deadline was lifted, the serial arena resumed on the
original 16 seat-swapped pairs with the same checkpoint digests, binaries,
rules, and 64-visit budget. The completed frozen Gen1 arm is reused. Run
all 32 self-play checkpoint games again to obtain a complete inference
audit, then run the 32 greedy-opponent checkpoint games. The 31 interrupted
games remain in the original directory. New results and paired estimates go
under `diagnostics/mini-opponent-source-finish/`.

#### Completed opponent-source result (2027-01-02)

| Checkpoint | Wins / 32 | Seat 1 | Seat 2 | Searches at 64 | Arena time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen Gen1 | 13 (40.6%) | 9/16 | 4/16 | 1,436 | 17.7 min |
| Self-play fit | 9 (28.1%) | 6/16 | 3/16 | 3,012 | 40.8 min |
| Greedy-opponent fit | 7 (21.9%) | 4/16 | 3/16 | 2,357 | 29.1 min |

Greedy-opponent replay trailed matched self-play by **6.25 percentage points**
(95% board-paired bootstrap interval **−21.88 to +9.38**). Relative to frozen
Gen1, the differences were **−12.50 pp** (self-play, **−37.50 to +9.38**) and
**−18.75 pp** (greedy-opponent, **−37.50 to 0.00**). All 96 games were valid,
with no draws, timeouts or inference failures. The exact visit histograms,
seat schedules, rules and model/binary identities matched the design, and
both queues drained in every arm. Keep frozen Gen1; this pilot does not
support more training on the same mixed-opponent recipe.

### Greedy-prior development screen

Test whether greedy action preferences and Gen1 value estimates work better
together. On 32 new seat-swapped Mini pairs against frozen greedy, compare
Gen1's standard combined guidance to the same search using the existing
greedy prior (75% greedy action plus 25% uniform over legal actions). Hold
the Gen1 leaf evaluator, 64-visit cap, full-game search and all other search
limits fixed. Verify that the candidate applies local priors without remote
policy calls and that both arms still use neural leaf evaluations. Audit
exact visits, failures, runtime and whole-board paired wins. Check setup
families against frozen validation, the full checkpoint training lineages
and all earlier development schedules. Treat any improvement as an indication
for further Mini development, with confirmation on a separate allocation.

#### Greedy-prior result (2027-01-02)

| Gen1 policy source | Wins / 64 | Seat 1 | Seat 2 | Searches at 64 | Arena time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neural prior | 28 (43.75%) | 18/32 | 10/32 | 4,300 | 56.0 min |
| Local greedy prior | 26 (40.63%) | 17/32 | 9/32 | 3,957 | 47.4 min |

Greedy prior minus neural prior was **−3.13 percentage points** (95%
board-paired interval **−14.06 to +7.81**). The local-prior arm took 15.4%
less arena time but did not improve wins. Retain neural combined guidance;
this result does not justify training a new teacher from the local prior.

The audit verified all 32 families against the frozen training lineages,
validation and earlier schedules. All 128 games were valid and both queues
drained without errors. The candidate applied local priors with zero remote
policy calls; both arms used Gen1 neural leaf values. The artifacts and paired
audit are in `diagnostics/mini-greedy-prior/`.

### Value-target checkpoint screen

Test the existing wins-only [`blend` and `terminal-only` calibration fits](../pipeline.md#mini-value-target-calibration-2026-12-30)
against frozen greedy and compare both with frozen Gen1. The two fits started
from the same Gen1 checkpoint, used the same 40,500 training samples and
9,816 validation samples, and differed only in the value target. Freeze the
checkpoints selected by the calibration trainer. Use 32 fresh seat-swapped
pairs and the same full-game neural combined guidance at 64 visits for all
three arms. Audit canonical setup-family disjointness, model and binary
digests, per-seat and paired wins, inference queues, achieved visits, and
runtime. This tests whether a difference in validation calibration translates
to full-game play without generating any new labels.

#### Value-target result (2027-01-02)

| Checkpoint | Wins / 64 | Seat 1 | Seat 2 | Searches at 64 | Arena time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen Gen1 | 23 (35.94%) | 15/32 | 8/32 | 4,349 | 54.2 min |
| Blended-value fit | 28 (43.75%) | 19/32 | 9/32 | 3,243 | 40.7 min |
| Terminal-only fit | 12 (18.75%) | 5/32 | 7/32 | 5,303 | 64.2 min |

Blended minus Gen1 was **+7.81 pp** (95% board-paired interval **−4.69 to
+18.75**). Terminal-only minus blended was **−25.00 pp** (**−39.06 to
−10.94**); terminal-only minus Gen1 was **−17.19 pp** (**−28.13 to −4.69**).
All 192 games were valid at exactly 64 visits per search, with both inference
queues drained and no reported failures. The audit matched rules, checksums,
and all 32 held-out families against the frozen lineages, validation and past
development. Keep blended value targets and frozen Gen1 as the reference.

#### Blended-value replication allocation

Repeat just the blended fit and frozen Gen1 against greedy on **64 new
seat-swapped pairs per arm**, with the same frozen checkpoints, search and
64-visit budget. Freeze this schedule before play and preflight against the
training lineages, validation and all earlier development boards, including
the value-target screen. Compare raw wins, per-seat results, whole-board
bootstrap intervals and runtime. Nominate the blended fit for a separately
sized confirmation only if it wins strictly more than half its games, shows
a positive paired lower bound against Gen1, and neither seat falls by more
than five percentage points versus Gen1. Keep replication results separate
from the earlier screen and from confirmatory evidence.

#### Blended-value replication result (2027-01-02)

| Checkpoint | Wins / 128 | Seat 1 | Seat 2 | Searches at 64 | Arena time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen Gen1 | 55 (42.97%) | 42/64 | 13/64 | 7,420 | 90.8 min |
| Blended-value fit | 49 (38.28%) | 34/64 | 15/64 | 6,743 | 87.5 min |

The paired change was **−4.69 pp** (95% board-paired bootstrap interval
**−16.41 to +7.03**). Seat 1 fell by 12.50 pp and seat 2 gained 3.13 pp.
The blend fit missed all three nomination criteria. Do not nominate it for
confirmation; retain frozen Gen1. All 256 games were valid at exactly 64
visits per search. The audit verified lineage and validation disjointness,
identities, and drained inference queues without failures. The replication
artifacts are in `diagnostics/mini-blend-replication/`.

### Search-depth development screen

With frozen Gen1, compare one-ply and two-ply neural search against frozen
greedy on 32 new seat-swapped Mini pairs. Two-ply search can expand one
additional game action before the neural value cutoff. Keep combined
guidance, the 64-visit cap, the 10-second ceiling, and disabled tree reuse
fixed. Verify actual visits and below-root prior activity in the two-ply
arm. Audit game and inference failures, distinguish explicit prior cleanup
from errors, and report seat-balanced wins, paired uncertainty, and cost.
Use a fresh, separately sized allocation for any confirmatory test.
