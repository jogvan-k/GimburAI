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

## Order of experiments

1. **Separate the model from the search.** Run Gen1 and the retained D2
   checkpoint against the same frozen greedy player on fresh, seat-swapped
   boards. Hold the 64-visit budget, depth, timing, exploration, rules, and
   information access fixed. Separately test `nn-one-ply-placement` and
   `nn-one-ply-main-game` against greedy to localize any deficit. If needed, use
   prior-only and value-only on the same development boards; prior-only uses
   score-based leaf evaluation at depth zero rather than neural values.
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
