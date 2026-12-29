# Mini phase-0 pilot

**B3 passed on 2026-12-29.** This qualifies execution of the self-play, training, reload, replay, and evaluation loop. The sanity arena does not qualify promotion or establish playing strength.

| Stage | Verified evidence |
| --- | --- |
| Gen0 bootstrap | 100/100 accepted, zero rejected; 156,768 training samples; two epochs; final validation loss 0.949817. |
| Frozen validation | 20/20 independently allocated games, zero rejected; 9,816 samples. Setup families are disjoint from training and the final arena. |
| Gen1 self-play and training | 100/100 accepted, zero rejected; 97 wins and three correctly labeled gameplay timeouts. 172,182 training samples, two epochs, final validation loss 0.914495. |
| Recorded replays | 20 exact traces, 12,613 legal transitions. Board setup, decision states, legal actions, sampled outcomes, and final results checked. |
| Final sanity arena | 40/40 valid, zero timeouts, invalid games or inference-related rejections. Ten board families, with seat swaps against random and greedy. Both inference queues drained. |

The Gen1 self-play run recorded 748,607 prior inferences and 844,331 applied leaf evaluations, with no inference errors, orphans or fallbacks. The arena recorded 6,402 prior batches and 75,843 leaf batches and took 2,086 seconds on CPU. The Gen1 player won 9/10 in each seat against random and 5/10 in seat 1 and 2/10 in seat 2 against greedy. Two games finished beyond 500 turns (633 and 703).

## Settings and run identity

- Mini two-player, rules `catan-finite-bank-discard-v1`, small FP32 model on loopback. Pilot seed `719731`; search cap 32 visits and 500 ms per decision. Two training epochs, batch size 16, one replay generation. The Gen1 retry ran one game and one pending leaf evaluation at a time.
- The final arena used the same rules and Gen1 weights, serial games, two CPU math threads, and exploration off. Before play it declared 1,500 turns and 30,000 actions per game using the benchmark limits from `8406ef0`. Its source was a copy of the frozen pilot source with only the benchmark-limit change. IDs and setup seeds did not overlap either failed arena allocation or the training and validation sets.
- The ten final arena setup seeds were `647184292`, `1196231518`, `1430254835`, `39200725`, `1665228284`, `599579910`, `894996651`, `1484708154`, `1640559732`, and `1557806820`.

| Artifact | SHA-256 |
| --- | --- |
| Frozen pilot source | `0fdd649a7f7f8b7faad27df26b3eae170e0a98e1faed582426b45d39a56ebf10` |
| Arena source | `8baa184ead276b2aaf518283b4e4cb7ae58ab8903490089c655897f4c277ca83` |
| Gen0 checkpoint / Gen1 teacher | `c0ae6410f0f1bc6aa5326a098f10d47f978420526d8366000ead007895add054` |
| Gen1 checkpoint | `158841cd43d2d3bc4f866ee8eb59c9485a5b28a93a205e7787a0d6bfec3062ce` |
| Final arena results | `7748c5a96c67f99c9912c6584939b0d52b92b91bcfeed59b8e8d887342ba6921` |

## Audit trail

The local run root is `/tmp/opencode/gimbur-mini-bootstrap-6r6kl2nk/`. The `retry-serial-pending1/` directory contains `phase0.json`, simulation and training manifests, and the final report, resolved benchmark config, schedule and attempt records under `sanity-extended/arena/`. The audited results match the manifest and all 40 persisted attempts, including seat assignments and winner labels. Both inference queues reported zero pending, rejected, cancelled, expired or failed requests. The arena's elapsed time is usable; its leaf queue-wait estimate is inconsistent with wall time and was excluded from performance interpretation.

Earlier failures remain separate: the initial Gen1 run stopped at 0 accepted and 6 rejected; the first arena had 29/40 valid with nine inference-related rejections and two gameplay timeouts; the serial retry had 38/40 valid with two gameplay timeouts and no inference-related rejections. No failed allocation or diagnostic game contributed to the passing arena.
