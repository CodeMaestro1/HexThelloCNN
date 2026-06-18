# Experiment Log

Running record of training runs, evaluations, and arena results for the paper.
Append new rows; do not rewrite history. Every arena/solver number here was
produced by the tools in `hexothello_ai.tools` at a fixed seed (reproducible).

## Pipeline provenance

| ID | role | dataset | generator settings | training settings | notes |
|----|------|---------|--------------------|-------------------|-------|
| `hexcnn_mct_v5_fast_cnn_2k.pt` | previous best / teacher | (pre-fix) | — | — | trained **before** MCTS sign fix and color-swap removal; tainted priors but usable teacher |
| `hexcnn_v6.pt` | candidate | `dataset_clean_v1` | 500 games, mcts-sims 96, leaf-eval cnn, temp 0.3, endgame-empties 10, teacher=v5 | epochs 10, batch 512, ch 64, blocks 6, norm batch, dropout 0.1, cosine, wd 1e-4 | first clean-pipeline model (sign fix + label fix). `val_optimal_top1=0.9099` (fit-to-label, NOT strength) |
| `hexcnn_v7.pt` | iteration-2 best (superseded by v8) | `dataset_clean_v1` (500, teacher v5) + `dataset_clean_v2` (1500, teacher v6) = 2k pooled (176 shards; prefix-renamed `v1_`/`v2_` to avoid name collision — both datasets reuse `fullgame_*_w00_s0000`) | teacher=v6, mcts-sims 96, leaf-eval cnn, temp 0.3 | epochs 10, batch 512, ch 64, blocks 6, norm batch | iteration 2. `best_val_optimal_top1=0.9694` (v6 0.9099). **Cleared every gate** — see solver + arena tables. Old `2k`/`5k`/`10k` models trained on CORRUPTED data — not a fair game-count yardstick; clean data is more sample-efficient. Datasets accumulate across iterations |
| `hexcnn_v8.pt` | **PROMOTED — new best / teacher** | v1 (500, t=v5) + v2 (1500, t=v6) + `dataset_clean_v3` (2000, teacher v7) = 4k pooled (336 shards = 48+128+160; prefix-renamed `v1_`/`v2_`/`v3_`) | teacher=v7, mcts-sims 96, leaf-eval cnn, temp 0.3 | epochs 10, batch 512, ch 64, blocks 6, norm batch | iteration 3. `best_val_optimal_top1=0.9771` (val_acc 0.671). **Sweeps every gate with significance**: solver policy_agreement 0.39 / pearson 0.81; beats v7 70–30 *sig*; beats greedy 71–29 *sig* (CI 0.615–0.790 clears 0.5 — formal stamp on the greedy win) |

## Code fixes baked into the clean pipeline

- **MCTS PUCT sign fix** (`mcts/mcts.py:98`): `score = -float(ch.q()) + float(u)`.
  Child Q is stored in the child's to-play perspective (backup negates), so
  selection must negate it. Verified: buggy sign picked a solver-optimal move
  1/30 (3.3%, ≈ random); fixed sign 19/30 (63.3%).
- **Color-swap augmentation removed** (trainer + generator). Trainer swapped
  ch0/ch1 while keeping policy+value labels → trained on corrupted labels (a
  valid swap needs negated value + remapped policy). Generator's swap+re-encode
  produced bit-identical duplicates. Both default off now.

## Solver agreement (cheap, deterministic; seed=42, 100 positions @ ~12 empties)

`eval_solver_agreement --mode mcts --leaf-eval cnn --sims 96`

| model | policy_agreement | value_sign_match | value_pearson |
|-------|-----------------:|-----------------:|--------------:|
| `hexcnn_mct_v5_fast_cnn_2k.pt` | 0.20 | 0.60 | 0.28 |
| `hexcnn_v6.pt` | 0.28 | 0.61 | 0.57 |
| `hexcnn_v7.pt` | 0.330 | 0.780 | 0.750 |
| `hexcnn_v8.pt` | **0.390** | 0.750 | **0.807** |

Headline: metrics climb across iterations. Value head correlation
0.28 → 0.57 → 0.75 → 0.81 (sign+label fixes, then pooled data); policy agreement
0.20 → 0.28 → 0.33 → 0.39. Sign match plateaued ~0.75–0.78 (v8 dipped 3/100,
noise — decisive-position count varies per model). v8 value head near-saturated.
The ~12-empties suite sits one ply above the runtime solver cutoff
(endgame-empties 10), the hardest tactical zone, so absolute policy numbers are
expected low — the *trend* is the signal.

## Arena: head-to-head (cnn-mcts both sides unless noted)

Reproducible: `tools.arena`, color-swapped paired games from shared random
openings, Wilson 95% CI. "Significant" = CI excludes 0.5.

| A | B | games | openings | seed | A wins | B wins | draws | A score-rate | 95% CI | A mean score diff | verdict |
|---|---|------:|---------:|-----:|-------:|-------:|------:|-------------:|--------|------------------:|---------|
| `hexcnn_v6.pt` | `hexcnn_mct_v5_fast_cnn_2k.pt` | 100 | 6 | 0 | 57 | 43 | 0 | 0.570 | 0.472–0.663 | +7.72 | no significant difference (CI includes 0.5) |
| `hexcnn_v6.pt` | greedy (max-flips) | 50 | 6 | 0 | 25 | 25 | 0 | 0.500 | 0.366–0.634 | -2.30 | no significant difference |
| `hexcnn_mct_v5_fast_cnn_2k.pt` | greedy (max-flips) | 50 | 6 | 0 | 24 | 26 | 0 | 0.480 | 0.348–0.615 | -6.18 | no significant difference |
| `hexcnn_v7.pt` | `hexcnn_v6.pt` | 100 | 6 | 0 | 67 | 33 | 0 | **0.670** | 0.573–0.754 | +14.67 | **A significantly stronger** (CI excludes 0.5) |
| `hexcnn_v7.pt` | greedy (max-flips) | 50 | 6 | 0 | 31 | 19 | 0 | **0.620** | 0.482–0.741 | **+17.94** | direction clear, CI just includes 0.5 (31/50) — confirm at 100 games |
| `hexcnn_v8.pt` | `hexcnn_v7.pt` | 100 | 6 | 0 | 70 | 30 | 0 | **0.700** | 0.604–0.781 | +12.91 | **A significantly stronger** |
| `hexcnn_v8.pt` | greedy (max-flips) | 100 | 6 | 0 | 71 | 29 | 0 | **0.710** | 0.615–0.790 | **+15.74** | **A significantly stronger** (CI clears 0.5 — formal stamp on the greedy win) |
| `hexcnn_v8.pt` (sims 96) | heuristic depth-3 (Rookie proxy) | 30 | 6 | 0 | 8 | 22 | 0 | 0.267 | 0.142–0.444 | -24.07 | **B significantly stronger — v8 LOSES** |
| `hexcnn_v8.pt` (sims 192) | heuristic depth-3 (Rookie proxy) | 30 | 6 | 0 | 8 | 22 | 0 | 0.267 | 0.142–0.444 | -18.53 | **B significantly stronger** |
| `hexcnn_v8.pt` (sims 256) | heuristic depth-3 (Rookie proxy) | 30 | 6 | 0 | 9 | 21 | 0 | 0.300 | 0.167–0.479 | -19.43 | **B significantly stronger** |
| `hexcnn_v8.pt` (sims 96, endgame-empties 12) | heuristic depth-3 (Rookie proxy) | 30 | 6 | 0 | 9 | 21 | 0 | 0.300 | 0.167–0.479 | -22.20 | **B significantly stronger** — extending solver reach 10→12 didn't help |

**CRITICAL: greedy was a weak baseline.** The real target is Rookie =
`client.c` alpha-beta (depth 3–7); the arena `heuristic` agent uses the *same
eval*. v8 beats greedy 0.71 but LOSES to heuristic-depth-3 at 0.267. The
self-play ladder (v6→v7→v8) measured self-improvement, not absolute strength
vs a tactical searcher. **Sims is not the lever** — 96→256 (2.7× search) moved
score-rate only 0.267→0.300 (CI noise), wins 8→9; score diff narrowed
-24→-19 (search helps at the margin, can't flip games). Greedy never punished
shallow tactics; Rookie/heuristic does. Note: depth-3 is Rookie's *low* end —
real Rookie runs up to depth 7, so the gap to the actual target is at least
this large. Next levers must raise absolute tactical strength, not search count.

**v7 broke the greedy ceiling.** Iteration 2 (pooled v1+v2, teacher v6)
validated the "more clean-pipeline iterations, not more sims" call. v7 vs greedy
swung -2.30 → +17.94 in mean score diff — the first model to *win* the matchup
(31–19), not tie. v7 beats v6 67–33 *with significance*. The score-rate CI vs
greedy (0.482–0.741) still grazes 0.5 at 50 games, so the formal significance
stamp needs the 100-game confirmation (seed 1) below — but the +17.94 board
margin and the significant v6 win make the strength gain unambiguous.

### Pending runs (fill in as they complete)

| A | B | games | seed | sims-a | A score-rate | CI | verdict |
|---|---|------:|-----:|-------:|-------------:|----|---------|
| `hexcnn_v6.pt` | `hexcnn_mct_v5_fast_cnn_2k.pt` | 100 | 1 | 96 | _pending_ | | confirmation batch; pool with seed-0 run |
| `hexcnn_v7.pt` | greedy (max-flips) | 100 | 1 | 96 | _pending_ | | significance confirmation — push CI off 0.5 (50-game run hit 0.620, CI grazed) |

Sims sweep result: `hexcnn_v6.pt` vs greedy at **sims=400** (seed 6, 50 games):
25–25, score-rate 0.500, CI 0.366–0.634, mean diff **-1.66** (vs -2.30 at
sims=96). 4× search budget barely moved it → **search lever exhausted; the
policy net is the ceiling.** More clean-pipeline iterations, not more sims.

## Open questions / flags

- **RESOLVED: v6≈v5≈greedy at 96 sims.** Both CNN models tie greedy, so it's
  the matchup + low search budget, not a v6 bug (confirmed: arena cnn-mcts is
  correctly wired — 96 sims, argmax over visits, CNN leaf eval, shared endgame
  solver). Root cause: 96 sims under-searches a 15×15 board, so play tracks a
  weak policy prior. Next: sims sweep (cheap) then more pipeline iterations.
- **Promotion call on v6:** despite tying greedy, v6 is the better *generator*
  for the next dataset — it beats v5 head-to-head and its value head is far
  better calibrated (pearson 0.28→0.57). Use v6 as teacher for
  `dataset_clean_v2` regardless of the greedy floor.
- **RESOLVED: greedy ceiling broken at iteration 2.** v7 (pooled v1+v2, teacher
  v6) is the first model to beat greedy (31–19, +17.94) and beats v6 with
  significance (67–33). Confirms the diagnosis: the policy net, not search
  budget, was the ceiling — more clean accumulated data fixed it. **v7 promoted
  to teacher.**
- **Promotion call on v7:** PROMOTED. Sweeps every axis — solver (all 3 metrics
  up, policy_agreement 0.33 clears gate), significant win vs v6, first greedy
  win. Use v7 as teacher for `dataset_clean_v3` (iteration 3).
- **RESOLVED + extended at iteration 3.** v8 (pooled v1+v2+v3, teacher v7)
  beats greedy *with significance* (71–29, CI 0.615–0.790) and beats v7 70–30
  *sig*. The greedy win is now formally stamped — the pending v7-vs-greedy
  100-game confirmation is moot (v8 supersedes it). **v8 promoted to teacher.**
- **Promotion call on v8:** PROMOTED. Sweeps every axis with significance.
  Use v8 as teacher for `dataset_clean_v4` (iteration 4) if continuing.

## Scaling law (for the paper)

Strength vs cumulative clean self-play games. Each iteration pools all prior
datasets and trains from scratch (same hyperparams), so the x-axis is total
clean games seen.

| model | iter | cumulative clean games | solver policy_agree | solver pearson | vs-greedy score-rate | beats prior teacher |
|-------|-----:|-----------------------:|--------------------:|---------------:|---------------------:|---------------------|
| `v5` (tainted) | 0 | — (corrupt data) | 0.20 | 0.28 | 0.480 (24–26) | baseline |
| `hexcnn_v6` | 1 | 500 | 0.28 | 0.57 | 0.500 (25–25, tie) | beats v5 57–43 (n.s.) |
| `hexcnn_v7` | 2 | 2 000 | 0.33 | 0.75 | 0.620 (31–19) | beats v6 67–33 *sig* |
| `hexcnn_v8` | 3 | 4 000 | 0.39 | 0.81 | 0.710 (71–29) *sig* | beats v7 70–30 *sig* |

Clean monotone trend on every column. Greedy floor crossed at iter 2 (v7),
made significant at iter 3 (v8). Value head approaching saturation (pearson
0.81); policy agreement still climbing — next gains likely policy-side.

## PIVOT: pure self-play plateaus below Rookie — inject tactical sparring data

**The greedy ladder was misleading.** Real target = Rookie (`client.c` alpha-beta
depth 3–7). Arena `heuristic` agent uses the *same eval*. v8 beats greedy 0.71
but **LOSES to heuristic-depth-3 at 0.267** (significant). Cheap levers both
dead: sims 96→256 → 0.267→0.300 (CI noise); endgame-empties 10→12 → 0.300, no
change. Diagnosis: pure self-play never exposes the net to a tactical alpha-beta
opponent, so its value head can't learn that a midgame position is lost to a
Rookie line, and its policy never sees those moves. The self-play ladder
(v6→v7→v8) measured *self-improvement*, not absolute strength.

**Fix (new code):** `full_game_generator --opponent heuristic --opponent-depth D`
adds a sparring path — cnn-mcts vs the heuristic, alternating colors. Labels:
heuristic's move → one-hot (imitation); cnn's move → MCTS π; endgame → solver.
**Value = true terminal outcome (MC return)** for every position, so the value
head calibrates against a real opponent (vs self-play `root.q()`). Output format
identical to self-play shards → pools + trains unchanged. Existing self-play path
untouched (`--opponent none` default). Validated locally (one-hot imitation rows
present, MC-return values symmetric across colors).

### Iteration 4 (v9 model) — tactical bootstrap
1. Generate `dataset_spar_v4`: **teacher=v8**, `--opponent heuristic --opponent-depth 4`, 2k games. (depth 4 = mid of Rookie's 3–7 range.)
2. Pool v1+v2+v3 self-play (4k) + `dataset_spar_v4` (2k) = 6k, **1/3 tactical** (prefix `s4_`). Train `hexcnn_v9.pt`, same hyperparams.
3. Gate — the bar is now **v9 vs heuristic depth-3** (v8 lost at 0.267; want this to climb toward/over 0.5), plus v9-vs-v8 and the real Rookie server flow (README:200) for the headline.
4. If v9 closes the heuristic gap, scale tactical weight (4k) and/or depth (5) next. If not, add net capacity (96ch/8blk).
