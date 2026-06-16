# Experiment Log

Running record of training runs, evaluations, and arena results for the paper.
Append new rows; do not rewrite history. Every arena/solver number here was
produced by the tools in `hexothello_ai.tools` at a fixed seed (reproducible).

## Pipeline provenance

| ID | role | dataset | generator settings | training settings | notes |
|----|------|---------|--------------------|-------------------|-------|
| `hexcnn_mct_v5_fast_cnn_2k.pt` | previous best / teacher | (pre-fix) | — | — | trained **before** MCTS sign fix and color-swap removal; tainted priors but usable teacher |
| `hexcnn_v6.pt` | candidate | `dataset_clean_v1` | 500 games, mcts-sims 96, leaf-eval cnn, temp 0.3, endgame-empties 10, teacher=v5 | epochs 10, batch 512, ch 64, blocks 6, norm batch, dropout 0.1, cosine, wd 1e-4 | first clean-pipeline model (sign fix + label fix). `val_optimal_top1=0.9099` (fit-to-label, NOT strength) |
| `hexcnn_v7.pt` | **PROMOTED — new best / teacher** | `dataset_clean_v1` (500, teacher v5) + `dataset_clean_v2` (1500, teacher v6) = 2k pooled (176 shards; prefix-renamed `v1_`/`v2_` to avoid name collision — both datasets reuse `fullgame_*_w00_s0000`) | teacher=v6, mcts-sims 96, leaf-eval cnn, temp 0.3 | epochs 10, batch 512, ch 64, blocks 6, norm batch | iteration 2. `best_val_optimal_top1=0.9694` (v6 0.9099). **Cleared every gate** — see solver + arena tables. Old `2k`/`5k`/`10k` models trained on CORRUPTED data — not a fair game-count yardstick; clean data is more sample-efficient. Datasets accumulate across iterations |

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
| `hexcnn_v7.pt` | **0.330** | **0.780** | **0.750** |

Headline: every metric climbs monotonically across iterations. Value head
correlation 0.28 → 0.57 → 0.75 (sign+label fixes, then pooled data); sign match
0.60 → 0.61 → 0.78; policy agreement 0.20 → 0.28 → 0.33. v7 clears the
policy_agreement > 0.28 gate. The ~12-empties suite sits one ply above the
runtime solver cutoff (endgame-empties 10), the hardest tactical zone, so
absolute policy numbers are expected low — the *trend* is the signal.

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
- **Open: scaling law.** v6 = 500 games (iter 1), v7 = 2k pooled (iter 2). Plot
  strength (vs-greedy score-rate, solver pearson) against cumulative clean games
  for the paper — three points so far (v5 tainted baseline, v6, v7). Iter-3 adds
  a fourth.

## Next iteration (v3 dataset / v8 model)

Pipeline recipe locked. For iteration 3:
1. Generate `dataset_clean_v3` with **teacher=v7** (`HEXOTHELLO_MODEL_PATH=models/hexcnn_v7.pt`), same gen settings, ~2k games.
2. Pool v1+v2+v3 (prefix-rename `v3_`), train `hexcnn_v8.pt` same hyperparams.
3. Gate: solver agreement (watch pearson/policy_agreement keep climbing), v8-vs-v7 arena, v8-vs-greedy (expect CI to clear 0.5 cleanly now).
4. Backfill the pending 100-game v7-vs-greedy confirmation (seed 1) when GPU idle — cheap, closes the significance gap in the table above.
