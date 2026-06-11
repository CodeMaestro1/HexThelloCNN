# Daedalus

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![Poetry](https://img.shields.io/badge/Poetry-%233B82F6.svg?style=for-the-badge&logo=poetry&logoColor=0B3D8D)
![Ubuntu](https://img.shields.io/badge/Ubuntu-E95420?style=for-the-badge&logo=ubuntu&logoColor=white)

## Introduction
This project was created as part of the course *Autonomous Agents* at the Technical University of Crete.
It implements a HexThello (Othello variant) player called **Daedalus**, using CNN-based evaluation.
It is based on previous work by Ioannis Skoulakis (TUC).

## Prerequisites
- Linux
- Python 3.10–3.12 (Python 3.12 recommended)
- Poetry
- Build prerequisites (Ubuntu/Debian):
  - `sudo apt update`
  - `sudo apt install -y build-essential python3.12-dev`

## Setup (Poetry)
This repo uses a root-level Poetry environment (in-project `.venv/`).
The actual rules bridge + Python package live in `cnn_client/` and are installed into that Poetry venv via `pip`.

1) Create the Poetry env + install dependencies

```bash
# Optional (recommended on Ubuntu/Debian): make Poetry use Python 3.12
# poetry env use python3.12

poetry install
```

2) Build/install the authoritative rules bridge + Python package

```bash
poetry run python -m pip install -e cnn_client
```

3) (Optional) Install ML dependencies for training/inference

```bash
poetry install --with ml
poetry run python -m pip install -e cnn_client
```

Note: the `ml` group is configured to install **CPU-only** PyTorch by default.
If you have an NVIDIA GPU and want CUDA acceleration, install a CUDA-enabled PyTorch wheel (example for CUDA 11.8):

```bash
nvidia-smi
```

For a GTX 1080 Ti, CUDA 11.8 wheels are usually a good default.

```bash
poetry run python -c "import torch; print('cuda_available', torch.cuda.is_available())"
poetry run python -m pip uninstall -y torch
poetry run python -m pip install --index-url https://download.pytorch.org/whl/cu118 torch
poetry run python -c "import torch; print('cuda_available', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
```

If you ever see `ModuleNotFoundError: No module named 'hexothello_ai'`, make sure you're running inside Poetry:

```bash
poetry env info --path
poetry run python -c "import sys; print(sys.executable)"
poetry run python -m pip install -e cnn_client
```

## Usage
Depending on what you want to do:
1. Generate a dataset
2. Train a model
3. Play with Daedalus (GUI + server + CNN client)

### Generate a dataset
Generate a dataset of full games (MCTS for opening/midgame + exact solver labels in the last N empties):

Small smoke test:

```bash
poetry run python -m hexothello_ai.dataset.full_game_generator \
  --out dataset_full_smoke \
  --games 5 \
  --workers 1 \
  --shard-games 5 \
  --endgame-empties 10 \
  --mcts-sims 96 \
  --mcts-leaf-eval rollout
```

A larger run (recommended: `cnn` leaf-eval bootstrapped from the latest checkpoint, plus a small
MCTS temperature for game diversity):

```bash
HEXOTHELLO_MODEL_PATH=models/my_model.pt \
poetry run python -m hexothello_ai.dataset.full_game_generator \
  --out dataset_full_v6 \
  --games 500 \
  --workers 4 \
  --shard-games 25 \
  --endgame-empties 10 \
  --mcts-sims 96 \
  --mcts-leaf-eval cnn \
  --mcts-temperature 0.3 \
  --record-every 1
```

Notes:
- `--mcts-leaf-eval rollout` (uniform priors + random playouts) is only useful for a first
  bootstrap when no usable checkpoint exists; `cnn` is much stronger after that.
- `--mcts-temperature 0` makes self-play near-deterministic (low dataset diversity); `0.1–0.5`
  samples from the MCTS visit distribution instead.
- `--color-swap-augment` now defaults to off: the encoding is already color-canonical
  (side-to-move always in channel 0), so the swap produced exact duplicate samples.

Outputs (in the `--out` directory):
- `fullgame_white_*.npz.gz`
- `fullgame_black_*.npz.gz`
- `fullgame_resume_state_w*.json` (one per worker, if `--resume` is used)
- `dataset_manifest.json` (single file with the dataset generation settings)

If you generated datasets before `dataset_manifest.json` existed, you can backfill it from the resume-state files:

```bash
poetry run python -m hexothello_ai.tools.backfill_dataset_manifest --dir dataset_full_s96_temp=01
```

### Train a model
Train HexCNN using dataset shards (supports both `endgame_*.npz.gz` and `fullgame_*.npz.gz` shards):

```bash
poetry run python -m hexothello_ai.train.train_hexcnn \
  --device auto \
  --data-dir dataset_full_v5 \
  --epochs 10 \
  --batch-size 256 \
  --channels 64 \
  --blocks 6 \
  --norm batch \
  --dropout 0.1 \
  --scheduler cosine \
  --weight-decay 1e-4 \
  --cache-shards 1 \
  --num-workers 2 \
  --persistent-workers \
  --save-path models/my_model.pt
```

Notes:
- Use `--device cuda` to force CUDA (will error if CUDA PyTorch is not installed).
- If you get DataLoader warnings/errors, start with `--num-workers 0` and scale up.
- `--color-swap-aug` now defaults to off. The old default swapped the input planes while
  keeping policy/value labels unchanged, which trained the model on wrong labels (a correct
  color swap would need a negated value and a remapped policy). Leave it off.

Tip: every training checkpoint saved by `train_hexcnn` includes:
- `args` (training CLI args)
- `dataset_meta` (copied from `<data-dir>/dataset_manifest.json` when present; otherwise inferred from resume-state files)

To inspect a checkpoint quickly:

```bash
poetry run python - <<'PY'
import torch
ckpt=torch.load('models/my_model_last.pt', map_location='cpu', weights_only=False)
print('leaf_eval:', ckpt.get('dataset_meta',{}).get('generator',{}).get('mcts_leaf_eval'))
print('data_dir:', ckpt.get('args',{}).get('data_dir'))
PY
```

### Evaluate a model

Two complementary tools. Fit-to-label metrics from training (`val_optimal_top1`) measure how
well the net memorizes its dataset, **not** playing strength — use these instead for promotion
decisions.

**1) Arena (head-to-head, the promotion gate).** Plays games directly through the compiled
rules module (no server needed), with randomized openings so deterministic agents don't replay
the same game. Games run in color-swapped pairs from identical openings to cut variance.

```bash
# Candidate vs previous best — promote only if the verdict says A is stronger
poetry run python -m hexothello_ai.tools.arena \
  --agent-a cnn-mcts --model-a models/candidate.pt \
  --agent-b cnn-mcts --model-b models/best.pt \
  --games 100 --opening-plies 6

# Sanity floor: should crush random/greedy
poetry run python -m hexothello_ai.tools.arena \
  --agent-a cnn-mcts --model-a models/candidate.pt \
  --agent-b greedy --games 50
```

Agent types: `random`, `greedy` (max flips), `heuristic` (shallow alpha-beta over the
client.c evaluation), `cnn-policy` (raw argmax, no search), `cnn-mcts` (mirrors runtime).
Output includes a 95% Wilson confidence interval; "no significant difference" means you need
more games or the candidate isn't better. `--json-out results.json` for logging.

To test against the real Rookie (`client.c` at full depth), use the server flow:
`./server -p 6002 -g 100 -s` in one terminal, then `./client -i 127.0.0.1 -p 6002 -r` and
`poetry run ./cnnClient` in two others. `-s` swaps colors each game; `-r` enables Rookie's
stochastic tie-break so games differ. Count `WHITE WON!`/`BLACK WON!` lines in server output.

**2) Solver agreement (cheap, deterministic regression check).** Builds a fixed suite of
positions near the endgame, solves them exactly, and measures how often the config picks a
provably optimal move plus how well the value head tracks the exact result. Keep `--seed`
fixed so checkpoints are comparable.

```bash
# Raw policy head
poetry run python -m hexothello_ai.tools.eval_solver_agreement \
  --mode policy --model models/candidate.pt --n-positions 100 --empties 12

# Full MCTS as used at runtime
poetry run python -m hexothello_ai.tools.eval_solver_agreement \
  --mode mcts --leaf-eval cnn --model models/candidate.pt --sims 96
```

Reports `policy_agreement` (top move in the solver's optimal set), `value_sign_match`, and
`value_pearson`. Reference point: `models/hexcnn_mct_v5_fast_cnn_2k.pt` scores ~0.20 / 0.60 /
0.28 on the default suite (trained before the MCTS sign fix and color-swap removal).

There is also `hexothello_ai.tools.verify_mcts_sign`, a one-shot check that the MCTS PUCT
selection sign agrees with the exact solver (regression test for a fixed bug).

### Training pipeline (iterate)

```text
1. GENERATE  dataset with the current best checkpoint (cnn leaf-eval, temperature 0.3)
2. TRAIN     a candidate on it (use --norm batch or group; default 'none' trains poorly)
3. GATE      candidate vs best in the arena (100 games); also run eval_solver_agreement
4. PROMOTE   only if the arena verdict favors the candidate; then go to 1
```

### Play with Daedalus
If you want the GUI, you typically need **two** terminals (GUI server + CNN client).
If you don't need the GUI, you can skip the GUI server.

Terminal A (GUI server):

```bash
make
./guiServer
```

If everything is OK, it prints:

```text
Listening to port: 6002...
```

Terminal B (CNN client):

```bash
make cnnClient
poetry run python -m pip install -e cnn_client
HEXOTHELLO_MODEL_PATH=models/my_model.pt poetry run ./cnnClient
```

Runtime policy (opening/midgame vs endgame):
- Opening/midgame: MCTS search (set by `HEXOTHELLO_MCTS_SIMS`, default 96)
- Endgame: exact minimax solver for the last N empties (set by `HEXOTHELLO_ENDGAME_EMPTIES`, default 10)

Useful env vars:
- `HEXOTHELLO_ENDGAME_EMPTIES=10` (switch point)
- `HEXOTHELLO_ENDGAME_SOLVER=1` (enable/disable minimax endgame solver)
- `HEXOTHELLO_SOLVER_CACHE=50000` (LRU cache entries for the minimax solver)
- `HEXOTHELLO_MCTS_SIMS=96` (MCTS simulations in opening/midgame)
- `HEXOTHELLO_MCTS_TEMPERATURE=0.0` (default: deterministic; if >0, sample from MCTS visit policy for diversity)
- `HEXOTHELLO_SAMPLE_SEED=0` (seed for any sampling; set for reproducibility)

MCTS tuning (opening/midgame):
- `HEXOTHELLO_MCTS_LEAF_EVAL=cnn` (default) or `rollout` or `material`
  - If your dataset was generated with `--mcts-leaf-eval rollout`, try `HEXOTHELLO_MCTS_LEAF_EVAL=rollout` at runtime to match it.
- `HEXOTHELLO_MCTS_ROLLOUT_MAX_PLIES=80` (only when `HEXOTHELLO_MCTS_LEAF_EVAL=rollout`)
- `HEXOTHELLO_MCTS_ROLLOUTS_PER_LEAF=1` (only when `HEXOTHELLO_MCTS_LEAF_EVAL=rollout`)