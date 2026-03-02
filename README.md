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

A larger run:

```bash
poetry run python -m hexothello_ai.dataset.full_game_generator \
  --out dataset_full_v5 \
  --games 100 \
  --workers 2 \
  --shard-games 25 \
  --endgame-empties 10 \
  --mcts-sims 96 \
  --mcts-leaf-eval rollout \
  --mcts-rollout-max-plies 80 \
  --record-every 1
```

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