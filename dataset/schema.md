# Dataset schema (planned)

This folder is currently a placeholder. The goal is to store self-play trajectories for training a policy+value network.

## One-sample format

Store each sample as either:

- `.npz` per game/trajectory, or
- sharded `.npz` (recommended later), or
- Parquet/HDF5 (optional).

Minimal per-sample fields:

- `board`: `int8[H,W]` values in `{WHITE=0, BLACK=1, EMPTY=2, OUT_OF_BOUND=4}`
- `turn`: `int8` in `{WHITE=0, BLACK=1}`
- `policy`: `float32[A]` where `A = H*W + 1` (last index is NULL_MOVE)
- `value`: `float32` in `[-1, 1]` from the **current player** perspective

## Endgame-optimal dataset (implemented)

The generator produces ~1k full self-play games. For most of the game it plays
a cheap heuristic (to diversify openings/middlegames). When the game reaches the
last `N` remaining empty tiles (default `N=10`), it switches to an **exact**
minimax/negamax solve to terminal (including pass/null-move handling), and
stores training samples for each of those endgame positions.

Outputs are split by **side-to-move**:

- `dataset/endgame_white_*.npz.gz`: samples where `turn == WHITE`
- `dataset/endgame_black_*.npz.gz`: samples where `turn == BLACK`

### Stored arrays in each `.npz.gz`

- `x`: `float32[n, C, H, W]` where `C=5` matches `hexothello_ai.encoding.board_encoder.encode_position()`
- `board`: `int8[n, H, W]` raw board values (same constants as C)
- `turn`: `int8[n]` (0=WHITE, 1=BLACK)
- `policy`: `float32[n, A]` one-hot optimal action from minimax solve
- `value`: `float32[n]` exact terminal score-difference normalized to `[-1,1]`

The files are gzip-compressed to keep storage small and streaming-friendly.

Optional fields:

- `legal_mask`: `uint8[A]`
- `game_id`, `move_index`
- `final_winner` (`int8`)

## Note on legality

Legality is always computed by the authoritative C rules exposed via `hexothello_rules`.
No Python reimplementation.
