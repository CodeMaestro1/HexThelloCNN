# HexThello CNN Client – Architecture & Integration Plan

This document is the **single source of truth** for the CNN client’s design, rules integration, and the Python package layout.

## 0) Quick summary (what matters)

Key constraint:
- **All rule validation and state transitions remain in C** (`board.c` / `board.h`).
- Python provides **policy/value evaluation** and optionally **MCTS**, but never re-implements rules.

Repo layout (relevant parts):
- `cnn_client/bridge.cpp`: pybind11 bindings exposing the authoritative C rules to Python.
- `cnn_client/python_pkg/hexothello_ai/`: Python-side inference/training code.
   - `encoding/board_encoder.py`: board → tensor input + action mapping.
   - `model/hex_cnn.py`: Hex-neighborhood CNN (policy + value).
   - `mcts/mcts.py`: PUCT-style MCTS driven by the policy/value function.

Build notes:
- The C server/client build via `make` (see root `makefile`).
- The Python package + compiled extension (`hexothello_rules`) builds via editable install:
   - `poetry run python -m pip install -e cnn_client`
- `hexothello_rules` is a **compiled Python extension** (e.g. `.so` on Linux). It will not appear as a `.py` file.
- Inference without MCTS can work from the C-provided legality mask alone; MCTS expansion requires `hexothello_rules`.

For end-to-end “how to run”, see the root `README.md`.

## 1) High-level architecture

```
            +-------------------+
            |   Existing Server |
            |  server.c         |
            |  (authoritative)  |
            +---------+---------+
                      |
               existing protocol
                      |
    +-----------------+------------------+
    |                                    |
+---+------------------+        +--------+-------------------+
| Existing Rule Client  |        | New CNN-Based Client      |
| client.c              |        | cnnClient (new)           |
| (search/heuristics)   |        | (CNN policy/value, MCTS)  |
+-----------+-----------+        +------------+--------------+
            |                                 |
            |                                 |
            v                                 v
   +------------------+              +------------------------+
   | Authoritative C  |              | Python ML stack        |
   | rules + state    |              | - Hex-CNN (policy+V)   |
   | board.c/board.h  |<--pybind11-->| - optional MCTS        |
   +------------------+              +------------------------+

Legend:
- The server enforces legality globally.
- The **C client** maintains its local `Position` and applies moves using `doMove()`.
- The CNN/MCTS proposes actions; legality is checked using the same C rules.
```

**Design rule**: Python never implements legality / flips / turn rules. Python queries C via pybind11.

## 2) Concrete module structure

Implemented scaffold (this repo):

```
cnn_client/
  bridge.cpp                     # pybind11 bindings to C rules
  pyproject.toml                 # python build for extension + python_pkg
  README.md
  python_pkg/hexothello_ai/
    __init__.py
    ai_interface.py              # C-facing API: rank_actions(), select_move()
    encoding/board_encoder.py    # Position->tensor + action indexing
    model/hex_cnn.py             # Hex-neighborhood CNN
    mcts/mcts.py                 # MCTS stub (PUCT)

dataset/                          # placeholder for self-play/training data
  .gitkeep
  schema.md
```

Future (optional) additions:

- `cnn_client/cnnClient.cpp`: a C++ executable that uses existing `comm.c` protocol code and embeds Python (pybind11) to call `hexothello_ai.ai_interface.select_action_from_c()`.

## 3) Board representation (C → Python)

### Authoritative in-memory state

C uses:

- `Position` in [board.h](board.h):
  - `char board[ARRAY_BOARD_SIZE][ARRAY_BOARD_SIZE]` (with `OUT_OF_BOUND` marking non-hex cells)
  - `int score[2]`
  - `char turn`

### Python tensor encoding

We encode into channels shaped `(C, H, W)` where `H=W=ARRAY_BOARD_SIZE`.

Recommended channels (minimal, stable):

- `P` = current-player stones (1 where board == current_player)
- `O` = opponent stones (1 where board == opponent)
- `E` = empty playable (1 where board == EMPTY)
- `B` = out-of-bound mask (1 where board == OUT_OF_BOUND)
- `T` = turn plane (all 1s if `turn == current_player` else all 0s)
- optional `L` = legal-move mask from C (1 on legal moves for current player)

**Important**: even if we include `L` as an input plane, **legal move generation is computed by C**.

Implementation note: the current scaffold exports the board from C via `hexothello_rules.board_numpy(pos)`.

### Action space

Define a fixed action index:

- `a = r * ARRAY_BOARD_SIZE + c` for board moves
- plus one final action `a = ARRAY_BOARD_SIZE*ARRAY_BOARD_SIZE` for `NULL_MOVE`

So action count is `A = N*N + 1`.

### Invalid move masking

We always mask with C legality:

- Compute `legal_moves = rules.legal_moves(position, color)` in C.
- Convert to a boolean mask over the `A` actions.
- During inference, set logits for illegal actions to `-inf`.

If the model still outputs an illegal action (bug/NaN/etc.), the C client rejects it and asks Python again with an updated mask (or uses a ranked list).

## 4) Hex-CNN design

### Why square CNNs are invalid here

A hex grid has 6 neighbors and different symmetries than a square lattice. A naive 3x3 convolution mixes neighbors that are not adjacent on the hex board and introduces anisotropy.

### Implemented approach: 7-point hex neighborhood convolution

We implement a hex convolution layer using the 6 neighbor offsets already used by the C heuristic code:

Offsets:

- `(-1, 0)`, `(-1, +1)`, `(0, -1)`, `(0, +1)`, `(+1, -1)`, `(+1, 0)` plus center.

Layer definition:
$$y[i,j] = w_0 x[i,j] + \sum_{k=1}^{6} w_k x[i+\Delta r_k, j+\Delta c_k]$$

This is implemented efficiently via tensor shifts + weighted sum in PyTorch.

### Library choice

- **PyTorch** for model/training (widely supported, fast iteration).
- Custom hex convolution avoids relying on niche libs.

### Fallback strategy (if you want an external lib)

If available, you can swap the custom layer with:

- `hexagdly` (PyTorch hex convolution package)

If neither is available, a last-resort fallback is a masked square CNN + out-of-bound mask (still uses C legality), but it is **not preferred**.

## 5) pybind11 integration (critical)

### Exposed C APIs (authoritative)

From `board.c/board.h`:

- `initPosition(Position*)`
- `isLegal(Position*, row, col, color)` or `isLegalMove(Position*, Move*)`
- `doMove(Position*, Move*)`
- `canMove(Position*, color)`

Python-facing convenience wrappers:

- `legal_moves(Position, color) -> List[(r,c)]`
- `apply_move(Position, r, c, color) -> Position` (pure function)

### Marshaling strategy

- `Position` and `Move` are bound as pybind11 classes.
- Board is exported as a `numpy.ndarray` (int8) when needed.
- For training/self-play, we operate entirely through bound C functions (no Python rules).

### Call directions

- **C → Python**: the (new) CNN client calls `hexothello_ai.ai_interface.select_move(...)` to get an action proposal.
- **Python → C**: Python calls `hexothello_rules.legal_moves(...)` / `is_legal_move(...)` / `apply_move(...)` when masking or expanding MCTS nodes.

## 6) Training pipeline (stubbed but realistic)

### Dataset schema

Each training sample stores:

- `board`: `(15, 15)` int8 with {WHITE, BLACK, EMPTY, OUT_OF_BOUND}
- `turn`: int8 in {WHITE, BLACK}
- `policy`: `(A,)` float32 distribution over actions (from MCTS visit counts)
- `value`: float32 in [-1, 1] (final outcome from current player perspective)

See `dataset/schema.md`.

### Self-play generation

- Use Python driver that creates an initial `Position` via `rules.init_position()`.
- For each move:
  - get `legal_moves` via C
  - run MCTS (policy prior + value)
  - pick move by temperature schedule
  - apply move via C `apply_move`
- Save trajectories into `dataset/`.

## 7) Inference flow (step-by-step)

1. Server sends `NM_NEW_POSITION` → C client receives `Position` via existing `comm.c`.
2. Server sends `NM_REQUEST_MOVE`.
3. C client computes `legal_moves` using `canMove()` / `isLegal()`.
4. C client calls Python:
   - passes encoded board + legal mask
   - Python runs CNN (optionally MCTS) and returns either:
     - best action index, or
     - a ranked list of candidate moves.
5. C client validates the chosen move using `isLegalMove()`.
   - if illegal: reject, penalize/mask, and resample.
6. C client sends the final legal `Move` via `sendMove()`.
7. C client applies move locally with `doMove()`.

## 8) Incremental milestones

1. **Python stub + random policy**
   - Python returns random action; C filters to first legal.
2. **Hex-CNN inference (untrained)**
   - Run forward pass + masking, still mostly random.
3. **CNN + MCTS**
   - Add PUCT tree search driven by CNN priors/value.
4. **Self-play + dataset generation**
   - Generate `dataset/*.npz`, train loop.

---

## Assumptions / TODOs

- The new `cnnClient` executable will reuse the existing C protocol code (`comm.c`).
- Building pybind11 on Windows may require WSL2/MinGW due to `unistd.h` usage.
- A “null move” is represented by `Move.tile[0] = NULL_MOVE`.
