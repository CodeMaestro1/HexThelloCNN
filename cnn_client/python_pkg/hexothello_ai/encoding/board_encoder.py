from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from ..utils.rules import color_to_cchar as _color_to_cchar
from ..utils.rules import color_to_int as _color_to_int
from ..utils.rules import optional_hexothello_rules, require_hexothello_rules

rules = optional_hexothello_rules()


# Constants mirror global.h
WHITE = 0
BLACK = 1
EMPTY = 2
OUT_OF_BOUND = 4
NULL_MOVE = -50

DEFAULT_BOARD_SIZE = 15


H = int(getattr(rules, "ARRAY_BOARD_SIZE", DEFAULT_BOARD_SIZE))
W = int(getattr(rules, "ARRAY_BOARD_SIZE", DEFAULT_BOARD_SIZE))
ACTIONS = H * W + 1

def action_index(r: int, c: int) -> int:
    return r * W + c


def action_to_move(a: int) -> Tuple[int, int]:
    if a == ACTIONS - 1:
        return (int(getattr(rules, "NULL_MOVE", NULL_MOVE)), 0)
    return (a // W, a % W)


def _board_to_numpy(pos: Any) -> np.ndarray:
    """Get the board as int8[H,W] from the authoritative C struct."""
    r = require_hexothello_rules()
    # Provided by pybind11 binding; returns a copy (H*W bytes).
    return r.board_numpy(pos).astype(np.int8, copy=False)


def legal_mask_from_rules(pos: Any, color: int) -> np.ndarray:
    r = require_hexothello_rules()
    mask = np.zeros((ACTIONS,), dtype=np.bool_)
    legal = r.legal_moves(pos, _color_to_cchar(color))
    for r, c in legal:
        mask[action_index(r, c)] = True
    if len(legal) == 0:
        mask[ACTIONS - 1] = True
    return mask


def encode_position(pos: Any, color: int) -> np.ndarray:
    """Encode into (C,H,W) float32.

    Channels:
    0: current player stones
    1: opponent stones
    2: empty (playable)
    3: out-of-bound
    4: turn plane (1 if pos.turn==color)

    No legality in Python. If you want legality as an input plane, obtain it
    via `legal_mask_from_rules()` (still computed by C) and append it.
    """
    board = _board_to_numpy(pos)
    r = require_hexothello_rules()

    cur = int(color)
    opp = 1 - cur

    x = np.zeros((5, H, W), dtype=np.float32)
    x[0] = (board == cur).astype(np.float32)
    x[1] = (board == opp).astype(np.float32)
    # Prefer rule constants if available; otherwise use global.h mirrors.
    empty_v = int(getattr(r, "EMPTY", EMPTY))
    oob_v = int(getattr(r, "OUT_OF_BOUND", OUT_OF_BOUND))
    x[2] = (board == empty_v).astype(np.float32)
    x[3] = (board == oob_v).astype(np.float32)
    x[4, :, :] = 1.0 if _color_to_int(pos.turn) == cur else 0.0
    return x


def encode_board(board: np.ndarray, turn: int, color: int) -> np.ndarray:
    """Encode from a raw int8[H,W] board plus turn.

    This is the path used by a C/C++ client that embeds Python and passes arrays.
    """
    board = np.asarray(board, dtype=np.int8)
    h, w = board.shape
    if h != w:
        raise ValueError(f"board must be square (H==W), got {board.shape}")

    cur = int(color)
    opp = 1 - cur

    empty_v = int(getattr(rules, "EMPTY", EMPTY))
    oob_v = int(getattr(rules, "OUT_OF_BOUND", OUT_OF_BOUND))

    x = np.zeros((5, h, w), dtype=np.float32)
    x[0] = (board == cur).astype(np.float32)
    x[1] = (board == opp).astype(np.float32)
    x[2] = (board == empty_v).astype(np.float32)
    x[3] = (board == oob_v).astype(np.float32)
    x[4, :, :] = 1.0 if int(turn) == cur else 0.0
    return x
