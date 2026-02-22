from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import Any, List, Tuple

import numpy as np

from ..encoding.board_encoder import ACTIONS, W, action_index
from ..utils.rules import color_to_cchar as _color_to_cchar
from ..utils.rules import color_to_int as _color_to_int
from ..utils.rules import require_hexothello_rules as _require_rules


@dataclass(frozen=True)
class SolveResult:
    value_diff: int
    best_actions: Tuple[int, ...]


def _terminal_diff(pos: Any, perspective_color: int) -> int:
    """Terminal score difference from the perspective of `perspective_color`."""
    w, b = pos.score
    if int(perspective_color) == 0:
        return int(w) - int(b)
    return int(b) - int(w)


class EndgameSolver:
    """Exact endgame solver (negamax/minimax) over the remaining plies.

    This is intentionally simple and used when the number of empties is small
    (e.g. <= 10). It returns:
    - `value_diff`: exact terminal score diff from side-to-move perspective.
    - `best_actions`: one or more equally optimal actions.
    """

    def __init__(self, max_cache_entries: int = 50_000):
        self._r = _require_rules()
        self._max_cache_entries = int(max_cache_entries)
        self._cache: "collections.OrderedDict[bytes, SolveResult]" = collections.OrderedDict()

    def _key(self, pos: Any) -> bytes:
        b = self._r.board_numpy(pos)
        return b.tobytes() + bytes([_color_to_int(pos.turn) & 0xFF])

    def solve(self, pos: Any) -> SolveResult:
        key = self._key(pos)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached

        turn = _color_to_int(pos.turn)
        other = 1 - turn

        legal = self._r.legal_moves(pos, _color_to_cchar(turn))
        if len(legal) == 0:
            if not bool(self._r.can_move(pos, _color_to_cchar(other))):
                res = SolveResult(value_diff=_terminal_diff(pos, turn), best_actions=(ACTIONS - 1,))
                self._cache[key] = res
                self._cache.move_to_end(key)
                self._trim()
                return res

            next_pos = self._r.apply_null_move(pos)
            child = self.solve(next_pos)
            res = SolveResult(value_diff=-child.value_diff, best_actions=(ACTIONS - 1,))
            self._cache[key] = res
            self._cache.move_to_end(key)
            self._trim()
            return res

        best_val = -10**9
        best_actions: List[int] = []
        for (r0, c0) in legal:
            next_pos = self._r.apply_move(pos, int(r0), int(c0), _color_to_cchar(turn))
            child = self.solve(next_pos)
            val = -child.value_diff
            if val > best_val:
                best_val = val
                best_actions = [action_index(int(r0), int(c0))]
            elif val == best_val:
                best_actions.append(action_index(int(r0), int(c0)))

        if len(best_actions) == 0:
            best_actions = [ACTIONS - 1]

        res = SolveResult(value_diff=int(best_val), best_actions=tuple(int(a) for a in best_actions))
        self._cache[key] = res
        self._cache.move_to_end(key)
        self._trim()
        return res

    def _trim(self) -> None:
        if self._max_cache_entries > 0:
            while len(self._cache) > self._max_cache_entries:
                self._cache.popitem(last=False)


def best_action_from_solver(pos: Any, cache_entries: int = 50_000) -> int:
    """Convenience wrapper for one-shot usage."""
    solver = EndgameSolver(max_cache_entries=int(cache_entries))
    res = solver.solve(pos)
    return int(res.best_actions[0]) if len(res.best_actions) else int(ACTIONS - 1)
