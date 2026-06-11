"""Verify the MCTS PUCT sign fix by comparing top-move overlap with the exact endgame solver.

Usage (from repo root, with hexothello_rules built):
    python -m hexothello_ai.tools.verify_mcts_sign [--n-positions N] [--sims S] [--empties E]

Methodology:
- Play N random games, collecting positions with ~E empties remaining.
- For each position run the exact EndgameSolver to get all optimal moves.
- Run MCTS (rollout leaf-eval, high sims) twice: once with ch.q() (bug), once with -ch.q() (fix).
- Report what fraction of top-moves land in the solver's optimal set for each variant.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..utils.rules import (
    color_to_cchar,
    color_to_int,
    require_hexothello_rules,
)
from ..solve.endgame_solver import EndgameSolver
from ..mcts.mcts import MCTS, Node
from ..encoding.board_encoder import ACTIONS, legal_mask_from_rules


def _rollout_value(pos: Any, perspective_color: int, rng: np.random.Generator, r: Any) -> float:
    """Fast random playout to terminal."""
    p = pos
    for _ in range(300):
        turn_i = int(color_to_int(p.turn))
        other = 1 - turn_i
        can_cur = bool(r.can_move(p, color_to_cchar(turn_i)))
        can_oth = bool(r.can_move(p, color_to_cchar(other)))
        if not can_cur and not can_oth:
            w, b = p.score
            diff = (int(w) - int(b)) if int(perspective_color) == 0 else (int(b) - int(w))
            total = int(w) + int(b)
            return float(diff) / float(max(1, total))
        legal = r.legal_moves(p, color_to_cchar(turn_i))
        if len(legal) == 0:
            p = r.apply_null_move(p)
            continue
        idx = int(rng.integers(0, len(legal)))
        rr, cc = legal[idx]
        p = r.apply_move(p, int(rr), int(cc), color_to_cchar(turn_i))
    w, b = p.score
    diff = (int(w) - int(b)) if int(perspective_color) == 0 else (int(b) - int(w))
    return float(diff) / float(max(1, int(w) + int(b)))


def _collect_positions(n_positions: int, target_empties: int, rng: np.random.Generator, r: Any) -> List[Any]:
    """Play random games; collect one position per game near target_empties."""
    positions = []
    empty_v = int(getattr(r, "EMPTY", 2))
    attempts = 0
    while len(positions) < n_positions and attempts < n_positions * 20:
        attempts += 1
        pos = r.init_position()
        board = np.asarray(r.board_numpy(pos), dtype=np.int8)
        trajectory = []
        for _ in range(500):
            turn_i = int(color_to_int(pos.turn))
            other = 1 - turn_i
            can_cur = bool(r.can_move(pos, color_to_cchar(turn_i)))
            can_oth = bool(r.can_move(pos, color_to_cchar(other)))
            if not can_cur and not can_oth:
                break
            empties = int(np.sum(np.asarray(r.board_numpy(pos), dtype=np.int8) == empty_v))
            trajectory.append((pos, empties))
            legal = r.legal_moves(pos, color_to_cchar(turn_i))
            if len(legal) == 0:
                pos = r.apply_null_move(pos)
                continue
            idx = int(rng.integers(0, len(legal)))
            rr, cc = legal[idx]
            pos = r.apply_move(pos, int(rr), int(cc), color_to_cchar(turn_i))

        # Pick the snapshot closest to target_empties with at least 2 legal moves
        # (so the choice actually matters).
        best: Optional[Any] = None
        best_dist = 10**9
        for snap, emp in trajectory:
            dist = abs(emp - target_empties)
            if dist < best_dist:
                snap_turn = int(color_to_int(snap.turn))
                legal = r.legal_moves(snap, color_to_cchar(snap_turn))
                if len(legal) >= 2:
                    best_dist = dist
                    best = snap
        if best is not None and best_dist <= 3:
            positions.append(best)

    return positions


def _make_policy_value_fn(sign: float, rng: np.random.Generator, r: Any):
    """Return a policy/value function for MCTS (uniform prior + rollout value)."""
    def fn(pos: Any, to_play_color: int) -> Tuple[np.ndarray, float]:
        to_play_color = int(to_play_color)
        lm = legal_mask_from_rules(pos, to_play_color)
        legal_idx = np.flatnonzero(lm)
        pri = np.zeros((ACTIONS,), dtype=np.float32)
        if legal_idx.size == 0:
            pri[ACTIONS - 1] = 1.0
        else:
            pri[legal_idx] = 1.0 / float(legal_idx.size)
        v = float(_rollout_value(pos, to_play_color, rng, r))
        return pri, float(np.clip(v, -1.0, 1.0))
    return fn


class _SignedMCTS(MCTS):
    """MCTS with configurable Q sign for the verification test."""

    def __init__(self, policy_value_fn, c_puct: float, sims: int, q_sign: float):
        super().__init__(policy_value_fn=policy_value_fn, c_puct=c_puct, sims=sims)
        self._q_sign = float(q_sign)

    def _select_child(self, node: Node):
        assert node.children is not None
        parent_visits = max(1, node.visits)
        sqrt_parent = float(np.sqrt(parent_visits))
        best_a = -1
        best_child = None
        best_score = -1e30
        for a, ch in node.children.items():
            u = self.c_puct * float(ch.prior) * sqrt_parent / float(1 + ch.visits)
            score = self._q_sign * float(ch.q()) + float(u)
            if score > best_score:
                best_score = score
                best_a = int(a)
                best_child = ch
        assert best_child is not None
        return best_a, best_child


def run(n_positions: int = 40, sims: int = 400, target_empties: int = 12) -> None:
    r = require_hexothello_rules()
    rng = np.random.default_rng(42)
    solver = EndgameSolver(max_cache_entries=200_000)

    print(f"Collecting {n_positions} positions with ~{target_empties} empties …")
    positions = _collect_positions(n_positions, target_empties, rng, r)
    if not positions:
        print("ERROR: could not collect any positions. Is hexothello_rules built?", file=sys.stderr)
        sys.exit(1)
    print(f"Collected {len(positions)} positions.")

    results: Dict[str, int] = {"bug": 0, "fix": 0, "total": 0}

    for i, pos in enumerate(positions):
        solved = solver.solve(pos)
        optimal_set = set(int(a) for a in solved.best_actions)

        rng2 = np.random.default_rng(i)  # deterministic per position

        # Buggy sign (+ch.q())
        fn_bug = _make_policy_value_fn(+1.0, np.random.default_rng(i * 2), r)
        mcts_bug = _SignedMCTS(fn_bug, c_puct=1.5, sims=sims, q_sign=+1.0)
        root_bug = Node(pos=pos, to_play=int(color_to_int(pos.turn)))
        best_bug, _ = mcts_bug.search(root_bug)

        # Fixed sign (-ch.q())
        fn_fix = _make_policy_value_fn(-1.0, np.random.default_rng(i * 2 + 1), r)
        mcts_fix = _SignedMCTS(fn_fix, c_puct=1.5, sims=sims, q_sign=-1.0)
        root_fix = Node(pos=pos, to_play=int(color_to_int(pos.turn)))
        best_fix, _ = mcts_fix.search(root_fix)

        in_bug = int(best_bug) in optimal_set
        in_fix = int(best_fix) in optimal_set

        results["total"] += 1
        if in_bug:
            results["bug"] += 1
        if in_fix:
            results["fix"] += 1

        empty_v = int(getattr(r, "EMPTY", 2))
        board = np.asarray(r.board_numpy(pos), dtype=np.int8)
        empties = int(np.sum(board == empty_v))
        marker_bug = "✓" if in_bug else "✗"
        marker_fix = "✓" if in_fix else "✗"
        n_opt = len(optimal_set)
        print(
            f"  pos {i+1:3d}/{len(positions)}  empties={empties:2d}"
            f"  optimal_moves={n_opt}"
            f"  bug={marker_bug}(a={best_bug})"
            f"  fix={marker_fix}(a={best_fix})"
        )

    total = results["total"]
    if total == 0:
        print("No positions evaluated.")
        return

    pct_bug = 100.0 * results["bug"] / total
    pct_fix = 100.0 * results["fix"] / total
    print()
    print(f"=== Results over {total} positions ===")
    print(f"  Buggy sign  (+ch.q()): {results['bug']:3d}/{total}  ({pct_bug:.1f}%) top-move in solver optimal set")
    print(f"  Fixed sign  (-ch.q()): {results['fix']:3d}/{total}  ({pct_fix:.1f}%) top-move in solver optimal set")
    delta = pct_fix - pct_bug
    print(f"  Delta: {delta:+.1f}pp  ({'fix wins' if delta > 0 else 'BUG SIGN WINS — unexpected' if delta < 0 else 'tied'})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify MCTS sign fix vs endgame solver")
    parser.add_argument("--n-positions", type=int, default=40)
    parser.add_argument("--sims", type=int, default=400, help="MCTS simulations per position (default 400)")
    parser.add_argument("--empties", type=int, default=12, help="Target empties for test positions (default 12)")
    args = parser.parse_args()
    run(n_positions=args.n_positions, sims=args.sims, target_empties=args.empties)


if __name__ == "__main__":
    main()
