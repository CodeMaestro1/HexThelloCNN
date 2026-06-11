"""Head-to-head arena for gating model promotions (no server/sockets needed).

Pits two agents against each other directly via the compiled `hexothello_rules`
module, with randomized openings so deterministic agents don't replay the same
game. Games are played in color-swapped pairs from identical openings to cut
variance.

Usage (from repo root, with hexothello_rules built):

    # Candidate vs previous best (the promotion gate)
    poetry run python -m hexothello_ai.tools.arena \
      --agent-a cnn-mcts --model-a models/candidate.pt \
      --agent-b cnn-mcts --model-b models/best.pt \
      --games 100 --opening-plies 6

    # Sanity floor: candidate vs random / greedy
    poetry run python -m hexothello_ai.tools.arena \
      --agent-a cnn-mcts --model-a models/candidate.pt \
      --agent-b greedy --games 50

Agent types:
- random      uniform random legal move
- greedy      maximizes immediate flips
- heuristic   shallow alpha-beta over the client.c evaluation (depth via --heuristic-depth;
              depth>=3 is slow in Python — the real Rookie runs depth 3-7 in C, use the
              server flow to test against it at full strength)
- cnn-policy  raw network argmax (no search)
- cnn-mcts    MCTS with CNN leaf eval (mirrors runtime cnnClient)

By default both agents use the exact endgame solver in the last
--endgame-empties empties (mirrors competition config); --no-solver disables.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

import numpy as np

from ..encoding.board_encoder import ACTIONS, W, action_index, encode_position, legal_mask_from_rules
from ..solve.endgame_solver import EndgameSolver
from ..utils.rules import color_to_cchar as _cchar
from ..utils.rules import color_to_int as _cint
from ..utils.rules import require_hexothello_rules as _require_rules

WHITE = 0
BLACK = 1


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------


class Agent:
    name = "agent"

    def select(self, pos: Any, color: int) -> int:
        raise NotImplementedError


class RandomAgent(Agent):
    name = "random"

    def __init__(self, rng: np.random.Generator):
        self._rng = rng
        self._r = _require_rules()

    def select(self, pos: Any, color: int) -> int:
        legal = self._r.legal_moves(pos, _cchar(color))
        if len(legal) == 0:
            return ACTIONS - 1
        rr, cc = legal[int(self._rng.integers(0, len(legal)))]
        return action_index(int(rr), int(cc))


def _flips(r: Any, pos: Any, rr: int, cc: int, color: int) -> int:
    """Number of opponent stones flipped by playing (rr, cc)."""
    before = np.asarray(r.board_numpy(pos), dtype=np.int8)
    after_pos = r.apply_move(pos, int(rr), int(cc), _cchar(color))
    after = np.asarray(r.board_numpy(after_pos), dtype=np.int8)
    return int(np.sum((before != color) & (after == color))) - 1


class GreedyAgent(Agent):
    name = "greedy"

    def __init__(self, rng: np.random.Generator):
        self._rng = rng
        self._r = _require_rules()

    def select(self, pos: Any, color: int) -> int:
        legal = self._r.legal_moves(pos, _cchar(color))
        if len(legal) == 0:
            return ACTIONS - 1
        best_a, best_f = -1, -1
        order = list(range(len(legal)))
        self._rng.shuffle(order)
        for i in order:
            rr, cc = legal[i]
            f = _flips(self._r, pos, int(rr), int(cc), color)
            if f > best_f:
                best_f = f
                best_a = action_index(int(rr), int(cc))
        return int(best_a)


class HeuristicAgent(Agent):
    """Port of client.c evaluatePosition + shallow alpha-beta.

    Note: the corner table {(3,6),(3,0),(0,6),(6,0)} is copied verbatim from
    client.c (it predates the 15x15 board but is what Rookie actually uses).
    """

    name = "heuristic"

    def __init__(self, depth: int = 1):
        self._r = _require_rules()
        self._depth = int(max(1, depth))
        n = int(getattr(self._r, "ARRAY_BOARD_SIZE"))
        self._n = n
        self._empty = int(getattr(self._r, "EMPTY", 2))
        self._corners = ((3, 6), (3, 0), (0, 6), (6, 0))
        self._offsets = ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0))

    def _eval(self, pos: Any, color: int) -> float:
        b = np.asarray(self._r.board_numpy(pos), dtype=np.int8)
        opp = 1 - int(color)
        n = self._n

        mine = b == int(color)
        theirs = b == opp
        score = 2.0 * float(mine.sum()) - 1.0 * float(theirs.sum())

        edge = np.zeros((n, n), dtype=bool)
        edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
        score += 10.0 * float((mine & edge).sum()) - 5.0 * float((theirs & edge).sum())

        empty = b == self._empty
        near_me = np.zeros((n, n), dtype=bool)
        near_opp = np.zeros((n, n), dtype=bool)
        for di, dj in self._offsets:
            sm = np.zeros((n, n), dtype=bool)
            so = np.zeros((n, n), dtype=bool)
            si0, si1 = max(0, -di), min(n, n - di)
            sj0, sj1 = max(0, -dj), min(n, n - dj)
            sm[si0:si1, sj0:sj1] = mine[si0 + di : si1 + di, sj0 + dj : sj1 + dj]
            so[si0:si1, sj0:sj1] = theirs[si0 + di : si1 + di, sj0 + dj : sj1 + dj]
            near_me |= sm
            near_opp |= so
        score += 3.0 * (float((empty & near_me).sum()) - float((empty & near_opp).sum()))

        for ci, cj in self._corners:
            v = int(b[ci, cj])
            if v == int(color):
                score += 15.0
            elif v == opp:
                score -= 20.0
        return score

    def _ab(self, pos: Any, depth: int, alpha: float, beta: float, maximizing: bool, color: int) -> float:
        turn = _cint(pos.turn)
        legal = self._r.legal_moves(pos, _cchar(turn))
        if depth == 0 or len(legal) == 0:
            return self._eval(pos, color)
        if maximizing:
            best = -1e18
            for rr, cc in legal:
                child = self._r.apply_move(pos, int(rr), int(cc), _cchar(turn))
                best = max(best, self._ab(child, depth - 1, alpha, beta, False, color))
                alpha = max(alpha, best)
                if alpha >= beta:
                    break
            return best
        best = 1e18
        for rr, cc in legal:
            child = self._r.apply_move(pos, int(rr), int(cc), _cchar(turn))
            best = min(best, self._ab(child, depth - 1, alpha, beta, True, color))
            beta = min(beta, best)
            if alpha >= beta:
                break
        return best

    def select(self, pos: Any, color: int) -> int:
        legal = self._r.legal_moves(pos, _cchar(color))
        if len(legal) == 0:
            return ACTIONS - 1
        best_a, best_s = -1, -1e18
        for rr, cc in legal:
            child = self._r.apply_move(pos, int(rr), int(cc), _cchar(color))
            s = self._ab(child, self._depth - 1, -1e18, 1e18, False, color)
            if s > best_s:
                best_s = s
                best_a = action_index(int(rr), int(cc))
        return int(best_a)


def _load_engine(model_path: Optional[str]) -> Any:
    """Construct an AIEngine bound to a specific checkpoint (env-var dance)."""
    from ..ai_interface import AIEngine

    saved = os.environ.get("HEXOTHELLO_MODEL_PATH")
    try:
        if model_path:
            os.environ["HEXOTHELLO_MODEL_PATH"] = str(model_path)
        return AIEngine()
    finally:
        if saved is None:
            os.environ.pop("HEXOTHELLO_MODEL_PATH", None)
        else:
            os.environ["HEXOTHELLO_MODEL_PATH"] = saved


class CnnPolicyAgent(Agent):
    name = "cnn-policy"

    def __init__(self, model_path: Optional[str]):
        self._engine = _load_engine(model_path)

    def select(self, pos: Any, color: int) -> int:
        return int(self._engine.rank_actions(pos, int(color)).action)


class CnnMctsAgent(Agent):
    name = "cnn-mcts"

    def __init__(self, model_path: Optional[str], sims: int = 96, c_puct: float = 1.5):
        from ..mcts.mcts import MCTS, Node

        self._Node = Node
        self._engine = _load_engine(model_path)
        self._r = _require_rules()

        model = self._engine.model

        def policy_value_fn(p: Any, to_play_color: int) -> Tuple[np.ndarray, float]:
            to_play_color = int(to_play_color)
            lm = legal_mask_from_rules(p, to_play_color)
            x = encode_position(p, to_play_color)
            logits, v = model.forward_numpy(x)
            masked = np.where(lm, logits, -1e30).astype(np.float64)
            if not np.isfinite(masked).any():
                pri = np.zeros((ACTIONS,), dtype=np.float32)
                pri[ACTIONS - 1] = 1.0
                return pri, float(v)
            z = masked - float(np.max(masked))
            pexp = np.exp(z, dtype=np.float64)
            pexp[~lm] = 0.0
            s = float(pexp.sum())
            pri = (pexp / s).astype(np.float32) if s > 0 else (lm.astype(np.float32) / float(lm.sum()))
            return pri, float(v)

        self._mcts = MCTS(policy_value_fn=policy_value_fn, c_puct=float(c_puct), sims=int(sims))

    def select(self, pos: Any, color: int) -> int:
        root = self._Node(pos=pos, to_play=int(color))
        a, _pi = self._mcts.search(root)
        return int(a)


def make_agent(kind: str, *, model: Optional[str], sims: int, c_puct: float, heuristic_depth: int, rng: np.random.Generator) -> Agent:
    kind = kind.strip().lower()
    if kind == "random":
        return RandomAgent(rng)
    if kind == "greedy":
        return GreedyAgent(rng)
    if kind == "heuristic":
        return HeuristicAgent(depth=heuristic_depth)
    if kind == "cnn-policy":
        return CnnPolicyAgent(model)
    if kind == "cnn-mcts":
        return CnnMctsAgent(model, sims=sims, c_puct=c_puct)
    raise ValueError(f"unknown agent type: {kind}")


# ---------------------------------------------------------------------------
# Game loop
# ---------------------------------------------------------------------------


def _is_terminal(r: Any, pos: Any) -> bool:
    turn = _cint(pos.turn)
    return (not bool(r.can_move(pos, _cchar(turn)))) and (not bool(r.can_move(pos, _cchar(1 - turn))))


def _empties(r: Any, pos: Any) -> int:
    b = np.asarray(r.board_numpy(pos), dtype=np.int8)
    return int(np.sum(b == int(getattr(r, "EMPTY", 2))))


def _random_opening(r: Any, opening_plies: int, rng: np.random.Generator) -> Any:
    """Play k uniform-random plies from the initial position."""
    pos = r.init_position()
    for _ in range(int(opening_plies)):
        if _is_terminal(r, pos):
            break
        turn = _cint(pos.turn)
        legal = r.legal_moves(pos, _cchar(turn))
        if len(legal) == 0:
            pos = r.apply_null_move(pos)
            continue
        rr, cc = legal[int(rng.integers(0, len(legal)))]
        pos = r.apply_move(pos, int(rr), int(cc), _cchar(turn))
    return pos


def play_game(
    r: Any,
    start_pos: Any,
    white: Agent,
    black: Agent,
    *,
    endgame_empties: int,
    solver: Optional[EndgameSolver],
) -> int:
    """Play one game from start_pos. Returns score diff (white - black)."""
    pos = start_pos
    max_plies = 3 * _empties(r, r.init_position()) + 20
    ply = 0
    while not _is_terminal(r, pos):
        ply += 1
        if ply > max_plies:
            raise RuntimeError("runaway game in arena (rules/agent mismatch)")
        turn = _cint(pos.turn)
        agent = white if turn == WHITE else black

        if not bool(r.can_move(pos, _cchar(turn))):
            pos = r.apply_null_move(pos)
            continue

        if solver is not None and _empties(r, pos) <= int(endgame_empties):
            solved = solver.solve(pos)
            a = int(solved.best_actions[0])
        else:
            a = int(agent.select(pos, turn))

        if a == ACTIONS - 1:
            pos = r.apply_null_move(pos)
        else:
            rr, cc = a // W, a % W
            pos = r.apply_move(pos, int(rr), int(cc), _cchar(turn))

    w, b = pos.score
    return int(w) - int(b)


def wilson_ci(score: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson interval for a score rate in [0,1] over n games."""
    if n <= 0:
        return (0.0, 1.0)
    p = score / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Head-to-head arena with random openings (paired color-swap games)")
    p.add_argument("--agent-a", type=str, required=True, choices=["random", "greedy", "heuristic", "cnn-policy", "cnn-mcts"])
    p.add_argument("--agent-b", type=str, required=True, choices=["random", "greedy", "heuristic", "cnn-policy", "cnn-mcts"])
    p.add_argument("--model-a", type=str, default=None, help="checkpoint for agent A (cnn-* types)")
    p.add_argument("--model-b", type=str, default=None, help="checkpoint for agent B (cnn-* types)")
    p.add_argument("--sims-a", type=int, default=96)
    p.add_argument("--sims-b", type=int, default=96)
    p.add_argument("--c-puct", type=float, default=1.5)
    p.add_argument("--heuristic-depth", type=int, default=1, help="alpha-beta depth for the heuristic agent (>=3 is slow)")
    p.add_argument("--games", type=int, default=100, help="total games (rounded up to an even number; played as color-swapped pairs)")
    p.add_argument("--opening-plies", type=int, default=6, help="uniform-random opening plies shared by each game pair")
    p.add_argument("--endgame-empties", type=int, default=10)
    p.add_argument("--no-solver", action="store_true", help="disable the shared exact endgame solver")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json-out", type=Path, default=None, help="write results as JSON")
    args = p.parse_args(argv)

    r = _require_rules()
    rng = np.random.default_rng(int(args.seed))

    agent_a = make_agent(args.agent_a, model=args.model_a, sims=int(args.sims_a), c_puct=float(args.c_puct), heuristic_depth=int(args.heuristic_depth), rng=rng)
    agent_b = make_agent(args.agent_b, model=args.model_b, sims=int(args.sims_b), c_puct=float(args.c_puct), heuristic_depth=int(args.heuristic_depth), rng=rng)

    label_a = f"{args.agent_a}" + (f"[{args.model_a}]" if args.model_a else "")
    label_b = f"{args.agent_b}" + (f"[{args.model_b}]" if args.model_b else "")

    solver = None if bool(args.no_solver) else EndgameSolver(max_cache_entries=200_000)

    pairs = (int(args.games) + 1) // 2
    wins_a = 0
    wins_b = 0
    draws = 0
    diffs_a: List[int] = []  # score diff from A's perspective

    t0 = time.time()
    for i in range(pairs):
        opening = _random_opening(r, int(args.opening_plies), rng)

        # Game 1: A=white
        d = play_game(r, opening, agent_a, agent_b, endgame_empties=int(args.endgame_empties), solver=solver)
        diffs_a.append(d)
        if d > 0:
            wins_a += 1
        elif d < 0:
            wins_b += 1
        else:
            draws += 1

        # Game 2: same opening, colors swapped (A=black)
        d = play_game(r, opening, agent_b, agent_a, endgame_empties=int(args.endgame_empties), solver=solver)
        diffs_a.append(-d)
        if d < 0:
            wins_a += 1
        elif d > 0:
            wins_b += 1
        else:
            draws += 1

        n_done = 2 * (i + 1)
        elapsed = time.time() - t0
        print(
            f"pair {i+1:3d}/{pairs}  A_wins={wins_a} B_wins={wins_b} draws={draws}  "
            f"({elapsed:.0f}s, {elapsed/max(1,n_done):.1f}s/game)",
            flush=True,
        )

    n = wins_a + wins_b + draws
    score_a = wins_a + 0.5 * draws
    rate = score_a / n if n else 0.0
    lo, hi = wilson_ci(score_a, n)
    mean_diff = float(np.mean(diffs_a)) if diffs_a else 0.0

    print()
    print(f"=== Arena: A={label_a} vs B={label_b} ({n} games, openings={int(args.opening_plies)} plies, solver={'off' if args.no_solver else 'on'}) ===")
    print(f"  A wins={wins_a}  B wins={wins_b}  draws={draws}")
    print(f"  A score-rate={rate:.3f}  (95% CI: {lo:.3f}–{hi:.3f})")
    print(f"  A mean score diff={mean_diff:+.2f}")
    if lo > 0.5:
        print("  VERDICT: A significantly stronger")
    elif hi < 0.5:
        print("  VERDICT: B significantly stronger")
    else:
        print("  VERDICT: no significant difference (CI includes 0.5)")

    if args.json_out is not None:
        out = {
            "agent_a": label_a,
            "agent_b": label_b,
            "games": n,
            "wins_a": wins_a,
            "wins_b": wins_b,
            "draws": draws,
            "score_rate_a": rate,
            "wilson_ci_95": [lo, hi],
            "mean_score_diff_a": mean_diff,
            "opening_plies": int(args.opening_plies),
            "endgame_empties": int(args.endgame_empties),
            "solver": not bool(args.no_solver),
            "sims_a": int(args.sims_a),
            "sims_b": int(args.sims_b),
            "seed": int(args.seed),
        }
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(out, indent=2))
        print(f"wrote {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
