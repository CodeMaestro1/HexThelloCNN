"""Checkpoint-quality evaluation against the exact endgame solver.

Builds a reproducible suite of positions at ~N empties (random games, fixed
seed), solves each exactly, then measures how well a given config agrees with
the solver:

- policy_agreement: top move in the solver's optimal-move set
- value_sign_match: model/search value has the same sign as the exact result
- value_pearson:    correlation between predicted value and exact normalized diff

This complements (not replaces) the arena: it is cheap, deterministic, and
catches value-head regressions that fit-to-label metrics miss. Promotion
decisions should still use `hexothello_ai.tools.arena`.

Usage:

    # Raw policy head, no search
    poetry run python -m hexothello_ai.tools.eval_solver_agreement \
      --mode policy --model models/candidate.pt

    # Full MCTS as used at runtime
    poetry run python -m hexothello_ai.tools.eval_solver_agreement \
      --mode mcts --leaf-eval cnn --model models/candidate.pt --sims 96

    # Model-free baseline (uniform priors + random rollouts)
    poetry run python -m hexothello_ai.tools.eval_solver_agreement \
      --mode mcts --leaf-eval rollout --sims 400
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np

from ..encoding.board_encoder import ACTIONS, encode_position, legal_mask_from_rules
from ..solve.endgame_solver import EndgameSolver
from ..utils.rules import color_to_cchar as _cchar
from ..utils.rules import color_to_int as _cint
from ..utils.rules import require_hexothello_rules as _require_rules


def _is_terminal(r: Any, pos: Any) -> bool:
    turn = _cint(pos.turn)
    return (not bool(r.can_move(pos, _cchar(turn)))) and (not bool(r.can_move(pos, _cchar(1 - turn))))


def _playable(r: Any) -> int:
    b = np.asarray(r.board_numpy(r.init_position()), dtype=np.int8)
    return int(np.sum(b != int(getattr(r, "OUT_OF_BOUND", 4))))


def collect_positions(r: Any, n_positions: int, target_empties: int, seed: int) -> List[Any]:
    """Random games; one snapshot per game closest to target_empties with >=2 legal moves."""
    rng = np.random.default_rng(int(seed))
    empty_v = int(getattr(r, "EMPTY", 2))
    positions: List[Any] = []
    attempts = 0
    while len(positions) < n_positions and attempts < n_positions * 20:
        attempts += 1
        pos = r.init_position()
        best, best_dist = None, 10**9
        for _ in range(600):
            if _is_terminal(r, pos):
                break
            turn = _cint(pos.turn)
            legal = r.legal_moves(pos, _cchar(turn))
            empties = int(np.sum(np.asarray(r.board_numpy(pos), dtype=np.int8) == empty_v))
            dist = abs(empties - target_empties)
            if dist < best_dist and len(legal) >= 2:
                best_dist = dist
                best = pos
            if len(legal) == 0:
                pos = r.apply_null_move(pos)
                continue
            rr, cc = legal[int(rng.integers(0, len(legal)))]
            pos = r.apply_move(pos, int(rr), int(cc), _cchar(turn))
        if best is not None and best_dist <= 3:
            positions.append(best)
    return positions


def _rollout_value(r: Any, pos: Any, perspective: int, playable: int, rng: np.random.Generator, max_plies: int) -> float:
    p = pos
    for _ in range(int(max_plies)):
        if _is_terminal(r, p):
            break
        turn = _cint(p.turn)
        legal = r.legal_moves(p, _cchar(turn))
        if len(legal) == 0:
            p = r.apply_null_move(p)
            continue
        rr, cc = legal[int(rng.integers(0, len(legal)))]
        p = r.apply_move(p, int(rr), int(cc), _cchar(turn))
    w, b = p.score
    diff = (int(w) - int(b)) if int(perspective) == 0 else (int(b) - int(w))
    return float(diff) / float(playable)


def _load_model(model_path: Optional[str]) -> Any:
    import os

    from ..ai_interface import AIEngine

    saved = os.environ.get("HEXOTHELLO_MODEL_PATH")
    try:
        if model_path:
            os.environ["HEXOTHELLO_MODEL_PATH"] = str(model_path)
        return AIEngine().model
    finally:
        if saved is None:
            os.environ.pop("HEXOTHELLO_MODEL_PATH", None)
        else:
            os.environ["HEXOTHELLO_MODEL_PATH"] = saved


def evaluate_position(
    r: Any,
    pos: Any,
    *,
    mode: str,
    leaf_eval: str,
    model: Optional[Any],
    sims: int,
    c_puct: float,
    playable: int,
    rng: np.random.Generator,
) -> Tuple[int, float]:
    """Return (top_action, predicted_value in [-1,1] side-to-move perspective)."""
    turn = _cint(pos.turn)

    if mode == "policy":
        assert model is not None
        lm = legal_mask_from_rules(pos, turn)
        x = encode_position(pos, turn)
        logits, v = model.forward_numpy(x)
        masked = np.where(lm, logits, -1e30)
        return int(np.argmax(masked)), float(v)

    # mode == "mcts"
    from ..mcts.mcts import MCTS, Node

    def policy_value_fn(p: Any, to_play: int) -> Tuple[np.ndarray, float]:
        to_play = int(to_play)
        lm = legal_mask_from_rules(p, to_play)
        legal_idx = np.flatnonzero(lm)

        if leaf_eval == "rollout":
            pri = np.zeros((ACTIONS,), dtype=np.float32)
            if legal_idx.size == 0:
                pri[ACTIONS - 1] = 1.0
            else:
                pri[legal_idx] = 1.0 / float(legal_idx.size)
            v = _rollout_value(r, p, to_play, playable, rng, max_plies=300)
            return pri, float(np.clip(v, -1.0, 1.0))

        assert model is not None
        x = encode_position(p, to_play)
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

    mcts = MCTS(policy_value_fn=policy_value_fn, c_puct=float(c_puct), sims=int(sims))
    root = Node(pos=pos, to_play=int(turn))
    a, _pi = mcts.search(root)
    return int(a), float(np.clip(float(root.q()), -1.0, 1.0))


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Measure policy/value agreement with the exact endgame solver")
    p.add_argument("--mode", type=str, choices=["policy", "mcts"], default="policy")
    p.add_argument("--leaf-eval", type=str, choices=["cnn", "rollout"], default="cnn", help="mcts mode only")
    p.add_argument("--model", type=str, default=None, help="checkpoint (required for policy mode / cnn leaf-eval)")
    p.add_argument("--sims", type=int, default=96)
    p.add_argument("--c-puct", type=float, default=1.5)
    p.add_argument("--n-positions", type=int, default=100)
    p.add_argument("--empties", type=int, default=12)
    p.add_argument("--seed", type=int, default=42, help="suite seed — keep fixed to compare checkpoints")
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args(argv)

    needs_model = args.mode == "policy" or (args.mode == "mcts" and args.leaf_eval == "cnn")
    if needs_model and not args.model:
        # fall back to env/default checkpoint, same as runtime
        print("note: no --model given; using HEXOTHELLO_MODEL_PATH / default checkpoint", flush=True)

    r = _require_rules()
    playable = _playable(r)
    rng = np.random.default_rng(int(args.seed) + 1)
    model = _load_model(args.model) if needs_model else None

    print(f"Building suite: {args.n_positions} positions @ ~{args.empties} empties (seed={args.seed}) …", flush=True)
    positions = collect_positions(r, int(args.n_positions), int(args.empties), int(args.seed))
    if not positions:
        print("ERROR: no positions collected. Is hexothello_rules built?", file=sys.stderr)
        return 1
    print(f"Suite ready: {len(positions)} positions.", flush=True)

    solver = EndgameSolver(max_cache_entries=300_000)

    hits = 0
    sign_match = 0
    sign_total = 0
    pred_vals: List[float] = []
    exact_vals: List[float] = []

    for i, pos in enumerate(positions):
        solved = solver.solve(pos)
        optimal = set(int(a) for a in solved.best_actions)
        exact_v = float(solved.value_diff) / float(playable)

        a, v = evaluate_position(
            r,
            pos,
            mode=str(args.mode),
            leaf_eval=str(args.leaf_eval),
            model=model,
            sims=int(args.sims),
            c_puct=float(args.c_puct),
            playable=playable,
            rng=rng,
        )

        if a in optimal:
            hits += 1
        pred_vals.append(v)
        exact_vals.append(exact_v)
        if solved.value_diff != 0:
            sign_total += 1
            if (v > 0) == (solved.value_diff > 0):
                sign_match += 1

        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(positions)}  policy_agreement={hits/(i+1):.3f}", flush=True)

    n = len(positions)
    agreement = hits / n
    sign_rate = (sign_match / sign_total) if sign_total else float("nan")
    pv = np.asarray(pred_vals)
    ev = np.asarray(exact_vals)
    if n >= 2 and float(np.std(pv)) > 0 and float(np.std(ev)) > 0:
        pearson = float(np.corrcoef(pv, ev)[0, 1])
    else:
        pearson = float("nan")

    config = f"mode={args.mode}" + (f" leaf={args.leaf_eval} sims={args.sims}" if args.mode == "mcts" else "")
    print()
    print(f"=== Solver agreement ({n} positions @ ~{args.empties} empties) — {config} model={args.model or '(default)'} ===")
    print(f"  policy_agreement : {agreement:.3f}  ({hits}/{n} top-moves in solver optimal set)")
    print(f"  value_sign_match : {sign_rate:.3f}  ({sign_match}/{sign_total} decisive positions)")
    print(f"  value_pearson    : {pearson:.3f}")

    if args.json_out is not None:
        out = {
            "mode": str(args.mode),
            "leaf_eval": str(args.leaf_eval) if args.mode == "mcts" else None,
            "model": str(args.model) if args.model else None,
            "sims": int(args.sims) if args.mode == "mcts" else None,
            "n_positions": n,
            "empties": int(args.empties),
            "seed": int(args.seed),
            "policy_agreement": agreement,
            "value_sign_match": sign_rate,
            "value_pearson": pearson,
        }
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(out, indent=2))
        print(f"wrote {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
