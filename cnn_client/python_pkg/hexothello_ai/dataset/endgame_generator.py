from __future__ import annotations

import argparse
import collections
import json
import gzip
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

try:  # pragma: no cover
    from tqdm import tqdm  # type: ignore

    _TQDM = tqdm
except Exception:  # pragma: no cover
    _TQDM = None

try:
    import hexothello_rules as rules  # type: ignore
except Exception:  # pragma: no cover
    rules = None

from ..encoding.board_encoder import ACTIONS, H, W, action_index, encode_board, encode_position


WHITE = 0
BLACK = 1


def _swap_board_colors(board: np.ndarray) -> np.ndarray:
    """Swap WHITE<->BLACK on an int8[H,W] board; leave other values untouched."""
    board = np.asarray(board, dtype=np.int8)
    lut = np.arange(256, dtype=np.uint8)
    lut[WHITE] = BLACK
    lut[BLACK] = WHITE
    # board is int8; view as uint8 for indexing, then back to int8.
    return lut[board.view(np.uint8)].view(np.int8)


def _color_to_int(v: Any) -> int:
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (bytes, bytearray)) and len(v) >= 1:
        return int(v[0])
    if isinstance(v, str) and len(v) == 1:
        return ord(v)
    return int(v)


def _color_to_cchar(v: Any) -> str:
    if isinstance(v, str) and len(v) == 1:
        return v
    if isinstance(v, (bytes, bytearray)) and len(v) >= 1:
        return chr(int(v[0]))
    return chr(int(v))


def _require_rules() -> Any:
    if rules is None:
        raise RuntimeError(
            "hexothello_rules is not available. Build it with `pip install -e cnn_client`."
        )
    return rules


def _board_numpy(pos: Any) -> np.ndarray:
    r = _require_rules()
    return r.board_numpy(pos).astype(np.int8, copy=False)


def _empty_count(pos: Any) -> int:
    r = _require_rules()
    b = _board_numpy(pos)
    return int(np.sum(b == int(getattr(r, "EMPTY", 2))))


def _playable_count_from_init() -> int:
    r = _require_rules()
    pos0 = r.init_position()
    b = _board_numpy(pos0)
    oob = int(getattr(r, "OUT_OF_BOUND", 4))
    return int(np.sum(b != oob))


def _is_terminal(pos: Any) -> bool:
    r = _require_rules()
    turn = _color_to_int(pos.turn)
    other = 1 - turn
    return (not bool(r.can_move(pos, _color_to_cchar(turn)))) and (
        not bool(r.can_move(pos, _color_to_cchar(other)))
    )


def _terminal_diff(pos: Any, perspective_color: int) -> int:
    # pos.score is (white_score, black_score)
    w, b = pos.score
    if int(perspective_color) == WHITE:
        return int(w) - int(b)
    return int(b) - int(w)


@dataclass(frozen=True)
class SolveResult:
    value_diff: int
    best_actions: Tuple[int, ...]


class EndgameSolver:
    """Exact negamax solver to terminal (with pass/null move).

    Designed for the last N moves, where empty tiles are small.
    """

    def __init__(self, max_cache_entries: int = 50_000):
        self._r = _require_rules()
        self._max_cache_entries = int(max_cache_entries)
        self._cache: "collections.OrderedDict[bytes, SolveResult]" = collections.OrderedDict()

    def _key(self, pos: Any) -> bytes:
        b = self._r.board_numpy(pos)
        # key = board bytes + turn
        return b.tobytes() + bytes([_color_to_int(pos.turn) & 0xFF])

    def solve(self, pos: Any) -> SolveResult:
        key = self._key(pos)
        cached = self._cache.get(key)
        if cached is not None:
            # LRU refresh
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
                if self._max_cache_entries > 0:
                    while len(self._cache) > self._max_cache_entries:
                        self._cache.popitem(last=False)
                return res

            # Pass turn (null move). In negamax, value flips sign.
            next_pos = self._r.apply_null_move(pos)
            child = self.solve(next_pos)
            res = SolveResult(value_diff=-child.value_diff, best_actions=(ACTIONS - 1,))
            self._cache[key] = res
            self._cache.move_to_end(key)
            if self._max_cache_entries > 0:
                while len(self._cache) > self._max_cache_entries:
                    self._cache.popitem(last=False)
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
        if self._max_cache_entries > 0:
            while len(self._cache) > self._max_cache_entries:
                self._cache.popitem(last=False)
        return res


def _heuristic_move(pos: Any, rng: np.random.Generator, epsilon: float) -> Optional[Tuple[int, int]]:
    """Cheap heuristic with some randomness.

    Returns None when no move is available (caller should apply null move).
    """

    r = _require_rules()
    turn = _color_to_int(pos.turn)
    legal = r.legal_moves(pos, _color_to_cchar(turn))
    if len(legal) == 0:
        return None

    # Epsilon-greedy: explore for dataset variety.
    if rng.random() < float(epsilon):
        rr, cc = legal[int(rng.integers(0, len(legal)))]
        return (int(rr), int(cc))

    # Score by immediate material diff after move + small random tie-break noise.
    best = None
    best_score = -10**18
    for (rr, cc) in legal:
        next_pos = r.apply_move(pos, int(rr), int(cc), _color_to_cchar(turn))
        diff = _terminal_diff(next_pos, turn)  # not terminal, but material proxy
        score = int(diff) * 100 + int(rng.integers(0, 10))
        if score > best_score:
            best_score = score
            best = (int(rr), int(cc))

    return best


def _policy_one_hot(action: int) -> np.ndarray:
    p = np.zeros((ACTIONS,), dtype=np.float32)
    p[int(action)] = 1.0
    return p


def _policy_soft(actions: Iterable[int]) -> np.ndarray:
    a = [int(x) for x in actions]
    if len(a) == 0:
        return _policy_one_hot(ACTIONS - 1)
    p = np.zeros((ACTIONS,), dtype=np.float32)
    w = 1.0 / float(len(a))
    for x in a:
        p[x] += w
    return p


def _write_npz_gz(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    data = buf.getvalue()
    with gzip.open(path, "wb", compresslevel=6) as f:
        f.write(data)


def load_npz_gz(path: Path) -> Dict[str, np.ndarray]:
    """Load a `.npz.gz` produced by this generator."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _parse_shard_index(name: str) -> Optional[int]:
    # Expected: endgame_white_s0000.npz.gz or endgame_black_s0000.npz.gz
    if not (name.startswith("endgame_") and name.endswith(".npz.gz")):
        return None
    try:
        mid = name.split("_s", 1)[1]
        num = mid.split(".", 1)[0]
        return int(num)
    except Exception:
        return None


def _next_shard_index(out_dir: Path) -> int:
    max_i = -1
    for p in out_dir.glob("endgame_*_s*.npz.gz"):
        i = _parse_shard_index(p.name)
        if i is not None:
            max_i = max(max_i, i)
    return max_i + 1


def _resume_state_path(out_dir: Path) -> Path:
    return out_dir / "endgame_resume_state.json"


def _load_resume_state(out_dir: Path) -> Optional[Dict[str, Any]]:
    p = _resume_state_path(out_dir)
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def _atomic_write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
    tmp.replace(path)


def generate_endgame_dataset(
    out_dir: Path,
    games: int,
    endgame_empties: int = 10,
    heuristic_epsilon: float = 0.25,
    seed: int = 0,
    shard_games: int = 100,
    solver_cache: int = 50_000,
    color_swap_augment: bool = True,
    resume: bool = False,
) -> List[Path]:
    """Generate dataset files and return written paths."""

    r = _require_rules()
    playable = _playable_count_from_init()
    rng = np.random.default_rng(int(seed))

    solver = EndgameSolver(max_cache_entries=int(solver_cache))
    written: List[Path] = []

    white_acc: Dict[str, List[np.ndarray]] = {"x": [], "board": [], "turn": [], "policy": [], "value": []}
    black_acc: Dict[str, List[np.ndarray]] = {"x": [], "board": [], "turn": [], "policy": [], "value": []}

    def flush(shard_idx: int) -> None:
        nonlocal written

        def pack(acc: Dict[str, List[np.ndarray]]) -> Optional[Dict[str, np.ndarray]]:
            if len(acc["turn"]) == 0:
                return None
            return {
                "x": np.stack(acc["x"], axis=0).astype(np.float32, copy=False),
                "board": np.stack(acc["board"], axis=0).astype(np.int8, copy=False),
                "turn": np.asarray(acc["turn"], dtype=np.int8),
                "policy": np.stack(acc["policy"], axis=0).astype(np.float32, copy=False),
                "value": np.asarray(acc["value"], dtype=np.float32),
            }

        white = pack(white_acc)
        black = pack(black_acc)

        if white is not None:
            p = out_dir / f"endgame_white_s{shard_idx:04d}.npz.gz"
            _write_npz_gz(p, white)
            written.append(p)
        if black is not None:
            p = out_dir / f"endgame_black_s{shard_idx:04d}.npz.gz"
            _write_npz_gz(p, black)
            written.append(p)

        for acc in (white_acc, black_acc):
            for k in acc.keys():
                acc[k].clear()

    # ---- Resume support ----
    start_game = 0
    shard_idx = 0
    if bool(resume):
        out_dir.mkdir(parents=True, exist_ok=True)
        state = _load_resume_state(out_dir)
        if state is not None:
            try:
                start_game = int(state.get("games_done", 0))
                shard_idx = int(state.get("shard_idx_next", _next_shard_index(out_dir)))
                # Prefer a fresh RNG but allow restoring state if present.
                rng_state = state.get("rng_state")
                if isinstance(rng_state, dict):
                    try:
                        rng = np.random.default_rng()
                        rng.bit_generator.state = rng_state
                    except Exception:
                        rng = np.random.default_rng(int(seed) + int(start_game))
                else:
                    rng = np.random.default_rng(int(seed) + int(start_game))
            except Exception:
                start_game = 0
                shard_idx = _next_shard_index(out_dir)
                rng = np.random.default_rng(int(seed))
        else:
            # No state file: infer next shard index from filenames.
            shard_idx = _next_shard_index(out_dir)
            start_game = int(shard_idx) * int(shard_games)
            rng = np.random.default_rng(int(seed) + int(start_game))

    game_iter = range(int(start_game), int(games))
    if _TQDM is not None:
        game_iter = _TQDM(game_iter, desc="self-play", unit="game")

    for g in game_iter:
        pos = r.init_position()

        # Play a full game.
        while not _is_terminal(pos):
            empties = _empty_count(pos)
            turn = _color_to_int(pos.turn)

            if empties <= int(endgame_empties):
                solved = solver.solve(pos)

                x = encode_position(pos, turn)
                board = _board_numpy(pos)
                policy = _policy_soft(solved.best_actions)
                value = float(solved.value_diff) / float(playable)

                acc = white_acc if turn == WHITE else black_acc
                acc["x"].append(x)
                acc["board"].append(board)
                acc["turn"].append(np.int8(turn))
                acc["policy"].append(policy)
                acc["value"].append(np.float32(value))

                # Symmetry augmentation: swap colors on the board AND flip turn.
                # This produces an equivalent game state under renaming WHITE<->BLACK,
                # so policy/value labels remain valid while enforcing turn-balance.
                if bool(color_swap_augment):
                    turn2 = int(1 - int(turn))
                    board2 = _swap_board_colors(board)
                    x2 = encode_board(board2, turn2, turn2)
                    acc2 = white_acc if turn2 == WHITE else black_acc
                    acc2["x"].append(x2)
                    acc2["board"].append(board2)
                    acc2["turn"].append(np.int8(turn2))
                    acc2["policy"].append(policy)
                    acc2["value"].append(np.float32(value))

                # Apply chosen optimal move.
                chosen = int(solved.best_actions[int(rng.integers(0, len(solved.best_actions)))])
                if chosen == ACTIONS - 1:
                    pos = r.apply_null_move(pos)
                else:
                    rr = chosen // W
                    cc = chosen % W
                    pos = r.apply_move(pos, int(rr), int(cc), _color_to_cchar(turn))
            else:
                m = _heuristic_move(pos, rng=rng, epsilon=heuristic_epsilon)
                if m is None:
                    pos = r.apply_null_move(pos)
                else:
                    rr, cc = m
                    pos = r.apply_move(pos, rr, cc, _color_to_cchar(turn))

        if _TQDM is None and (g + 1) % 25 == 0:
            print(f"Played {g + 1}/{games} games...")

        if (g + 1) % int(shard_games) == 0:
            flush(shard_idx)
            shard_idx += 1

            # Persist resume state only after data is safely written.
            if bool(resume):
                st = {
                    "games_done": int(g + 1),
                    "shard_idx_next": int(shard_idx),
                    "seed": int(seed),
                    "endgame_empties": int(endgame_empties),
                    "heuristic_epsilon": float(heuristic_epsilon),
                    "shard_games": int(shard_games),
                    "solver_cache": int(solver_cache),
                    "rng_state": rng.bit_generator.state,
                }
                _atomic_write_json(_resume_state_path(out_dir), st)

    # Final flush.
    flush(shard_idx)
    if bool(resume):
        # Note: final flush may be partial; still safe to mark all requested games done.
        st = {
            "games_done": int(games),
            "shard_idx_next": int(shard_idx + 1),
            "seed": int(seed),
            "endgame_empties": int(endgame_empties),
            "heuristic_epsilon": float(heuristic_epsilon),
            "shard_games": int(shard_games),
            "solver_cache": int(solver_cache),
            "rng_state": rng.bit_generator.state,
        }
        _atomic_write_json(_resume_state_path(out_dir), st)
    return written


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate HexThello endgame-optimal dataset (.npz.gz)")
    p.add_argument("--out", type=Path, default=Path("dataset"), help="Output directory")
    p.add_argument("--games", type=int, default=1000, help="Number of full games to self-play")
    p.add_argument("--endgame-empties", type=int, default=10, help="Switch to exact minimax at <=N empties")
    p.add_argument("--epsilon", type=float, default=0.25, help="Heuristic epsilon-greedy exploration")
    p.add_argument("--seed", type=int, default=0, help="RNG seed")
    p.add_argument("--shard-games", type=int, default=100, help="Games per shard flush")
    p.add_argument(
        "--solver-cache",
        type=int,
        default=50_000,
        help="Max entries in the exact endgame solver cache (0 disables bounding)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume into an existing output directory without overwriting existing shards",
    )
    p.add_argument(
        "--color-swap-augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Augment each endgame sample by swapping WHITE<->BLACK and flipping turn (enforces color symmetry)",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    paths = generate_endgame_dataset(
        out_dir=args.out,
        games=args.games,
        endgame_empties=args.endgame_empties,
        heuristic_epsilon=args.epsilon,
        seed=args.seed,
        shard_games=args.shard_games,
        solver_cache=args.solver_cache,
        color_swap_augment=bool(args.color_swap_augment),
        resume=args.resume,
    )
    print(f"Wrote {len(paths)} shard files into {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
