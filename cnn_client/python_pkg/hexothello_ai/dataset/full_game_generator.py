from __future__ import annotations

import argparse
import collections
import gzip
import io
import json
import multiprocessing as mp
import time
import multiprocessing as mp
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
from ..mcts.mcts import MCTS, Node

WHITE = 0
BLACK = 1


def _require_rules() -> Any:
    if rules is None:
        raise RuntimeError(
            "hexothello_rules is not available. Build it with `poetry run python -m pip install -e cnn_client`."
        )
    return rules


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


def _board_numpy(pos: Any) -> np.ndarray:
    r = _require_rules()
    return r.board_numpy(pos).astype(np.int8, copy=False)


def _playable_count_from_init() -> int:
    r = _require_rules()
    pos0 = r.init_position()
    b = _board_numpy(pos0)
    oob = int(getattr(r, "OUT_OF_BOUND", 4))
    return int(np.sum(b != oob))


def _empty_count(pos: Any) -> int:
    r = _require_rules()
    b = _board_numpy(pos)
    return int(np.sum(b == int(getattr(r, "EMPTY", 2))))


def _is_terminal(pos: Any) -> bool:
    r = _require_rules()
    turn = _color_to_int(pos.turn)
    other = 1 - turn
    return (not bool(r.can_move(pos, _color_to_cchar(turn)))) and (
        not bool(r.can_move(pos, _color_to_cchar(other)))
    )


def _terminal_diff(pos: Any, perspective_color: int) -> int:
    w, b = pos.score
    if int(perspective_color) == WHITE:
        return int(w) - int(b)
    return int(b) - int(w)


def _swap_board_colors(board: np.ndarray) -> np.ndarray:
    board = np.asarray(board, dtype=np.int8)
    lut = np.arange(256, dtype=np.uint8)
    lut[WHITE] = BLACK
    lut[BLACK] = WHITE
    return lut[board.view(np.uint8)].view(np.int8)


def _policy_soft(actions: Iterable[int]) -> np.ndarray:
    a = [int(x) for x in actions]
    if len(a) == 0:
        p = np.zeros((ACTIONS,), dtype=np.float32)
        p[ACTIONS - 1] = 1.0
        return p
    p = np.zeros((ACTIONS,), dtype=np.float32)
    w = 1.0 / float(len(a))
    for x in a:
        p[int(x)] += w
    return p


def _write_npz_gz(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    data = buf.getvalue()
    with gzip.open(path, "wb", compresslevel=6) as f:
        f.write(data)


def load_npz_gz(path: Path) -> Dict[str, np.ndarray]:
    with gzip.open(path, "rb") as f:
        raw = f.read()
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _resume_state_path(out_dir: Path) -> Path:
    return out_dir / "fullgame_resume_state.json"


def _resume_state_path_worker(out_dir: Path, worker_id: int) -> Path:
    return out_dir / f"fullgame_resume_state_w{int(worker_id):02d}.json"


def _resume_state_path_worker(out_dir: Path, worker_id: int) -> Path:
    return out_dir / f"fullgame_resume_state_w{int(worker_id):02d}.json"


def _atomic_write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True))
    tmp.replace(path)


def _load_resume_state(out_dir: Path) -> Optional[Dict[str, Any]]:
    p = _resume_state_path(out_dir)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


@dataclass(frozen=True)
class SolveResult:
    value_diff: int
    best_actions: Tuple[int, ...]


class EndgameSolver:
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


def _material_value(pos: Any, perspective_color: int, playable: int) -> float:
    diff = _terminal_diff(pos, perspective_color)
    return float(diff) / float(playable)


def _rollout_value(
    pos: Any,
    perspective_color: int,
    playable: int,
    rng: np.random.Generator,
    max_plies: int,
) -> float:
    r = _require_rules()
    p = pos
    for _ in range(int(max_plies)):
        if _is_terminal(p):
            break
        turn = _color_to_int(p.turn)
        legal = r.legal_moves(p, _color_to_cchar(turn))
        if len(legal) == 0:
            p = r.apply_null_move(p)
            continue
        rr, cc = legal[int(rng.integers(0, len(legal)))]
        p = r.apply_move(p, int(rr), int(cc), _color_to_cchar(turn))

    if _is_terminal(p):
        return float(_terminal_diff(p, perspective_color)) / float(playable)
    return _material_value(p, perspective_color, playable)


def _sample_from_policy(policy: np.ndarray, rng: np.random.Generator, temperature: float) -> int:
    p = np.asarray(policy, dtype=np.float64)
    if temperature <= 0:
        return int(np.argmax(p))
    if temperature != 1.0:
        p = np.power(np.clip(p, 0.0, None), 1.0 / float(temperature))
    s = float(p.sum())
    if not np.isfinite(s) or s <= 0:
        return int(np.argmax(policy))
    p = p / s
    return int(rng.choice(int(p.size), p=p))


def generate_fullgame_dataset(
    out_dir: Path,
    games: int,
    shard_games: int,
    endgame_empties: int,
    seed: int,
    solver_cache: int,
    mcts_sims: int,
    mcts_c_puct: float,
    mcts_leaf_eval: str,
    mcts_rollout_max_plies: int,
    mcts_rollouts_per_leaf: int,
    mcts_temperature: float,
    record_every: int,
    color_swap_augment: bool,
    resume: bool,
    worker_id: int = 0,
    workers: int = 1,
    worker_id: int = 0,
    workers: int = 1,
) -> None:
    r = _require_rules()
    playable = _playable_count_from_init()

    solver = EndgameSolver(max_cache_entries=int(solver_cache))

    engine = None
    model = None
    if mcts_leaf_eval == "cnn":
        from ..ai_interface import AIEngine

        engine = AIEngine()
        model = engine.model

    white_acc: Dict[str, List[np.ndarray]] = {"x": [], "board": [], "turn": [], "policy": [], "value": []}
    black_acc: Dict[str, List[np.ndarray]] = {"x": [], "board": [], "turn": [], "policy": [], "value": []}

    def flush(shard_idx: int) -> None:
        def _flush_one(prefix: str, acc: Dict[str, List[np.ndarray]]):
            if len(acc["turn"]) == 0:
                return
            arrays = {
                "x": np.stack(acc["x"], axis=0).astype(np.float32, copy=False),
                "board": np.stack(acc["board"], axis=0).astype(np.int8, copy=False),
                "turn": np.asarray(acc["turn"], dtype=np.int8),
                "policy": np.stack(acc["policy"], axis=0).astype(np.float32, copy=False),
                "value": np.asarray(acc["value"], dtype=np.float32),
            }
            wid = int(worker_id)
            path = out_dir / f"fullgame_{prefix}_w{wid:02d}_s{shard_idx:04d}.npz.gz"
            wid = int(worker_id)
            path = out_dir / f"fullgame_{prefix}_w{wid:02d}_s{shard_idx:04d}.npz.gz"
            _write_npz_gz(path, arrays)
            for k in acc.keys():
                acc[k].clear()

        _flush_one("white", white_acc)
        _flush_one("black", black_acc)

    start_game = 0
    shard_idx = 0
    # Make workers independent even if they hit similar positions.
    rng = np.random.default_rng(int(seed) + 1000 * int(worker_id))
    # Make workers independent even if they hit similar positions.
    rng = np.random.default_rng(int(seed) + 1000 * int(worker_id))
    if bool(resume):
        out_dir.mkdir(parents=True, exist_ok=True)
        # Prefer per-worker resume state when using multiple workers.
        if int(workers) > 1:
            state = _load_resume_state(Path(_resume_state_path_worker(out_dir, int(worker_id)).parent))
            # _load_resume_state reads the default file; override by reading the worker file directly.
            state_path = _resume_state_path_worker(out_dir, int(worker_id))
            state = None
            if state_path.exists():
                try:
                    state = json.loads(state_path.read_text())
                except Exception:
                    state = None
        else:
            state = _load_resume_state(out_dir)
        # Prefer per-worker resume state when using multiple workers.
        if int(workers) > 1:
            state = _load_resume_state(Path(_resume_state_path_worker(out_dir, int(worker_id)).parent))
            # _load_resume_state reads the default file; override by reading the worker file directly.
            state_path = _resume_state_path_worker(out_dir, int(worker_id))
            state = None
            if state_path.exists():
                try:
                    state = json.loads(state_path.read_text())
                except Exception:
                    state = None
        else:
            state = _load_resume_state(out_dir)
        if state is not None:
            start_game = int(state.get("games_done", 0))
            shard_idx = int(state.get("shard_idx_next", 0))
            rng_state = state.get("rng_state")
            if isinstance(rng_state, dict):
                try:
                    rng = np.random.default_rng()
                    rng.bit_generator.state = rng_state
                except Exception:
                    rng = np.random.default_rng(int(seed) + int(start_game))
            else:
                rng = np.random.default_rng(int(seed) + int(start_game))

    game_iter = range(int(start_game), int(games))
    # Avoid messy multi-process tqdm output.
    if _TQDM is not None and int(workers) == 1:
    # Avoid messy multi-process tqdm output.
    if _TQDM is not None and int(workers) == 1:
        game_iter = _TQDM(game_iter, desc="self-play(full)", unit="game")

    local_games_done = 0

    local_games_done = 0

    for g in game_iter:
        if int(workers) > 1 and (int(g) % int(workers)) != int(worker_id):
            continue
        if int(workers) > 1 and (int(g) % int(workers)) != int(worker_id):
            continue
        pos = r.init_position()
        ply = 0
        while not _is_terminal(pos):
            empties = _empty_count(pos)
            turn = _color_to_int(pos.turn)

            should_record = (record_every <= 1) or (ply % int(record_every) == 0) or (empties <= int(endgame_empties))

            if empties <= int(endgame_empties):
                solved = solver.solve(pos)
                policy = _policy_soft(solved.best_actions)
                value = float(solved.value_diff) / float(playable)

                if should_record:
                    x = encode_position(pos, turn)
                    board = _board_numpy(pos)
                    acc = white_acc if turn == WHITE else black_acc
                    acc["x"].append(x)
                    acc["board"].append(board)
                    acc["turn"].append(np.int8(turn))
                    acc["policy"].append(policy)
                    acc["value"].append(np.float32(value))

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

                chosen = int(solved.best_actions[int(rng.integers(0, len(solved.best_actions)))])
                if chosen == ACTIONS - 1:
                    pos = r.apply_null_move(pos)
                else:
                    rr = chosen // W
                    cc = chosen % W
                    pos = r.apply_move(pos, int(rr), int(cc), _color_to_cchar(turn))

            else:
                # MCTS policy/value used for opening/midgame labels.
                def policy_value_fn(p: Any, to_play_color: int) -> Tuple[np.ndarray, float]:
                    to_play_color = int(to_play_color)

                    legal = r.legal_moves(p, _color_to_cchar(to_play_color))
                    pri = np.zeros((ACTIONS,), dtype=np.float32)
                    if len(legal) == 0:
                        pri[ACTIONS - 1] = 1.0
                    else:
                        for rr, cc in legal:
                            pri[action_index(int(rr), int(cc))] = 1.0 / float(len(legal))

                    if mcts_leaf_eval == "material":
                        return pri, float(_material_value(p, to_play_color, playable))

                    if mcts_leaf_eval == "rollout":
                        v = 0.0
                        for _ in range(int(max(1, mcts_rollouts_per_leaf))):
                            v += float(_rollout_value(p, to_play_color, playable, rng, mcts_rollout_max_plies))
                        return pri, float(v / float(max(1, mcts_rollouts_per_leaf)))

                    # cnn
                    assert model is not None
                    x = encode_position(p, to_play_color)
                    logits, v = model.forward_numpy(x)
                    # mask illegal for priors
                    legal_mask = pri > 0
                    masked = np.where(legal_mask, logits, -1e30).astype(np.float64)
                    if not np.isfinite(masked).any():
                        return pri, float(v)
                    mmax = float(np.max(masked))
                    z = masked - mmax
                    pexp = np.exp(z, dtype=np.float64)
                    pexp[~legal_mask] = 0.0
                    s = float(pexp.sum())
                    if s > 0:
                        pri = (pexp / s).astype(np.float32)
                    return pri, float(v)

                # Value label at the root should match the evaluator used in MCTS.
                _pri0, value = policy_value_fn(pos, int(turn))

                mcts = MCTS(policy_value_fn=policy_value_fn, c_puct=float(mcts_c_puct), sims=int(mcts_sims))
                root = Node(pos=pos, to_play=int(turn))
                best_action, pi = mcts.search(root)

                value = float(np.clip(float(value), -1.0, 1.0))

                if should_record:
                    x = encode_position(pos, turn)
                    board = _board_numpy(pos)
                    acc = white_acc if turn == WHITE else black_acc
                    acc["x"].append(x)
                    acc["board"].append(board)
                    acc["turn"].append(np.int8(turn))
                    acc["policy"].append(pi.astype(np.float32, copy=False))
                    acc["value"].append(np.float32(value))

                    if bool(color_swap_augment):
                        turn2 = int(1 - int(turn))
                        board2 = _swap_board_colors(board)
                        x2 = encode_board(board2, turn2, turn2)
                        acc2 = white_acc if turn2 == WHITE else black_acc
                        acc2["x"].append(x2)
                        acc2["board"].append(board2)
                        acc2["turn"].append(np.int8(turn2))
                        acc2["policy"].append(pi.astype(np.float32, copy=False))
                        acc2["value"].append(np.float32(value))

                chosen = int(best_action)
                # Optional sampling from MCTS policy for variety.
                if float(mcts_temperature) > 0 and float(mcts_temperature) != 0.0:
                    chosen = _sample_from_policy(pi, rng=rng, temperature=float(mcts_temperature))

                if chosen == ACTIONS - 1:
                    pos = r.apply_null_move(pos)
                else:
                    rr = chosen // W
                    cc = chosen % W
                    pos = r.apply_move(pos, int(rr), int(cc), _color_to_cchar(turn))

            ply += 1

        local_games_done += 1

        if _TQDM is None and local_games_done % 25 == 0:
            print(f"Worker {int(worker_id)} played {local_games_done} games...")
        local_games_done += 1

        if _TQDM is None and local_games_done % 25 == 0:
            print(f"Worker {int(worker_id)} played {local_games_done} games...")

        if local_games_done > 0 and (local_games_done % int(shard_games) == 0):
        if local_games_done > 0 and (local_games_done % int(shard_games) == 0):
            flush(shard_idx)
            shard_idx += 1
            if bool(resume):
                st = {
                    "games_done": int(g + 1),
                    "local_games_done": int(local_games_done),
                    "shard_idx_next": int(shard_idx),
                    "seed": int(seed),
                    "endgame_empties": int(endgame_empties),
                    "shard_games": int(shard_games),
                    "solver_cache": int(solver_cache),
                    "mcts_sims": int(mcts_sims),
                    "mcts_c_puct": float(mcts_c_puct),
                    "mcts_leaf_eval": str(mcts_leaf_eval),
                    "mcts_rollout_max_plies": int(mcts_rollout_max_plies),
                    "mcts_rollouts_per_leaf": int(mcts_rollouts_per_leaf),
                    "mcts_temperature": float(mcts_temperature),
                    "record_every": int(record_every),
                    "color_swap_augment": bool(color_swap_augment),
                    "rng_state": rng.bit_generator.state,
                }
                if int(workers) > 1:
                    _atomic_write_json(_resume_state_path_worker(out_dir, int(worker_id)), st)
                else:
                    _atomic_write_json(_resume_state_path(out_dir), st)
                if int(workers) > 1:
                    _atomic_write_json(_resume_state_path_worker(out_dir, int(worker_id)), st)
                else:
                    _atomic_write_json(_resume_state_path(out_dir), st)

    flush(shard_idx)
    if bool(resume):
        st = {
            "games_done": int(games),
            "local_games_done": int(local_games_done),
            "shard_idx_next": int(shard_idx + 1),
            "seed": int(seed),
            "endgame_empties": int(endgame_empties),
            "shard_games": int(shard_games),
            "solver_cache": int(solver_cache),
            "mcts_sims": int(mcts_sims),
            "mcts_c_puct": float(mcts_c_puct),
            "mcts_leaf_eval": str(mcts_leaf_eval),
            "mcts_rollout_max_plies": int(mcts_rollout_max_plies),
            "mcts_rollouts_per_leaf": int(mcts_rollouts_per_leaf),
            "mcts_temperature": float(mcts_temperature),
            "record_every": int(record_every),
            "color_swap_augment": bool(color_swap_augment),
            "rng_state": rng.bit_generator.state,
        }
        if int(workers) > 1:
            _atomic_write_json(_resume_state_path_worker(out_dir, int(worker_id)), st)
        else:
            _atomic_write_json(_resume_state_path(out_dir), st)
        if int(workers) > 1:
            _atomic_write_json(_resume_state_path_worker(out_dir, int(worker_id)), st)
        else:
            _atomic_write_json(_resume_state_path(out_dir), st)


def _worker_entry(kwargs: Dict[str, Any]) -> None:
    generate_fullgame_dataset(**kwargs)


def generate_fullgame_dataset_parallel(
    *,
    out_dir: Path,
    games: int,
    workers: int,
    **kwargs: Any,
) -> None:
    workers = int(max(1, workers))
    if workers == 1:
        generate_fullgame_dataset(out_dir=out_dir, games=games, workers=1, worker_id=0, **kwargs)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    procs: List[mp.Process] = []
    for wid in range(workers):
        k = dict(kwargs)
        k.update({"out_dir": out_dir, "games": int(games), "workers": int(workers), "worker_id": int(wid)})
        p = ctx.Process(target=_worker_entry, args=(k,))
        p.daemon = False
        p.start()
        procs.append(p)

    # Aggregated progress for multi-worker runs.
    # tqdm is only used in the parent process to avoid messy concurrent bars.
    bar = None
    if _TQDM is not None:
        bar = _TQDM(total=int(games), desc="self-play(full)", unit="game")
        bar.n = 0
        bar.refresh()

    def read_done(wid: int) -> int:
        state_path = _resume_state_path_worker(out_dir, int(wid))
        if not state_path.exists():
            return 0
        try:
            st = json.loads(state_path.read_text())
            if "local_games_done" in st:
                return int(st.get("local_games_done", 0))
            # Backward compat: approximate from shard index.
            sg = int(st.get("shard_games", 0))
            si = int(st.get("shard_idx_next", 0))
            return int(sg * si) if sg > 0 else 0
        except Exception:
            return 0

    last_update = time.time()
    while True:
        alive = any(p.is_alive() for p in procs)
        now = time.time()
        if bar is not None and (now - last_update) >= 1.0:
            done = 0
            for wid in range(workers):
                done += read_done(wid)
            if done > int(games):
                done = int(games)
            bar.n = done
            bar.refresh()
            last_update = now
        if not alive:
            break
        time.sleep(0.2)

    if bar is not None:
        # Final update.
        done = 0
        for wid in range(workers):
            done += read_done(wid)
        bar.n = min(int(games), done)
        bar.refresh()
        bar.close()

    exit_codes = []
    for p in procs:
        p.join()
        exit_codes.append(p.exitcode)
    bad = [c for c in exit_codes if c not in (0, None)]
    if bad:
        raise RuntimeError(f"Some workers failed: exit_codes={exit_codes}")


def _worker_entry(kwargs: Dict[str, Any]) -> None:
    generate_fullgame_dataset(**kwargs)


def generate_fullgame_dataset_parallel(
    *,
    out_dir: Path,
    games: int,
    workers: int,
    **kwargs: Any,
) -> None:
    workers = int(max(1, workers))
    if workers == 1:
        generate_fullgame_dataset(out_dir=out_dir, games=games, workers=1, worker_id=0, **kwargs)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    procs: List[mp.Process] = []
    for wid in range(workers):
        k = dict(kwargs)
        k.update({"out_dir": out_dir, "games": int(games), "workers": int(workers), "worker_id": int(wid)})
        p = ctx.Process(target=_worker_entry, args=(k,))
        p.daemon = False
        p.start()
        procs.append(p)

    exit_codes = []
    for p in procs:
        p.join()
        exit_codes.append(p.exitcode)
    bad = [c for c in exit_codes if c not in (0, None)]
    if bad:
        raise RuntimeError(f"Some workers failed: exit_codes={exit_codes}")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description="Generate a full-game dataset: MCTS opening/midgame labels + exact solver labels in last N empties"
    )
    p.add_argument("--out", type=Path, default=Path("dataset_full"))
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard-games", type=int, default=5)
    p.add_argument("--endgame-empties", type=int, default=10)
    p.add_argument("--solver-cache", type=int, default=50_000)

    p.add_argument("--mcts-sims", type=int, default=96)
    p.add_argument("--mcts-c-puct", type=float, default=1.5)
    p.add_argument("--mcts-leaf-eval", type=str, choices=["cnn", "rollout", "material"], default="rollout")
    p.add_argument("--mcts-rollout-max-plies", type=int, default=80)
    p.add_argument("--mcts-rollouts-per-leaf", type=int, default=1)
    p.add_argument("--mcts-temperature", type=float, default=0.0, help="0 = pick argmax; >0 samples from MCTS policy")

    p.add_argument("--record-every", type=int, default=1, help="Record every k plies (still always records in endgame)")
    p.add_argument("--workers", type=int, default=1, help="Parallel workers (CPU processes)")
    p.add_argument("--workers", type=int, default=1, help="Parallel workers (CPU processes)")
    p.add_argument("--color-swap-augment", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=False)

    args = p.parse_args(argv)

    generate_fullgame_dataset_parallel(
    generate_fullgame_dataset_parallel(
        out_dir=args.out,
        games=int(args.games),
        workers=int(args.workers),
        workers=int(args.workers),
        shard_games=int(args.shard_games),
        endgame_empties=int(args.endgame_empties),
        seed=int(args.seed),
        solver_cache=int(args.solver_cache),
        mcts_sims=int(args.mcts_sims),
        mcts_c_puct=float(args.mcts_c_puct),
        mcts_leaf_eval=str(args.mcts_leaf_eval),
        mcts_rollout_max_plies=int(args.mcts_rollout_max_plies),
        mcts_rollouts_per_leaf=int(args.mcts_rollouts_per_leaf),
        mcts_temperature=float(args.mcts_temperature),
        record_every=int(args.record_every),
        color_swap_augment=bool(args.color_swap_augment),
        resume=bool(args.resume),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
