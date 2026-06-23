from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ---- Optional dependencies (kept optional so dataset code can run lightweight) ----
try:  # pragma: no cover
    from tqdm import tqdm as _TQDM  # type: ignore
except Exception:  # pragma: no cover
    _TQDM = None

from ..utils.shard_io import write_npz_gz
from ..utils.resume_state import atomic_write_json, load_resume_state, resume_state_path, resume_state_path_worker

from ..encoding.board_encoder import ACTIONS, H, W, action_index, encode_board, encode_position
from ..mcts.mcts import MCTS, Node
from ..solve.endgame_solver import EndgameSolver
from ..utils.rules import color_to_cchar as _color_to_cchar
from ..utils.rules import color_to_int as _color_to_int
from ..utils.rules import require_hexothello_rules as _require_rules

WHITE = 0
BLACK = 1


def _dataset_manifest_path(out_dir: Path) -> Path:
    return Path(out_dir) / "dataset_manifest.json"


def _json_load_or_none(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if not path.exists():
            return None
        obj = json.loads(path.read_text())
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _find_git_root(start: Path) -> Optional[Path]:
    try:
        p = start.resolve()
    except Exception:
        p = start
    for parent in [p, *p.parents]:
        if (parent / ".git").exists():
            return parent
    return None


def _try_git_head() -> Optional[str]:
    root = _find_git_root(Path(__file__).resolve())
    if root is None:
        return None
    try:
        out = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _write_dataset_manifest(
    *,
    out_dir: Path,
    games: int,
    workers: int,
    **kwargs: Any,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = _dataset_manifest_path(out_dir)
    existing = _json_load_or_none(path) or {}

    now = datetime.now(timezone.utc).isoformat()
    created_at = existing.get("created_at") if isinstance(existing.get("created_at"), str) else now

    manifest: Dict[str, Any] = {
        "schema": "hexothello.dataset_manifest.v1",
        "kind": "fullgame",
        "created_at": created_at,
        "updated_at": now,
        "out_dir": str(out_dir),
        "git_head": existing.get("git_head") if isinstance(existing.get("git_head"), str) else _try_git_head(),
        "python": {
            "executable": sys.executable,
            "version": sys.version.split()[0],
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "generator": {
            "module": "hexothello_ai.dataset.full_game_generator",
            "games": int(games),
            "workers": int(workers),
            **{k: (str(v) if isinstance(v, Path) else v) for k, v in kwargs.items()},
        },
    }

    # If generating with cnn leaf-eval, capture which checkpoint was used.
    leaf_eval = str(kwargs.get("mcts_leaf_eval", "")).strip().lower()
    if leaf_eval == "cnn":
        manifest["cnn"] = {
            "model_path_env": os.environ.get("HEXOTHELLO_MODEL_PATH"),
        }

    # Preserve any existing completion markers.
    for k in ("completed_at", "completed", "status"):
        if k in existing and k not in manifest:
            manifest[k] = existing[k]

    atomic_write_json(path, manifest)


def _mark_dataset_manifest_completed(out_dir: Path, status: str = "completed") -> None:
    out_dir = Path(out_dir)
    path = _dataset_manifest_path(out_dir)
    existing = _json_load_or_none(path)
    if existing is None:
        return
    now = datetime.now(timezone.utc).isoformat()
    existing["updated_at"] = now
    existing["completed_at"] = existing.get("completed_at") if isinstance(existing.get("completed_at"), str) else now
    existing["completed"] = True
    existing["status"] = str(status)
    atomic_write_json(path, existing)


def _board_numpy(pos: Any) -> np.ndarray:
    """
    Get the board of a position as a numpy array of int8.
    The exact values depend on the rules implementation but are typically small integers. This function ensures a consistent int8 dtype.
    """
    r = _require_rules()
    return r.board_numpy(pos).astype(np.int8, copy=False)


def _playable_count_from_init() -> int:
    """
    Get the total number of playable positions from the initial position. This is used for normalizing value labels.
    """
    r = _require_rules()
    pos0 = r.init_position()
    b = _board_numpy(pos0)
    oob = int(getattr(r, "OUT_OF_BOUND", 4))
    return int(np.sum(b != oob))


def _empty_count(pos: Any) -> int:
    """
    Count the number of empty squares in the position. 
    This is used to determine when to switch from MCTS labels to exact solver labels.
    """
    r = _require_rules()
    b = _board_numpy(pos)
    return int(np.sum(b == int(getattr(r, "EMPTY", 2))))


def _is_terminal(pos: Any) -> bool:
    """
    Check if the position is terminal (no legal moves for either player).
    """
    r = _require_rules()
    turn = _color_to_int(pos.turn)
    other = 1 - turn
    return (not bool(r.can_move(pos, _color_to_cchar(turn)))) and (
        not bool(r.can_move(pos, _color_to_cchar(other)))
    )


def _terminal_diff(pos: Any, perspective_color: int) -> int:
    """
    Compute the terminal score difference from the perspective of the given color.
    """
    w, b = pos.score
    if int(perspective_color) == WHITE:
        return int(w) - int(b)
    return int(b) - int(w)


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
) -> None:
    r = _require_rules()
    playable = _playable_count_from_init()

    # Always ensure the output directory exists.
    # (Without this, the first shard flush can fail if the directory is missing,
    # and with long games it can look like nothing is happening.)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    solver = EndgameSolver(max_cache_entries=int(solver_cache))

    engine = None
    model = None
    if mcts_leaf_eval == "cnn":
        from ..ai_interface import AIEngine

        engine = AIEngine()
        model = engine.model
        try:  # best-effort: torch might not exist in minimal installs
            import torch  # type: ignore

            dev = next(model.parameters()).device
            print(
                f"[full_game_generator] worker={int(worker_id)}/{int(workers)} cnn model device={dev} cuda_available={torch.cuda.is_available()}",
                flush=True,
            )
        except Exception:
            pass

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
            write_npz_gz(path, arrays)
            for k in acc.keys():
                acc[k].clear()

        _flush_one("white", white_acc)
        _flush_one("black", black_acc)

    start_game = 0
    shard_idx = 0
    # Make workers independent even if they hit similar positions.
    rng = np.random.default_rng(int(seed) + 1000 * int(worker_id))
    if bool(resume):
        out_dir.mkdir(parents=True, exist_ok=True)
        state = None
        # Prefer per-worker resume state when using multiple workers.
        if int(workers) > 1:
            state_path = resume_state_path_worker(out_dir, int(worker_id))
            if state_path.exists():
                try:
                    state = json.loads(state_path.read_text())
                except Exception:
                    state = None
        else:
            state = load_resume_state(out_dir)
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
        game_iter = _TQDM(game_iter, desc="self-play(full)", unit="game")

    local_games_done = 0
    last_state_write = 0.0

    for g in game_iter:
        if int(workers) > 1 and (int(g) % int(workers)) != int(worker_id):
            continue
        pos = r.init_position()
        ply = 0
        max_plies = int(3 * int(playable) + 10)
        while not _is_terminal(pos):
            if int(ply) > int(max_plies):
                raise RuntimeError(
                    f"Runaway game detected: worker={int(worker_id)} game={int(g)} ply={int(ply)} playable={int(playable)}. "
                    "This usually indicates illegal/no-op moves or a rules/encoding mismatch."
                )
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

                mcts = MCTS(policy_value_fn=policy_value_fn, c_puct=float(mcts_c_puct), sims=int(mcts_sims))
                root = Node(pos=pos, to_play=int(turn))
                best_action, pi = mcts.search(root)

                # Value label: use the MCTS root's backed-up value estimate.
                # This tends to be a stronger training signal than the raw
                # leaf evaluator value at the root (especially for rollout/material).
                value = float(np.clip(float(root.q()), -1.0, 1.0))

                if should_record:
                    x = encode_position(pos, turn)
                    board = _board_numpy(pos)
                    acc = white_acc if turn == WHITE else black_acc
                    acc["x"].append(x)
                    acc["board"].append(board)
                    acc["turn"].append(np.int8(turn))
                    acc["policy"].append(pi.astype(np.float32, copy=False))
                    acc["value"].append(np.float32(value))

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

            # Progress heartbeat for single-worker runs.
            # Multi-worker runs already write per-worker states during the game.
            if bool(resume) and int(workers) == 1:
                now = time.time()
                if (now - float(last_state_write)) >= 0.5:
                    st = {
                        "games_done": int(g),
                        "local_games_done": int(local_games_done),
                        "in_game_ply": int(ply),
                        "playable": int(playable),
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
                    atomic_write_json(resume_state_path(out_dir), st)
                    last_state_write = now

            # Heartbeat/progress state so the parent process can show progress/ETA
            # even when games are slow (update within a game, not only after it ends).
            if int(workers) > 1:
                now = time.time()
                if (now - float(last_state_write)) >= 0.5:
                    st = {
                        "games_done": int(g + 1),
                        "local_games_done": int(local_games_done),
                        "in_game_ply": int(ply),
                        "playable": int(playable),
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
                    atomic_write_json(resume_state_path_worker(out_dir, int(worker_id)), st)
                    last_state_write = now

        local_games_done += 1

        # Write a post-game progress update so the parent can observe completed
        # games even if the worker finishes quickly or exits after its last game.
        if int(workers) > 1:
            st = {
                "games_done": int(g + 1),
                "local_games_done": int(local_games_done),
                "in_game_ply": 0,
                "playable": int(playable),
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
            atomic_write_json(resume_state_path_worker(out_dir, int(worker_id)), st)

        if _TQDM is None and local_games_done % 25 == 0:
            print(f"Worker {int(worker_id)} played {local_games_done} games...", flush=True)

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
                    atomic_write_json(resume_state_path_worker(out_dir, int(worker_id)), st)
                else:
                    atomic_write_json(resume_state_path(out_dir), st)

    flush(shard_idx)
    if int(workers) > 1:
        st = {
            "games_done": int(games),
            "local_games_done": int(local_games_done),
            "in_game_ply": 0,
            "playable": int(playable),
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
        atomic_write_json(resume_state_path_worker(out_dir, int(worker_id)), st)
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
            atomic_write_json(resume_state_path_worker(out_dir, int(worker_id)), st)
        else:
            atomic_write_json(resume_state_path(out_dir), st)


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

    # Always write a manifest so the dataset settings are easy to recover later.
    _write_dataset_manifest(out_dir=out_dir, games=int(games), workers=int(workers), **kwargs)

    if workers == 1:
        generate_fullgame_dataset(out_dir=out_dir, games=games, workers=1, worker_id=0, **kwargs)
        _mark_dataset_manifest_completed(out_dir, status="completed")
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

    _monitor_workers(procs, out_dir=out_dir, workers=workers, games=games)


def _monitor_workers(procs: List[mp.Process], *, out_dir: Path, workers: int, games: int) -> None:
    # Aggregated progress for multi-worker runs.
    # tqdm is only used in the parent process to avoid messy concurrent bars.
    bar = None
    if _TQDM is not None:
        bar = _TQDM(total=int(games), desc="self-play(full)", unit="game")
        bar.n = 0
        bar.refresh()

    def read_done(wid: int) -> float:
        state_path = resume_state_path_worker(out_dir, int(wid))
        if not state_path.exists():
            return 0.0
        try:
            st = json.loads(state_path.read_text())
            if "local_games_done" in st:
                done = float(int(st.get("local_games_done", 0)))
                ply = float(int(st.get("in_game_ply", 0)))
                playable = float(int(st.get("playable", 0)))
                if playable > 0 and ply > 0:
                    frac = min(0.999, ply / playable)
                    done += float(frac)
                return float(done)
            # Backward compat: approximate from shard index.
            sg = int(st.get("shard_games", 0))
            si = int(st.get("shard_idx_next", 0))
            return float(int(sg * si)) if sg > 0 else 0.0
        except Exception:
            return 0.0

    def _fmt_hms(seconds: float) -> str:
        s = int(max(0.0, float(seconds)))
        h = s // 3600
        m = (s % 3600) // 60
        sec = s % 60
        if h > 0:
            return f"{h:d}:{m:02d}:{sec:02d}"
        return f"{m:d}:{sec:02d}"

    start_t = time.time()
    last_update = start_t
    last_print = start_t
    last_done = 0
    while True:
        alive = any(p.is_alive() for p in procs)
        now = time.time()
        if (now - last_update) >= 1.0:
            done = 0.0
            for wid in range(workers):
                done += read_done(wid)
            if done > float(int(games)):
                done = float(int(games))

            if bar is not None:
                bar.n = float(done)
                bar.refresh()

            # Periodic plain-text progress with ETA (useful when tqdm output is not visible).
            if (now - last_print) >= 10.0:
                dt = max(1e-6, now - last_print)
                rate = float(done - float(last_done)) / float(dt)
                remaining = float(int(games) - float(done))
                eta_s = remaining / rate if rate > 0 else float("inf")
                elapsed_s = now - start_t
                eta_txt = _fmt_hms(eta_s) if np.isfinite(eta_s) else "?"
                print(
                    f"progress: {done:.1f}/{int(games)} games | elapsed {_fmt_hms(elapsed_s)} | eta {eta_txt}",
                    flush=True,
                )
                last_print = now
                last_done = float(done)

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
        _mark_dataset_manifest_completed(out_dir, status="failed")
        raise RuntimeError(f"Some workers failed: exit_codes={exit_codes}")

    _mark_dataset_manifest_completed(out_dir, status="completed")


# ---------------------------------------------------------------------------
# Sparring generator: cnn-mcts vs heuristic (Rookie-proxy) opponent.
#
# Pure self-play never exposes the net to a tactical alpha-beta opponent, so its
# value head can't learn that a midgame position is lost to a Rookie-style line.
# This path plays cnn-mcts against the client.c heuristic (the same eval Rookie
# uses), alternating colors each game, and records:
#   - non-endgame, both sides -> MCTS visit policy (AlphaZero-correct; NO one-hot
#                                imitation -- v9 showed imitation regresses, it
#                                does not transfer to a searching net at inference)
#   - endgame (<= cutoff)     -> exact solver policy, both sides
#   - value (every position)  -> TRUE terminal outcome (Monte-Carlo return) from
#                                that position's to-move perspective. Calibrates
#                                the value head against a strong opponent, which
#                                root.q() self-play estimates cannot.
# The heuristic only drives the moves it PLAYS (adversarial line); policy labels
# on its turns are still MCTS-pi, so the trajectory is off-policy but the targets
# are consistent across the whole dataset.
# ---------------------------------------------------------------------------


def generate_sparring_dataset(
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
    opponent_depths: Sequence[int],
    resume: bool,
    worker_id: int = 0,
    workers: int = 1,
) -> None:
    from ..tools.arena import HeuristicAgent

    r = _require_rules()
    playable = _playable_count_from_init()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    solver = EndgameSolver(max_cache_entries=int(solver_cache))
    # One agent per requested depth; a random depth is picked PER GAME so the net
    # spars across the whole Rookie depth band (3-7) and can't overfit one style
    # (v10 overfit a single depth: good vs d2, worse vs d3).
    depth_list = [int(d) for d in opponent_depths]
    heuristics = {d: HeuristicAgent(depth=d) for d in depth_list}

    model = None
    if mcts_leaf_eval == "cnn":
        from ..ai_interface import AIEngine

        engine = AIEngine()
        model = engine.model
        try:
            import torch  # type: ignore

            dev = next(model.parameters()).device
            print(
                f"[sparring] worker={int(worker_id)}/{int(workers)} cnn model device={dev} "
                f"cuda_available={torch.cuda.is_available()} opp=heuristic(depths={depth_list})",
                flush=True,
            )
        except Exception:
            pass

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
            path = out_dir / f"fullgame_{prefix}_w{int(worker_id):02d}_s{shard_idx:04d}.npz.gz"
            write_npz_gz(path, arrays)
            for k in acc.keys():
                acc[k].clear()

        _flush_one("white", white_acc)
        _flush_one("black", black_acc)

    def cnn_policy_value_fn(p: Any, to_play_color: int) -> Tuple[np.ndarray, float]:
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

        assert model is not None
        x = encode_position(p, to_play_color)
        logits, v = model.forward_numpy(x)
        legal_mask = pri > 0
        masked = np.where(legal_mask, logits, -1e30).astype(np.float64)
        if not np.isfinite(masked).any():
            return pri, float(v)
        z = masked - float(np.max(masked))
        pexp = np.exp(z, dtype=np.float64)
        pexp[~legal_mask] = 0.0
        s = float(pexp.sum())
        if s > 0:
            pri = (pexp / s).astype(np.float32)
        return pri, float(v)

    start_game = 0
    shard_idx = 0
    rng = np.random.default_rng(int(seed) + 1000 * int(worker_id))
    if bool(resume):
        state_path = resume_state_path_worker(out_dir, int(worker_id)) if int(workers) > 1 else resume_state_path(out_dir)
        if state_path.exists():
            try:
                state = json.loads(state_path.read_text())
                start_game = int(state.get("games_done", 0))
                shard_idx = int(state.get("shard_idx_next", 0))
                rng_state = state.get("rng_state")
                if isinstance(rng_state, dict):
                    rng = np.random.default_rng()
                    rng.bit_generator.state = rng_state
            except Exception:
                pass

    local_games_done = 0
    last_state_write = 0.0

    def write_state(g_done: int, ply: int, final: bool = False) -> None:
        st = {
            "games_done": int(g_done),
            "local_games_done": int(local_games_done),
            "in_game_ply": int(ply),
            "playable": int(playable),
            "shard_idx_next": int(shard_idx),
            "seed": int(seed),
            "endgame_empties": int(endgame_empties),
            "shard_games": int(shard_games),
            "opponent": "heuristic",
            "opponent_depths": list(depth_list),
            "rng_state": rng.bit_generator.state,
        }
        if int(workers) > 1:
            atomic_write_json(resume_state_path_worker(out_dir, int(worker_id)), st)
        else:
            atomic_write_json(resume_state_path(out_dir), st)

    for g in range(int(start_game), int(games)):
        if int(workers) > 1 and (int(g) % int(workers)) != int(worker_id):
            continue
        # Alternate which color the heuristic plays so the net learns both sides.
        heuristic_color = BLACK if (int(g) % 2 == 0) else WHITE
        # Pick the sparring depth for THIS game (mixed-depth band).
        game_depth = depth_list[int(rng.integers(0, len(depth_list)))]
        heuristic = heuristics[game_depth]
        pos = r.init_position()
        ply = 0
        max_plies = int(3 * int(playable) + 10)
        # Buffer (acc, turn) per recorded position; value filled from terminal outcome.
        traj: List[Tuple[Dict[str, List[np.ndarray]], int, np.ndarray, np.ndarray, np.ndarray]] = []

        while not _is_terminal(pos):
            if int(ply) > int(max_plies):
                raise RuntimeError(f"Runaway game: worker={int(worker_id)} game={int(g)} ply={int(ply)}")
            empties = _empty_count(pos)
            turn = _color_to_int(pos.turn)
            should_record = (record_every <= 1) or (ply % int(record_every) == 0) or (empties <= int(endgame_empties))

            if empties <= int(endgame_empties):
                # Exact endgame for both sides (best possible teacher + play).
                solved = solver.solve(pos)
                policy = _policy_soft(solved.best_actions)
                chosen = int(solved.best_actions[int(rng.integers(0, len(solved.best_actions)))])
            else:
                # AlphaZero-correct sparring: MCTS visit policy is the label for BOTH
                # sides (no one-hot imitation -- imitation conflicts with the MCTS/solver
                # label distribution and does not transfer, since at inference the net
                # searches rather than replaying memorized heuristic moves).
                mcts = MCTS(policy_value_fn=cnn_policy_value_fn, c_puct=float(mcts_c_puct), sims=int(mcts_sims))
                root = Node(pos=pos, to_play=int(turn))
                best_action, pi = mcts.search(root)
                policy = pi.astype(np.float32, copy=False)
                if turn == heuristic_color:
                    # Heuristic (Rookie-proxy) drives the move actually PLAYED so the
                    # trajectory stays an adversarial Rookie-style line; the policy LABEL
                    # stays MCTS-pi and the value label is the true terminal return,
                    # which calibrates the value head against a tactical opponent.
                    chosen = int(heuristic.select(pos, turn))
                else:
                    # CNN side: play the search result.
                    chosen = int(best_action)
                    if float(mcts_temperature) > 0:
                        chosen = _sample_from_policy(pi, rng=rng, temperature=float(mcts_temperature))

            if should_record:
                acc = white_acc if turn == WHITE else black_acc
                traj.append((acc, int(turn), encode_position(pos, turn), _board_numpy(pos), policy))

            if chosen == ACTIONS - 1:
                pos = r.apply_null_move(pos)
            else:
                pos = r.apply_move(pos, chosen // W, chosen % W, _color_to_cchar(turn))
            ply += 1

            if int(workers) > 1:
                now = time.time()
                if (now - float(last_state_write)) >= 0.5:
                    write_state(int(g), int(ply))
                    last_state_write = now

        # Game over: assign true terminal-outcome value to every buffered position.
        for acc, turn, x, board, policy in traj:
            value = float(np.clip(float(_terminal_diff(pos, turn)) / float(playable), -1.0, 1.0))
            acc["x"].append(x)
            acc["board"].append(board)
            acc["turn"].append(np.int8(turn))
            acc["policy"].append(policy)
            acc["value"].append(np.float32(value))

        local_games_done += 1
        if int(workers) > 1:
            write_state(int(g + 1), 0)
        if _TQDM is None and local_games_done % 25 == 0:
            print(f"[sparring] worker {int(worker_id)} played {local_games_done} games...", flush=True)

        if local_games_done > 0 and (local_games_done % int(shard_games) == 0):
            flush(shard_idx)
            shard_idx += 1
            if bool(resume):
                write_state(int(g + 1), 0)

    flush(shard_idx)
    if bool(resume):
        shard_idx += 1
        write_state(int(games), 0, final=True)


def _sparring_worker_entry(kwargs: Dict[str, Any]) -> None:
    generate_sparring_dataset(**kwargs)


def generate_sparring_dataset_parallel(
    *,
    out_dir: Path,
    games: int,
    workers: int,
    **kwargs: Any,
) -> None:
    workers = int(max(1, workers))
    _write_dataset_manifest(out_dir=out_dir, games=int(games), workers=int(workers), opponent="heuristic", **kwargs)

    if workers == 1:
        generate_sparring_dataset(out_dir=out_dir, games=games, workers=1, worker_id=0, **kwargs)
        _mark_dataset_manifest_completed(out_dir, status="completed")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    procs: List[mp.Process] = []
    for wid in range(workers):
        k = dict(kwargs)
        k.update({"out_dir": out_dir, "games": int(games), "workers": int(workers), "worker_id": int(wid)})
        p = ctx.Process(target=_sparring_worker_entry, args=(k,))
        p.daemon = False
        p.start()
        procs.append(p)

    _monitor_workers(procs, out_dir=out_dir, workers=workers, games=games)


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
    p.add_argument("--color-swap-augment", action=argparse.BooleanOptionalAction, default=False,
                   help="(disabled — encoding is already canonical; color-swap produces exact duplicates)")
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--opponent", type=str, choices=["none", "heuristic"], default="none",
                   help="none = pure self-play (default); heuristic = sparring vs client.c alpha-beta (Rookie proxy)")
    p.add_argument("--opponent-depth", type=str, default="4",
                   help="alpha-beta depth(s) for the heuristic sparring opponent; comma list picks a "
                        "random depth per game (e.g. 2,3,4). Real Rookie is 3-7.")

    args = p.parse_args(argv)
    opponent_depths = [int(x) for x in str(args.opponent_depth).split(",") if str(x).strip() != ""]

    if str(args.opponent) == "heuristic":
        generate_sparring_dataset_parallel(
            out_dir=args.out,
            games=int(args.games),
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
            opponent_depths=opponent_depths,
            resume=bool(args.resume),
        )
        return 0

    generate_fullgame_dataset_parallel(
        out_dir=args.out,
        games=int(args.games),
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
