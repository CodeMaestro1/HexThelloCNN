from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import os
import time

try:
    import hexothello_rules as rules  # type: ignore
except Exception:  # pragma: no cover
    rules = None

from .encoding.board_encoder import (
    ACTIONS,
    action_to_move,
    encode_board,
    encode_position,
    legal_mask_from_rules,
)

from .solve.endgame_solver import EndgameSolver


_PLAYABLE_COUNT: Optional[int] = None


def _playable_count() -> int:
    """Number of playable squares (non-out-of-bound) for value normalization."""
    global _PLAYABLE_COUNT
    if _PLAYABLE_COUNT is not None:
        return int(_PLAYABLE_COUNT)
    if rules is None:
        # Fallback for environments without the compiled rules module.
        _PLAYABLE_COUNT = int(15 * 15)
        return int(_PLAYABLE_COUNT)
    pos0 = rules.init_position()
    b = np.asarray(rules.board_numpy(pos0), dtype=np.int8)
    oob = int(getattr(rules, "OUT_OF_BOUND", 4))
    _PLAYABLE_COUNT = int(np.sum(b != oob))
    return int(_PLAYABLE_COUNT)


def _terminal_value_norm(pos: Any, perspective_color: int) -> float:
    """Terminal value in [-1, 1] approx: disc-diff / playable."""
    w, b = pos.score
    diff = (int(w) - int(b)) if int(perspective_color) == 0 else (int(b) - int(w))
    return float(diff) / float(_playable_count())


def _material_value_norm(pos: Any, perspective_color: int) -> float:
    return _terminal_value_norm(pos, perspective_color)


def _rollout_value_norm(
    pos: Any,
    perspective_color: int,
    rng: np.random.Generator,
    max_plies: int,
) -> float:
    """Random playout value, matching the dataset generator's rollout evaluator."""
    if rules is None:
        return 0.0

    from .utils.rules import color_to_cchar as _color_to_cchar
    from .utils.rules import color_to_int as _color_to_int

    p = pos
    for _ in range(int(max_plies)):
        turn_i = int(_color_to_int(p.turn))
        other = 1 - int(turn_i)
        if (not bool(rules.can_move(p, _color_to_cchar(turn_i)))) and (not bool(rules.can_move(p, _color_to_cchar(other)))):
            return float(_terminal_value_norm(p, perspective_color))

        legal = rules.legal_moves(p, _color_to_cchar(turn_i))
        if len(legal) == 0:
            p = rules.apply_null_move(p)
            continue

        rr, cc = legal[int(rng.integers(0, len(legal)))]
        p = rules.apply_move(p, int(rr), int(cc), _color_to_cchar(turn_i))

    # Non-terminal cutoff: approximate with current material.
    return float(_material_value_norm(p, perspective_color))


def _find_checkpoint_path() -> Optional[str]:
    import os

    model_path = os.environ.get("HEXOTHELLO_MODEL_PATH")
    if model_path:
        return model_path

    default = Path("models/hexcnn_mct_v2.pt")
    if default.exists():
        return str(default)
    return None

def _load_model_class():
    try:
        from .model.hex_cnn import HexPolicyValueNet  # type: ignore

        return HexPolicyValueNet
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Torch model is not available. Install with `pip install -e cnn_client[ml]` "
            "(or install torch) to use AIEngine/model inference."
        ) from e


def _load_model_instance(model: Optional[Any] = None) -> Any:
    """Create a model instance, optionally loading from checkpoint.

    If the checkpoint contains a saved `cfg`, we build the model with that config.
    """

    ModelCls = _load_model_class()
    model_path = _find_checkpoint_path()
    if not model_path:
        m = model or ModelCls()
        m.eval()
        # Optional device placement even without a checkpoint.
        try:
            import torch  # type: ignore

            device_req = os.environ.get("HEXOTHELLO_DEVICE", "cpu").strip() or "cpu"
            if device_req.lower() in ("gpu",):
                device_req = "cuda"
            if device_req.lower().startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError(
                    f"HEXOTHELLO_DEVICE={device_req} requested but CUDA is not available. "
                    "Install a CUDA-enabled PyTorch build and ensure a GPU is visible."
                )
            m.to(torch.device(device_req))
        except Exception:
            # Keep CPU model if torch/CUDA isn't available.
            pass
        return m

    try:
        import torch

        device_req = os.environ.get("HEXOTHELLO_DEVICE", "cpu").strip() or "cpu"
        if device_req.lower() in ("gpu",):
            device_req = "cuda"
        if device_req.lower().startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"HEXOTHELLO_DEVICE={device_req} requested but CUDA is not available. "
                "Install a CUDA-enabled PyTorch build and ensure a GPU is visible."
            )
        device = torch.device(device_req)

        # Load checkpoint weights on CPU first (more portable), then move the model.
        try:
            ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
        except TypeError:  # pragma: no cover
            ckpt = torch.load(model_path, map_location="cpu")
        cfg = ckpt.get("cfg") if isinstance(ckpt, dict) else None
        if model is None:
            if isinstance(cfg, dict):
                from .model.hex_cnn import ModelConfig  # type: ignore

                m = ModelCls(ModelConfig(**cfg))
            else:
                m = ModelCls()
        else:
            m = model

        state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        m.load_state_dict(state, strict=True)
        m.eval()
        m.to(device)
        print(f"[hexothello_ai] loaded model checkpoint: {model_path} (device={device})")
        return m
    except Exception as e:
        raise RuntimeError(f"Failed to load model checkpoint from {model_path}: {e}")


@dataclass(frozen=True)
class InferenceResult:
    action: int
    ranked_actions: List[int]


class AIEngine:
    """High-level AI engine used by the C client (via embedding) or by Python self-play.

    No legality in Python:
    - obtains legal mask from `hexothello_rules`
    - masks logits before selecting
    """

    def __init__(self, model: Optional[HexPolicyValueNet] = None):
        self.model = _load_model_instance(model)

    def rank_actions(self, pos: Any, color: int) -> InferenceResult:
        if rules is None:
            raise RuntimeError(
                "hexothello_rules is not available. rank_actions() requires the compiled rules module. "
                "Build it with `pip install -e cnn_client`."
            )
        x = encode_position(pos, color)
        legal_mask = legal_mask_from_rules(pos, color)

        with np.errstate(over="ignore", invalid="ignore"):
            logits, _value = self.model.forward_numpy(x)

        masked_logits = np.where(legal_mask, logits, -1e30).astype(np.float32)
        if not np.isfinite(masked_logits).any():
            null_action = ACTIONS - 1
            return InferenceResult(action=null_action, ranked_actions=[null_action])

        ranked = np.argsort(-masked_logits).tolist()
        return InferenceResult(action=int(ranked[0]), ranked_actions=[int(a) for a in ranked])

    def select_move(self, pos: Any, color: int) -> Tuple[int, int]:
        """Return (row, col) or (NULL_MOVE, 0) for null."""
        result = self.rank_actions(pos, color)
        r, c = action_to_move(result.action)
        return (r, c)


_RNG: Optional[np.random.Generator] = None


def _rng() -> np.random.Generator:
    global _RNG
    if _RNG is None:
        seed_env = os.environ.get("HEXOTHELLO_SAMPLE_SEED")
        if seed_env is not None and seed_env.strip() != "":
            try:
                seed = int(seed_env)
            except Exception:
                seed = int(time.time_ns() & 0xFFFFFFFF)
        else:
            seed = int(time.time_ns() & 0xFFFFFFFF)
        _RNG = np.random.default_rng(seed)
    return _RNG


def _env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    if v is None:
        return float(default)
    try:
        return float(v)
    except Exception:
        return float(default)


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    if v is None:
        return int(default)
    try:
        return int(v)
    except Exception:
        return int(default)


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None:
        return bool(default)
    v = v.strip().lower()
    if v in ("1", "true", "yes", "y", "on"):
        return True
    if v in ("0", "false", "no", "n", "off"):
        return False
    return bool(default)


def _sample_action(masked_logits: np.ndarray, legal_mask: np.ndarray) -> int:
    """Optionally sample an action for diversity.

    Default remains deterministic argmax.

    Env vars:
    - HEXOTHELLO_SAMPLE=1 enables sampling.
    - HEXOTHELLO_TEMPERATURE (float, default 1.0)
    - HEXOTHELLO_TOPK (int, default 0 meaning 'no top-k')
    - HEXOTHELLO_EPSILON (float, default 0.0) random legal with prob epsilon
    """

    if not _env_bool("HEXOTHELLO_SAMPLE", default=False):
        return int(np.argmax(masked_logits))

    legal_mask = np.asarray(legal_mask, dtype=np.bool_)
    legal_idx = np.flatnonzero(legal_mask)
    if legal_idx.size == 0:
        return int(np.argmax(masked_logits))

    eps = float(_env_float("HEXOTHELLO_EPSILON", 0.0))
    if eps > 0 and _rng().random() < eps:
        return int(legal_idx[int(_rng().integers(0, legal_idx.size))])

    topk = int(_env_int("HEXOTHELLO_TOPK", 0))
    temp = float(_env_float("HEXOTHELLO_TEMPERATURE", 1.0))
    if temp <= 0:
        temp = 1.0

    logits_legal = masked_logits[legal_idx].astype(np.float64, copy=False)

    if topk > 0 and topk < int(logits_legal.size):
        # Keep only top-k within the legal set.
        k = int(topk)
        sel = np.argpartition(-logits_legal, kth=k - 1)[:k]
        legal_idx = legal_idx[sel]
        logits_legal = logits_legal[sel]

    # Softmax with temperature.
    z = (logits_legal - float(np.max(logits_legal))) / float(temp)
    p = np.exp(z)
    s = float(p.sum())
    if not np.isfinite(s) or s <= 0:
        return int(legal_idx[int(np.argmax(logits_legal))])
    p = p / s

    pick = int(_rng().choice(int(legal_idx.size), p=p))
    return int(legal_idx[pick])


def _sample_from_policy(policy: np.ndarray, temperature: float) -> int:
    """Sample an action from a probability distribution.

    Used to optionally add diversity to MCTS play by sampling from the
    visit-count policy.
    """

    p = np.asarray(policy, dtype=np.float64)
    if p.ndim != 1:
        p = p.reshape(-1)

    if float(temperature) <= 0.0:
        return int(np.argmax(p))

    if float(temperature) != 1.0:
        p = np.power(np.clip(p, 0.0, None), 1.0 / float(temperature))

    s = float(p.sum())
    if not np.isfinite(s) or s <= 0.0:
        return int(np.argmax(policy))

    p = p / s
    return int(_rng().choice(int(p.size), p=p))


# ---- C/C++ embedding-friendly API ----

_DEFAULT_ENGINE: Optional[AIEngine] = None
_DEFAULT_SOLVER: Optional[EndgameSolver] = None


def select_action_from_c(
    board: np.ndarray,
    turn: int,
    color: int,
    legal_mask: np.ndarray,
    use_mcts: bool = False,
) -> int:
    """Select an action given raw arrays.

    Parameters are intended to be passed from a C/C++ client:
    - board: int8[H,W] with values from C constants (WHITE/BLACK/EMPTY/OUT_OF_BOUND)
    - turn: {WHITE, BLACK}
    - color: the client/player color to move
    - legal_mask: bool[A] where A=H*W+1

    Returns:
      action index in [0, A)
        """
    debug = bool(_env_bool("HEXOTHELLO_DEBUG", default=False))

    # ---- Endgame exact solver (minimax) ----
    # Default behavior: if we're in the last N empties, prefer the exact solver.
    # This matches the dataset generator which uses exact labels in endgame.
    endgame_empties = int(_env_int("HEXOTHELLO_ENDGAME_EMPTIES", 10))
    use_solver = bool(_env_bool("HEXOTHELLO_ENDGAME_SOLVER", default=True))

    if use_solver and rules is not None and endgame_empties >= 0:
        b = np.asarray(board, dtype=np.int8)
        empty_v = int(getattr(rules, "EMPTY", 2))
        empties = int(np.sum(b == empty_v))
        if debug:
            print(
                f"[hexothello_ai] select_action_from_c: empties={empties} turn={int(turn)} use_mcts={bool(use_mcts)} endgame_empties={int(endgame_empties)}",
                flush=True,
            )
        if empties <= int(endgame_empties):
            global _DEFAULT_SOLVER
            if _DEFAULT_SOLVER is None:
                cache_entries = int(_env_int("HEXOTHELLO_SOLVER_CACHE", 50_000))
                _DEFAULT_SOLVER = EndgameSolver(max_cache_entries=cache_entries)

            pos = rules.position_from_numpy(b, int(turn))
            solved = _DEFAULT_SOLVER.solve(pos)
            if debug:
                print(
                    f"[hexothello_ai] endgame solver: best_actions={len(solved.best_actions)} value_diff={int(solved.value_diff)}",
                    flush=True,
                )
            if len(solved.best_actions) == 0:
                return int(ACTIONS - 1)
            if bool(_env_bool("HEXOTHELLO_SOLVER_SAMPLE", default=False)) and len(solved.best_actions) > 1:
                i = int(_rng().integers(0, len(solved.best_actions)))
                return int(solved.best_actions[i])
            return int(solved.best_actions[0])

    # Model-backed policy / MCTS needs the Torch model.
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = AIEngine()

    if bool(use_mcts):
        if rules is None:
            raise RuntimeError(
                "hexothello_rules is not available. MCTS requires the compiled rules module. "
                "Build it with `pip install -e cnn_client`."
            )

        from .mcts.mcts import MCTS, Node

        # Build an authoritative Position from the raw board for state transitions.
        pos = rules.position_from_numpy(np.asarray(board, dtype=np.int8), int(turn))
        to_play = int(turn)

        leaf_eval = os.environ.get("HEXOTHELLO_MCTS_LEAF_EVAL", "cnn").strip().lower() or "cnn"
        sims = int(_env_int("HEXOTHELLO_MCTS_SIMS", 96))
        c_puct = float(_env_float("HEXOTHELLO_MCTS_C_PUCT", 1.5))
        if debug:
            print(
                f"[hexothello_ai] MCTS: leaf_eval={leaf_eval} sims={sims} c_puct={c_puct}",
                flush=True,
            )

        def policy_value_fn(p: Any, to_play_color: int) -> Tuple[np.ndarray, float]:
            to_play_color = int(to_play_color)

            # Always compute legality from rules (authoritative).
            lm = legal_mask_from_rules(p, int(to_play_color))
            legal_idx = np.flatnonzero(lm)

            # Prior: either from CNN logits (cnn) or uniform over legal (rollout/material).
            if leaf_eval in ("rollout", "material"):
                pri = np.zeros((ACTIONS,), dtype=np.float32)
                if legal_idx.size == 0:
                    pri[ACTIONS - 1] = 1.0
                else:
                    pri[legal_idx] = 1.0 / float(legal_idx.size)

                if leaf_eval == "material":
                    v = float(_material_value_norm(p, to_play_color))
                else:
                    max_plies = int(_env_int("HEXOTHELLO_MCTS_ROLLOUT_MAX_PLIES", 80))
                    rollouts = int(_env_int("HEXOTHELLO_MCTS_ROLLOUTS_PER_LEAF", 1))
                    vv = 0.0
                    for _ in range(int(max(1, rollouts))):
                        vv += float(_rollout_value_norm(p, to_play_color, _rng(), max_plies=max_plies))
                    v = float(vv / float(max(1, rollouts)))
                return pri, float(np.clip(v, -1.0, 1.0))

            # cnn
            x = encode_position(p, int(to_play_color))
            logits, v = _DEFAULT_ENGINE.model.forward_numpy(x)
            masked = np.where(lm, logits, -1e30).astype(np.float64)
            if not np.isfinite(masked).any():
                pri = np.zeros((ACTIONS,), dtype=np.float32)
                pri[ACTIONS - 1] = 1.0
                return pri, float(v)
            mmax = float(np.max(masked))
            z = masked - mmax
            pexp = np.exp(z, dtype=np.float64)
            pexp[~lm] = 0.0
            s = float(pexp.sum())
            pri = (pexp / s).astype(np.float32) if s > 0 else (lm.astype(np.float32) / float(lm.sum()))
            return pri, float(v)

        mcts = MCTS(policy_value_fn=policy_value_fn, c_puct=c_puct, sims=sims)
        root = Node(pos=pos, to_play=to_play)
        a_argmax, pi = mcts.search(root)

        mcts_temp = float(_env_float("HEXOTHELLO_MCTS_TEMPERATURE", 0.0))
        a = int(a_argmax)
        if mcts_temp > 0.0:
            a = int(_sample_from_policy(pi, temperature=mcts_temp))

        if debug:
            extra = f" temp={mcts_temp:g} (sampled)" if mcts_temp > 0.0 else ""
            print(f"[hexothello_ai] MCTS selected action={int(a)}{extra}", flush=True)
        return int(a)

    x = encode_board(board, turn, color)
    logits, _value = _DEFAULT_ENGINE.model.forward_numpy(x)

    h, w = np.asarray(board).shape
    actions = int(h * w + 1)

    legal_mask = np.asarray(legal_mask, dtype=np.bool_)
    if legal_mask.shape != (actions,):
        raise ValueError(f"legal_mask must have shape {(actions,)}, got {legal_mask.shape}")

    masked_logits = np.where(legal_mask, logits, -1e30).astype(np.float32)
    if not np.isfinite(masked_logits).any():
        return actions - 1
    return int(_sample_action(masked_logits, legal_mask))
