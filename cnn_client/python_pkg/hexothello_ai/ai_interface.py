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
    # ---- Endgame exact solver (minimax) ----
    # Default behavior: if we're in the last N empties, prefer the exact solver.
    # This matches the dataset generator which uses exact labels in endgame.
    endgame_empties = int(_env_int("HEXOTHELLO_ENDGAME_EMPTIES", 10))
    use_solver = bool(_env_bool("HEXOTHELLO_ENDGAME_SOLVER", default=True))

    if use_solver and rules is not None and endgame_empties >= 0:
        b = np.asarray(board, dtype=np.int8)
        empty_v = int(getattr(rules, "EMPTY", 2))
        empties = int(np.sum(b == empty_v))
        if empties <= int(endgame_empties):
            global _DEFAULT_SOLVER
            if _DEFAULT_SOLVER is None:
                cache_entries = int(_env_int("HEXOTHELLO_SOLVER_CACHE", 50_000))
                _DEFAULT_SOLVER = EndgameSolver(max_cache_entries=cache_entries)

            pos = rules.position_from_numpy(b, int(turn))
            solved = _DEFAULT_SOLVER.solve(pos)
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

        def policy_value_fn(p: Any, to_play_color: int) -> Tuple[np.ndarray, float]:
            x = encode_position(p, int(to_play_color))
            logits, v = _DEFAULT_ENGINE.model.forward_numpy(x)
            # Mask illegal and build a normalized prior over legal actions.
            lm = legal_mask_from_rules(p, int(to_play_color))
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

        sims = int(_env_int("HEXOTHELLO_MCTS_SIMS", 96))
        c_puct = float(_env_float("HEXOTHELLO_MCTS_C_PUCT", 1.5))
        mcts = MCTS(policy_value_fn=policy_value_fn, c_puct=c_puct, sims=sims)
        root = Node(pos=pos, to_play=to_play)
        a, _pi = mcts.search(root)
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
