from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Tuple

import numpy as np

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


def _find_checkpoint_path() -> Optional[str]:
    import os

    model_path = os.environ.get("HEXOTHELLO_MODEL_PATH")
    if model_path:
        return model_path

    default = Path("models/hexcnn_endgame.pt")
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
        return m

    try:
        import torch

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
        print(f"[hexothello_ai] loaded model checkpoint: {model_path}")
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
            logits, value = self.model.forward_numpy(x)

        # Mask illegal actions hard.
        masked_logits = np.where(legal_mask, logits, -1e30).astype(np.float32)

        # If all masked (should only happen if no moves), pick NULL_MOVE.
        if not np.isfinite(masked_logits).any():
            null_action = ACTIONS - 1
            return InferenceResult(action=null_action, ranked_actions=[null_action])

        ranked = np.argsort(-masked_logits).tolist()
        return InferenceResult(action=ranked[0], ranked_actions=ranked)

    def select_move(self, pos: Any, color: int) -> Tuple[int, int]:
        """Return (row, col) or (NULL_MOVE, 0) for null."""
        result = self.rank_actions(pos, color)
        r, c = action_to_move(result.action)
        return (r, c)


# ---- C/C++ embedding-friendly API ----

_DEFAULT_ENGINE: Optional[AIEngine] = None


def select_action_from_c(
    board: np.ndarray,
    turn: int,
    color: int,
    legal_mask: np.ndarray,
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
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = AIEngine()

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
    return int(np.argmax(masked_logits))
