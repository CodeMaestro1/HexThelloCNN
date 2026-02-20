"""Dataset generation/loading utilities.

Full-game dataset generation is now preferred, as it provides more usefull 
games for training and evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np

from ..utils.shard_io import load_npz_gz


def generate_fullgame_dataset_parallel(out_dir: Path, games: int, workers: int = 1, **kwargs: Any) -> None:
    # Lazy import keeps import-time dependencies low.
    from .full_game_generator import generate_fullgame_dataset_parallel as _impl

    return _impl(out_dir=out_dir, games=games, workers=workers, **kwargs)


__all__ = ["generate_fullgame_dataset_parallel", "load_npz_gz"]

