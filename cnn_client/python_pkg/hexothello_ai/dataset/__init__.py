"""Dataset generation/loading utilities.

Endgame dataset generator:
- plays heuristic early/midgame
- switches to exact minimax when <=N empties remain
- writes gzip-compressed NPZ shards split by side-to-move
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def generate_endgame_dataset(
	out_dir: Path,
	games: int,
	endgame_empties: int = 10,
	heuristic_epsilon: float = 0.25,
	seed: int = 0,
	shard_games: int = 100,
) -> List[Path]:
	# Lazy import to avoid `python -m hexothello_ai.dataset.endgame_generator` runpy warning.
	from .endgame_generator import generate_endgame_dataset as _impl

	return _impl(
		out_dir=out_dir,
		games=games,
		endgame_empties=endgame_empties,
		heuristic_epsilon=heuristic_epsilon,
		seed=seed,
		shard_games=shard_games,
	)


def load_npz_gz(path: Path) -> Dict[str, np.ndarray]:
	from .endgame_generator import load_npz_gz as _impl

	return _impl(path)


__all__ = ["generate_endgame_dataset", "load_npz_gz"]

