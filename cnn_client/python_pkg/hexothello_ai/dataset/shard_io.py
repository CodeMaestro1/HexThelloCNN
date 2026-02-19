from __future__ import annotations

import gzip
import io
from pathlib import Path
from typing import Dict

import numpy as np


def load_npz_gz(path: Path) -> Dict[str, np.ndarray]:
    """Load a `.npz.gz` shard produced by dataset generators."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}