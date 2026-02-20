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


def write_npz_gz(path: Path, arrays: Dict[str, np.ndarray], *, compresslevel: int = 6) -> None:
    """Write arrays into a compressed `.npz.gz` shard."""

    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    data = buf.getvalue()
    with gzip.open(path, "wb", compresslevel=int(compresslevel)) as f:
        f.write(data)
