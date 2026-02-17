from __future__ import annotations
from dataclasses import dataclass
import gzip
import io
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:  # pragma: no cover
    from tqdm import tqdm  # type: ignore

    _TQDM = tqdm
except Exception:  # pragma: no cover
    _TQDM = None

from .endgame_generator import load_npz_gz

try:  # pragma: no cover
    import torch
    from torch.utils.data import Dataset

    _TORCH_AVAILABLE = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    Dataset = object  # type: ignore
    _TORCH_AVAILABLE = False


@dataclass(frozen=True)
class Sample:
    x: "torch.Tensor"
    policy: "torch.Tensor"
    value: "torch.Tensor"
    # Optional debugging/tracking
    board: Optional["torch.Tensor"] = None
    turn: Optional["torch.Tensor"] = None


def collate_samples(batch: Sequence[Sample]) -> Sample:
    """Collate a list of `Sample` into a single batched `Sample`.

    PyTorch's default collate doesn't know how to handle custom dataclasses.
    """

    if not _TORCH_AVAILABLE:  # pragma: no cover
        raise RuntimeError("PyTorch is not installed")
    if len(batch) == 0:
        raise ValueError("empty batch")

    x = torch.stack([s.x for s in batch], dim=0)
    policy = torch.stack([s.policy for s in batch], dim=0)
    value = torch.stack([s.value for s in batch], dim=0)

    board = None
    turn = None
    if all(s.board is not None for s in batch):
        board = torch.stack([s.board for s in batch], dim=0)  # type: ignore[arg-type]
    if all(s.turn is not None for s in batch):
        turn = torch.stack([s.turn for s in batch], dim=0)  # type: ignore[arg-type]

    return Sample(x=x, policy=policy, value=value, board=board, turn=turn)


def _default_shard_glob(shard_dir: Path) -> List[Path]:
    endgame = sorted(shard_dir.glob("endgame_*.npz.gz"))
    fullgame = sorted(shard_dir.glob("fullgame_*.npz.gz"))
    if len(endgame) == 0 and len(fullgame) == 0:
        # Fallback for custom naming.
        return sorted(shard_dir.glob("*.npz.gz"))
    return endgame + fullgame


def _read_turn_len_npz_gz(path: Path) -> int:
    """Read just the length of the `turn` array from an `.npz.gz` shard.

    This avoids materializing the full shard (x/policy/value) during startup.
    """

    with gzip.open(path, "rb") as f:
        raw = f.read()
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return int(z["turn"].shape[0])


class StreamingEndgameDataset(Dataset):
    """Map-style dataset over `.npz.gz` shards produced by endgame_generator.

    "Streaming" here means:
    - we only keep at most `cache_shards` shards decompressed in memory
    - random access works by locating the shard and indexing within it

    Each shard stores arrays:
    - x: float32[n, C, H, W]
    - policy: float32[n, A]
    - value: float32[n]
    - board: int8[n, H, W]
    - turn: int8[n]
    """

    def __init__(
        self,
        shard_dir: Union[str, Path] = Path("dataset"),
        shards: Optional[Sequence[Union[str, Path]]] = None,
        cache_shards: int = 1,
        include_debug: bool = False,
        dtype_x: "torch.dtype" = None,  # default set lazily
        device: Optional["torch.device"] = None,
        cache_as_torch: bool = True,
    ):
        if not _TORCH_AVAILABLE:  # pragma: no cover
            raise RuntimeError(
                "PyTorch is not installed. Install torch (or `pip install -e cnn_client[ml]`) "
                "to use StreamingEndgameDataset."
            )

        self.shard_dir = Path(shard_dir)
        if shards is None:
            self.shards = _default_shard_glob(self.shard_dir)
        else:
            self.shards = [Path(s) for s in shards]
        if len(self.shards) == 0:
            raise FileNotFoundError(
                f"No dataset shards found. Looked in {self.shard_dir} for endgame_*.npz.gz or fullgame_*.npz.gz"
            )

        self.cache_shards = int(max(1, cache_shards))
        self.include_debug = bool(include_debug)
        self.device = device
        self.dtype_x = dtype_x if dtype_x is not None else torch.float32
        self.cache_as_torch = bool(cache_as_torch)

        # Scan shard sizes (uses only small metadata arrays).
        self._shard_sizes: List[int] = []

        shard_iter = self.shards
        if _TQDM is not None and bool(getattr(sys.stderr, "isatty", lambda: False)()):
            shard_iter = _TQDM(self.shards, desc="Scanning shards", unit="shard")

        for p in shard_iter:
            n = _read_turn_len_npz_gz(Path(p))
            self._shard_sizes.append(n)

        self._cum: List[int] = []
        total = 0
        for n in self._shard_sizes:
            total += n
            self._cum.append(total)

        # Very small LRU cache: list of (shard_index, arrays)
        # arrays are either numpy arrays or torch tensors depending on cache_as_torch.
        self._cache: List[Tuple[int, Dict[str, Any]]] = []

    def _maybe_to_torch(self, arrs: Dict[str, np.ndarray]) -> Dict[str, Any]:
        if not self.cache_as_torch:
            return arrs
        out: Dict[str, Any] = {}
        out["x"] = torch.as_tensor(arrs["x"], dtype=self.dtype_x, device=self.device)
        out["policy"] = torch.as_tensor(arrs["policy"], dtype=torch.float32, device=self.device)
        out["value"] = torch.as_tensor(arrs["value"], dtype=torch.float32, device=self.device)
        out["board"] = torch.as_tensor(arrs["board"], dtype=torch.int8, device=self.device)
        out["turn"] = torch.as_tensor(arrs["turn"], dtype=torch.int8, device=self.device)
        return out

    def __len__(self) -> int:
        return int(self._cum[-1])

    def _find_shard(self, idx: int) -> Tuple[int, int]:
        if idx < 0:
            idx = len(self) + idx
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)

        # linear search is fine for small shard counts; keep it simple.
        prev = 0
        for shard_i, end in enumerate(self._cum):
            if idx < end:
                return shard_i, idx - prev
            prev = end
        raise IndexError(idx)

    def _get_shard_arrays(self, shard_i: int) -> Dict[str, Any]:
        # cache hit
        for j, (si, arrs) in enumerate(self._cache):
            if si == shard_i:
                # move-to-front
                self._cache.pop(j)
                self._cache.insert(0, (si, arrs))
                return arrs

        arrs = self._maybe_to_torch(load_npz_gz(self.shards[shard_i]))
        self._cache.insert(0, (shard_i, arrs))
        if len(self._cache) > self.cache_shards:
            self._cache.pop(-1)
        return arrs

    def __getitem__(self, idx: int) -> Sample:
        shard_i, local_i = self._find_shard(int(idx))
        arrs = self._get_shard_arrays(shard_i)

        if isinstance(arrs.get("x"), torch.Tensor):
            x = arrs["x"][local_i]
            policy = arrs["policy"][local_i]
            value = arrs["value"][local_i]
        else:
            x = torch.as_tensor(arrs["x"][local_i], dtype=self.dtype_x, device=self.device)
            policy = torch.as_tensor(arrs["policy"][local_i], dtype=torch.float32, device=self.device)
            value = torch.as_tensor(arrs["value"][local_i], dtype=torch.float32, device=self.device)

        if not self.include_debug:
            return Sample(x=x, policy=policy, value=value)

        if isinstance(arrs.get("board"), torch.Tensor):
            board = arrs["board"][local_i]
            turn = arrs["turn"][local_i]
        else:
            board = torch.as_tensor(arrs["board"][local_i], dtype=torch.int8, device=self.device)
            turn = torch.as_tensor(arrs["turn"][local_i], dtype=torch.int8, device=self.device)
        return Sample(x=x, policy=policy, value=value, board=board, turn=turn)
