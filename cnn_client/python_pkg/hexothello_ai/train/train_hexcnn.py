from __future__ import annotations

import argparse
import os
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

try:  # pragma: no cover
    from tqdm import tqdm  # type: ignore

    _TQDM = tqdm
except Exception:  # pragma: no cover
    _TQDM = None


def _require_torch():
    try:
        import torch

        return torch
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "PyTorch is required for training. Install it and re-run.\n"
            "- Poetry: `poetry install --with ml`\n"
            "- Fallback (CPU-only): `poetry run python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`"
        ) from e


def _weighted_precision_f1(
    y_true: "np.ndarray",
    y_pred: "np.ndarray",
    num_classes: int,
) -> Tuple[float, float, float]:
    """Compute accuracy + weighted precision + weighted F1 (multi-class)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    acc = float(np.mean(y_true == y_pred)) if y_true.size else 0.0

    tp = np.bincount(y_true[y_true == y_pred], minlength=num_classes).astype(np.float64)
    pred_count = np.bincount(y_pred, minlength=num_classes).astype(np.float64)
    true_count = np.bincount(y_true, minlength=num_classes).astype(np.float64)

    precision = np.divide(tp, pred_count, out=np.zeros_like(tp), where=pred_count > 0)
    recall = np.divide(tp, true_count, out=np.zeros_like(tp), where=true_count > 0)
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0,
    )

    weights = true_count
    wsum = float(weights.sum())
    if wsum <= 0:
        return acc, 0.0, 0.0
    w_precision = float((precision * weights).sum() / wsum)
    w_f1 = float((f1 * weights).sum() / wsum)
    return acc, w_precision, w_f1


def _default_data_dir() -> Path:
    # Prefer the repo's commonly generated dataset directory when present.
    p = Path("dataset_full_v2")
    if p.exists() and p.is_dir():
        return p
    return Path("dataset")


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Train HexPolicyValueNet on dataset shards (supports both endgame_*.npz.gz and fullgame_*.npz.gz). "
            "Full-game shards contain MCTS labels for opening/midgame and exact-solver labels in the last N empties."
        )
    )
    p.add_argument("--data-dir", type=Path, default=_default_data_dir())
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--scheduler", type=str, default="none", help="none|cosine")
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--val-split", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto", help="auto|cpu|cuda")
    p.add_argument(
        "--save-path",
        type=Path,
        default=Path("models/hexcnn_mct_v2.pt"),
        help="Checkpoint path (torch.save dict)",
    )
    p.add_argument(
        "--save-last-path",
        type=Path,
        default=None,
        help="Optional path for the resumable 'last' checkpoint (defaults to <save_path>_last.pt)",
    )
    p.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Resume training from the 'last' checkpoint (restores optimizer/scheduler/scaler state)",
    )
    p.add_argument(
        "--resume-path",
        type=Path,
        default=None,
        help="Explicit path to resume from (defaults to --save-last-path)",
    )
    p.add_argument(
        "--load-path",
        type=Path,
        default=None,
        help="Optional path to a saved .pt checkpoint to initialize weights from. "
        "Supports either a raw state_dict or a dict containing a 'state_dict' key. "
        "Note: optimizer/scheduler state is not restored.",
    )
    p.add_argument("--cache-shards", type=int, default=1)
    p.add_argument("--value-weight", type=float, default=1.0)

    # Performance tuning
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--prefetch-factor", type=int, default=2)
    p.add_argument(
        "--persistent-workers",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep DataLoader workers alive between epochs (only if num_workers>0)",
    )
    p.add_argument(
        "--torch-threads",
        type=int,
        default=0,
        help="torch.set_num_threads(N) when N>0 (CPU only)",
    )
    p.add_argument(
        "--torch-interop-threads",
        type=int,
        default=0,
        help="torch.set_num_interop_threads(N) when N>0 (CPU only)",
    )

    p.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use mixed precision on CUDA to reduce VRAM (ignored on CPU)",
    )

    # Model config
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--blocks", type=int, default=6)
    p.add_argument("--norm", type=str, default="none", help="none|batch|group")
    p.add_argument("--dropout", type=float, default=0.0)

    # Data augmentation
    p.add_argument(
        "--color-swap-aug",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Randomly swap (current-player, opponent) planes during training to enforce color-invariance",
    )
    return p


def _pick_device(torch, device_arg: str):
    """
    Pick a torch device based on the argument and availability.
    - If device_arg is "cpu", return torch.device("cpu")
    - If device_arg is "cuda", return torch.device("cuda")
    - If device_arg is "auto", return torch.device("cuda") if CUDA is available, otherwise torch.device("cpu")
    """
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        return torch.device("cuda")
    # auto
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _ShardShuffleBatchSampler:
    """Yield batches of indices that stay within a single shard.

    This avoids thrashing the shard cache (and repeatedly decompressing many .npz.gz
    files) when the dataset has many shards.
    """

    def __init__(
        self,
        ds: "StreamingEndgameDataset",
        batch_size: int,
        seed: int,
        drop_last: bool = False,
    ) -> None:
        self.ds = ds
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self._epoch = 0

        sizes = list(getattr(ds, "_shard_sizes"))
        cum = list(getattr(ds, "_cum"))
        self._shard_sizes = [int(x) for x in sizes]
        self._shard_starts = [0] + [int(x) for x in cum[:-1]]

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.default_rng(int(self.seed) + int(self._epoch))
        shard_order = np.arange(len(self._shard_sizes), dtype=np.int64)
        rng.shuffle(shard_order)

        for shard_i in shard_order.tolist():
            start = int(self._shard_starts[int(shard_i)])
            n = int(self._shard_sizes[int(shard_i)])
            if n <= 0:
                continue

            local = np.arange(n, dtype=np.int64)
            rng.shuffle(local)
            # global indices
            idxs = (local + start).tolist()

            bs = int(self.batch_size)
            for j in range(0, n, bs):
                batch = idxs[j : j + bs]
                if len(batch) < bs and self.drop_last:
                    continue
                yield batch

        self._epoch += 1

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(max(0, epoch))

    def __len__(self) -> int:
        bs = int(self.batch_size)
        if bs <= 0:
            return 0
        total = 0
        for n in self._shard_sizes:
            if self.drop_last:
                total += int(n // bs)
            else:
                total += int((n + bs - 1) // bs)
        return int(total)


def _default_last_path(save_path: Path) -> Path:
    return save_path.with_name(f"{save_path.stem}_last{save_path.suffix}")


def _torch_load_any(torch: Any, path: Path) -> Dict[str, Any]:
    """Load a full checkpoint dict (not weights-only)."""

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # older torch
        return torch.load(path, map_location="cpu")


def _try_git_head() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _load_dataset_meta(data_dir: Path) -> Optional[Dict[str, Any]]:
    """Best-effort: load a dataset manifest or resume-state to capture generation settings."""
    data_dir = Path(data_dir)
    if not data_dir.exists() or not data_dir.is_dir():
        return None

    manifest = data_dir / "dataset_manifest.json"
    if manifest.exists():
        try:
            obj = json.loads(manifest.read_text())
            return obj if isinstance(obj, dict) else None
        except Exception:
            pass

    # Fallback for older datasets: use resume state.
    # (Either single-worker fullgame_resume_state.json or per-worker fullgame_resume_state_w*.json)
    cand = []
    p1 = data_dir / "fullgame_resume_state.json"
    if p1.exists():
        cand.append(p1)
    cand += sorted(data_dir.glob("fullgame_resume_state_w*.json"))
    if cand:
        try:
            obj = json.loads(cand[0].read_text())
            if isinstance(obj, dict):
                return {
                    "schema": "hexothello.dataset_manifest.v1",
                    "kind": "fullgame",
                    "out_dir": str(data_dir),
                    "generator": {
                        # keep it minimal but useful
                        "mcts_leaf_eval": obj.get("mcts_leaf_eval"),
                        "mcts_sims": obj.get("mcts_sims"),
                        "mcts_c_puct": obj.get("mcts_c_puct"),
                        "mcts_temperature": obj.get("mcts_temperature"),
                        "record_every": obj.get("record_every"),
                        "endgame_empties": obj.get("endgame_empties"),
                        "shard_games": obj.get("shard_games"),
                        "solver_cache": obj.get("solver_cache"),
                        "color_swap_augment": obj.get("color_swap_augment"),
                        "seed": obj.get("seed"),
                    },
                    "source": {"type": "resume_state", "path": str(cand[0])},
                }
        except Exception:
            pass
    return None


def main(argv: Optional[list[str]] = None) -> int:
    torch = _require_torch()
    from torch.utils.data import DataLoader

    from ..dataset.torch_dataset import StreamingEndgameDataset, collate_samples
    from ..model.hex_cnn import HexPolicyValueNet, ModelConfig

    args = _build_arg_parser().parse_args(argv)

    dataset_meta = _load_dataset_meta(Path(args.data_dir))
    train_git_head = _try_git_head()

    save_last_path = Path(args.save_last_path) if args.save_last_path is not None else _default_last_path(args.save_path)
    resume_path = Path(args.resume_path) if args.resume_path is not None else save_last_path
    resume_ckpt: Optional[Dict[str, Any]] = None
    start_epoch = 1
    best_val_acc = -1.0
    best_val_optimal_top1 = -1.0

    if bool(args.resume):
        if not resume_path.exists():
            raise FileNotFoundError(f"--resume requested but checkpoint not found: {resume_path}")
        resume_ckpt = _torch_load_any(torch, resume_path)
        if not isinstance(resume_ckpt, dict):
            raise RuntimeError(f"Unsupported resume checkpoint format: {resume_path}")
        start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
        best_val_acc = float(resume_ckpt.get("best_val_acc", best_val_acc))
        best_val_optimal_top1 = float(resume_ckpt.get("best_val_optimal_top1", best_val_optimal_top1))
        print(f"resuming from: {resume_path} (next_epoch={start_epoch})")

    rng = np.random.default_rng(int(args.seed))
    device = _pick_device(torch, args.device)

    # On CPU instances, explicit thread caps are often faster + more stable.
    if device.type == "cpu":
        if int(args.torch_threads) > 0:
            torch.set_num_threads(int(args.torch_threads))
        if int(args.torch_interop_threads) > 0:
            torch.set_num_interop_threads(int(args.torch_interop_threads))

    # Shard-level split keeps access patterns sequential within shards and avoids
    # extremely slow random access across hundreds of compressed shards.
    ds_all = StreamingEndgameDataset(
        shard_dir=args.data_dir,
        cache_shards=max(1, int(args.cache_shards)),
        include_debug=False,
        device=None,  # keep tensors on CPU; move per-batch
    )
    if len(ds_all) == 0:
        raise RuntimeError(f"Dataset is empty in {args.data_dir}")

    shard_paths: Sequence[Path] = list(ds_all.shards)
    shard_paths_set = {str(p) for p in shard_paths}

    train_shards: List[Path]
    val_shards: List[Path]
    if resume_ckpt is not None and isinstance(resume_ckpt.get("data_shards_train"), list) and isinstance(
        resume_ckpt.get("data_shards_val"), list
    ):
        train_raw = [str(x) for x in resume_ckpt.get("data_shards_train", [])]
        val_raw = [str(x) for x in resume_ckpt.get("data_shards_val", [])]
        # Filter to shards that still exist; if dataset changed, fall back to re-splitting.
        if all(p in shard_paths_set for p in train_raw) and all(p in shard_paths_set for p in val_raw):
            train_shards = [Path(p) for p in train_raw]
            val_shards = [Path(p) for p in val_raw]
        else:
            train_shards = []
            val_shards = []
    else:
        train_shards = []
        val_shards = []

    if len(train_shards) == 0 or len(val_shards) == 0:
        shard_idx = np.arange(len(shard_paths), dtype=np.int64)
        rng.shuffle(shard_idx)
        val_shards_n = int(round(float(args.val_split) * float(len(shard_paths))))
        val_shards_n = int(min(max(val_shards_n, 1), max(1, len(shard_paths) - 1)))
        val_shards = [shard_paths[int(i)] for i in shard_idx[:val_shards_n].tolist()]
        train_shards = [shard_paths[int(i)] for i in shard_idx[val_shards_n:].tolist()]

    train_ds = StreamingEndgameDataset(
        shard_dir=args.data_dir,
        shards=train_shards,
        cache_shards=max(1, int(args.cache_shards)),
        include_debug=False,
        device=None,
    )
    val_ds = StreamingEndgameDataset(
        shard_dir=args.data_dir,
        shards=val_shards,
        cache_shards=1,
        include_debug=False,
        device=None,
    )

    train_batch_sampler = _ShardShuffleBatchSampler(
        train_ds,
        batch_size=int(args.batch_size),
        seed=int(args.seed),
        drop_last=False,
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_batch_sampler,
        num_workers=int(args.num_workers),
        persistent_workers=bool(args.persistent_workers) and int(args.num_workers) > 0,
        prefetch_factor=int(args.prefetch_factor) if int(args.num_workers) > 0 else None,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_samples,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        persistent_workers=bool(args.persistent_workers) and int(args.num_workers) > 0,
        prefetch_factor=int(args.prefetch_factor) if int(args.num_workers) > 0 else None,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_samples,
    )

    if resume_ckpt is not None and isinstance(resume_ckpt.get("cfg"), dict):
        cfg = ModelConfig(**{k: resume_ckpt["cfg"][k] for k in ("channels", "blocks", "norm", "dropout") if k in resume_ckpt["cfg"]})
    else:
        cfg = ModelConfig(
            channels=int(args.channels),
            blocks=int(args.blocks),
            norm=str(args.norm),
            dropout=float(args.dropout),
        )
    model = HexPolicyValueNet(cfg).to(device)

    if bool(args.resume):
        # Restore model weights from resume checkpoint.
        assert resume_ckpt is not None
        if "state_dict" not in resume_ckpt:
            raise RuntimeError("Resume checkpoint missing 'state_dict'")
        missing, unexpected = model.load_state_dict(resume_ckpt["state_dict"], strict=False)
        if missing or unexpected:
            print(f"resume: loaded state_dict (non-strict). missing={len(missing)} unexpected={len(unexpected)}")
        else:
            print("resume: loaded state_dict")
    elif args.load_path is not None:
        load_path = Path(args.load_path)
        if not load_path.exists():
            raise FileNotFoundError(f"--load-path not found: {load_path}")

        # Try weights_only=True first to avoid pickle warnings on newer torch.
        try:
            ckpt = torch.load(load_path, map_location="cpu", weights_only=True)
        except TypeError:  # older torch
            ckpt = torch.load(load_path, map_location="cpu")

        state = ckpt
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state = ckpt["state_dict"]
        if not isinstance(state, dict):
            raise RuntimeError(
                "Unsupported checkpoint format in --load-path. "
                "Expected a state_dict or a dict with a 'state_dict' key."
            )

        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"loaded: {load_path} (non-strict)")
            if missing:
                print(f"  missing_keys: {len(missing)}")
            if unexpected:
                print(f"  unexpected_keys: {len(unexpected)}")
        else:
            print(f"loaded: {load_path}")

    opt = torch.optim.Adam(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    use_amp = bool(args.amp) and (device.type == "cuda")
    # torch.cuda.amp is deprecated in recent torch; prefer torch.amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    scheduler = None
    if str(args.scheduler).lower().strip() == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=int(args.epochs), eta_min=float(args.lr_min)
        )

    # Restore optimizer/scheduler/scaler + RNG state for true resume.
    if resume_ckpt is not None:
        if isinstance(resume_ckpt.get("opt_state_dict"), dict):
            opt.load_state_dict(resume_ckpt["opt_state_dict"])
            print("resume: loaded optimizer state")

        if scheduler is not None and isinstance(resume_ckpt.get("scheduler_state_dict"), dict):
            try:
                scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
                print("resume: loaded scheduler state")
            except Exception as e:
                print(f"resume: failed to load scheduler state ({e}); continuing with fresh scheduler")

        if isinstance(resume_ckpt.get("scaler_state_dict"), dict):
            try:
                scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
                print("resume: loaded amp scaler state")
            except Exception as e:
                print(f"resume: failed to load scaler state ({e}); continuing")

        # RNG restore (best-effort).
        if isinstance(resume_ckpt.get("rng_numpy_state"), dict):
            try:
                rng.bit_generator.state = resume_ckpt["rng_numpy_state"]
            except Exception:
                pass
        if resume_ckpt.get("rng_torch_state") is not None:
            try:
                torch.set_rng_state(resume_ckpt["rng_torch_state"])
            except Exception:
                pass
        if device.type == "cuda" and resume_ckpt.get("rng_cuda_state_all") is not None:
            try:
                torch.cuda.set_rng_state_all(resume_ckpt["rng_cuda_state_all"])
            except Exception:
                pass
    args.save_path.parent.mkdir(parents=True, exist_ok=True)
    save_last_path.parent.mkdir(parents=True, exist_ok=True)

    # Align shard-local sampler with resumed epoch, so shuffling continues smoothly.
    if resume_ckpt is not None:
        train_batch_sampler.set_epoch(int(resume_ckpt.get("sampler_epoch", start_epoch - 1)))

    for epoch in range(int(start_epoch), int(args.epochs) + 1):
        model.train()
        train_loss = 0.0
        steps = 0

        train_iter = train_loader
        if _TQDM is not None:
            train_iter = _TQDM(
                train_loader,
                desc=f"train e{epoch}/{args.epochs}",
                unit="batch",
                leave=False,
            )

        for batch in train_iter:
            x = batch.x.to(device)
            policy = batch.policy.to(device)
            value = batch.value.to(device)

            # Augmentation: swap colors. With our encoding (cur/opp planes), this is
            # just swapping channels 0 and 1.
            if bool(args.color_swap_aug):
                swap_mask = torch.rand((int(x.shape[0]),), device=x.device) < 0.5
                if bool(swap_mask.any().item()):
                    tmp = x[swap_mask, 0].clone()
                    x[swap_mask, 0] = x[swap_mask, 1]
                    x[swap_mask, 1] = tmp

            # policy is a (possibly soft) distribution over optimal moves
            y_true = policy.argmax(dim=1)

            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits, v = model(x)
                    v = v.squeeze(1)

                    logp = torch.nn.functional.log_softmax(logits, dim=1)
                    loss_policy = -(policy * logp).sum(dim=1).mean()
                    loss_value = torch.nn.functional.mse_loss(v, value)
                    loss = loss_policy + float(args.value_weight) * loss_value

                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                logits, v = model(x)
                v = v.squeeze(1)

                logp = torch.nn.functional.log_softmax(logits, dim=1)
                loss_policy = -(policy * logp).sum(dim=1).mean()
                loss_value = torch.nn.functional.mse_loss(v, value)
                loss = loss_policy + float(args.value_weight) * loss_value

                loss.backward()
                opt.step()

            train_loss += float(loss.item())
            steps += 1

            if _TQDM is not None:
                train_iter.set_postfix(loss=f"{loss.item():.3f}")

        train_loss /= max(1, steps)

        # ---- Validation metrics ----
        model.eval()
        y_true_all = []
        y_pred_all = []
        optimal_hits = 0.0
        optimal_total = 0.0
        val_loss = 0.0
        val_steps = 0
        with torch.no_grad():
            val_iter = val_loader
            if _TQDM is not None:
                val_iter = _TQDM(
                    val_loader,
                    desc=f"val e{epoch}/{args.epochs}",
                    unit="batch",
                    leave=False,
                )

            for batch in val_iter:
                x = batch.x.to(device)
                policy = batch.policy.to(device)
                value = batch.value.to(device)

                y_true = policy.argmax(dim=1)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits, v = model(x)
                        v = v.squeeze(1)

                        logp = torch.nn.functional.log_softmax(logits, dim=1)
                        loss_policy = -(policy * logp).sum(dim=1).mean()
                        loss_value = torch.nn.functional.mse_loss(v, value)
                        loss = loss_policy + float(args.value_weight) * loss_value
                else:
                    logits, v = model(x)
                    v = v.squeeze(1)

                    logp = torch.nn.functional.log_softmax(logits, dim=1)
                    loss_policy = -(policy * logp).sum(dim=1).mean()
                    loss_value = torch.nn.functional.mse_loss(v, value)
                    loss = loss_policy + float(args.value_weight) * loss_value

                val_loss += float(loss.item())
                val_steps += 1

                if _TQDM is not None:
                    val_iter.set_postfix(loss=f"{loss.item():.3f}")

                y_pred = logits.argmax(dim=1)
                # Counts a prediction as correct if it matches any optimal move.
                optimal_mask = (policy.gather(1, y_pred.unsqueeze(1)).squeeze(1) > 0)
                optimal_hits += float(optimal_mask.float().sum().item())
                optimal_total += float(optimal_mask.numel())
                y_true_all.append(y_true.detach().cpu().numpy())
                y_pred_all.append(y_pred.detach().cpu().numpy())

        val_loss /= max(1, val_steps)
        val_optimal_top1 = (optimal_hits / optimal_total) if optimal_total > 0 else 0.0
        y_true_np = np.concatenate(y_true_all, axis=0) if y_true_all else np.zeros((0,), dtype=np.int64)
        y_pred_np = np.concatenate(y_pred_all, axis=0) if y_pred_all else np.zeros((0,), dtype=np.int64)

        num_classes = int(getattr(model, "actions", y_pred_np.max(initial=0) + 1))
        acc, w_prec, w_f1 = _weighted_precision_f1(y_true_np, y_pred_np, num_classes=num_classes)

        print(
            f"epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
            f"acc={acc:.4f} w_precision={w_prec:.4f} w_f1={w_f1:.4f}"
        )
        print(f"val_optimal_top1={val_optimal_top1:.4f}")
        if scheduler is not None:
            # Step per-epoch (after validation).
            scheduler.step()
            lr_now = float(opt.param_groups[0]["lr"])
            print(f"lr={lr_now:.6g}")

        # Save resumable "last" checkpoint every epoch.
        last_ckpt = {
            "epoch": int(epoch),
            "state_dict": model.state_dict(),
            "cfg": asdict(model.cfg),
            "opt_state_dict": opt.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if use_amp else None,
            "best_val_acc": float(best_val_acc),
            "best_val_optimal_top1": float(best_val_optimal_top1),
            "data_shards_train": [str(p) for p in train_shards],
            "data_shards_val": [str(p) for p in val_shards],
            "sampler_epoch": int(epoch),
            "rng_numpy_state": rng.bit_generator.state,
            "rng_torch_state": torch.get_rng_state().cpu(),
            "rng_cuda_state_all": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "dataset_meta": dataset_meta,
            "train_meta": {
                "git_head": train_git_head,
                "python": {
                    "executable": sys.executable,
                    "version": sys.version.split()[0],
                },
            },
        }
        torch.save(last_ckpt, save_last_path)

        # Save best by val_optimal_top1 (better metric when policy labels are soft).
        if val_optimal_top1 > best_val_optimal_top1:
            best_val_optimal_top1 = val_optimal_top1
            best_val_acc = acc
            ckpt = {
                "state_dict": model.state_dict(),
                "cfg": asdict(model.cfg),
                "metrics": {
                    "val_acc": acc,
                    "val_optimal_top1": val_optimal_top1,
                    "val_weighted_precision": w_prec,
                    "val_weighted_f1": w_f1,
                },
                "epoch": int(epoch),
                "dataset_meta": dataset_meta,
                "train_meta": {
                    "git_head": train_git_head,
                    "python": {
                        "executable": sys.executable,
                        "version": sys.version.split()[0],
                    },
                },
            }
            torch.save(ckpt, args.save_path)
            print(f"saved: {args.save_path} (val_optimal_top1={val_optimal_top1:.4f})")

    print(f"done. best_val_optimal_top1={best_val_optimal_top1:.4f} (best_val_acc={best_val_acc:.4f})")
    print("Tip: set env HEXOTHELLO_MODEL_PATH to this checkpoint for inference.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
