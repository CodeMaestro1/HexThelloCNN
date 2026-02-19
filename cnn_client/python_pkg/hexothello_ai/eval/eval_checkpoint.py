from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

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
            "PyTorch is required. Install it and re-run.\n"
            "- Poetry: `poetry install --with ml`"
        ) from e


@dataclass(frozen=True)
class Metrics:
    n: int
    acc: float
    optimal_top1: float
    optimal_top3: float
    optimal_top5: float
    loss: float


def _compute_metrics(torch, logits, policy, value_pred, value_true, value_weight: float) -> Metrics:
    # logits: (B,A), policy: (B,A) soft distribution over optimal moves
    with torch.no_grad():
        logp = torch.nn.functional.log_softmax(logits, dim=1)
        loss_policy = -(policy * logp).sum(dim=1).mean()
        loss_value = torch.nn.functional.mse_loss(value_pred, value_true)
        loss = loss_policy + float(value_weight) * loss_value

        y_true = policy.argmax(dim=1)
        y_pred = logits.argmax(dim=1)
        acc = float((y_true == y_pred).float().mean().item())

        # optimal@k: predicted move counts as correct if it is among optimal moves
        def optimal_topk(k: int) -> float:
            topk = torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
            # policy > 0 means move is optimal (or tied optimal)
            hit = (policy.gather(1, topk) > 0).any(dim=1)
            return float(hit.float().mean().item())

        return Metrics(
            n=int(policy.shape[0]),
            acc=acc,
            optimal_top1=optimal_topk(1),
            optimal_top3=optimal_topk(3),
            optimal_top5=optimal_topk(5),
            loss=float(loss.item()),
        )


def _add(a: Metrics, b: Metrics) -> Metrics:
    if a.n == 0:
        return b
    if b.n == 0:
        return a

    def wavg(xa: float, xb: float) -> float:
        return (xa * a.n + xb * b.n) / (a.n + b.n)

    return Metrics(
        n=a.n + b.n,
        acc=wavg(a.acc, b.acc),
        optimal_top1=wavg(a.optimal_top1, b.optimal_top1),
        optimal_top3=wavg(a.optimal_top3, b.optimal_top3),
        optimal_top5=wavg(a.optimal_top5, b.optimal_top5),
        loss=wavg(a.loss, b.loss),
    )


def main(argv: Optional[list[str]] = None) -> int:
    torch = _require_torch()
    from torch.utils.data import DataLoader, Subset

    from ..dataset.shard_io import load_npz_gz
    from ..dataset.torch_dataset import StreamingEndgameDataset, collate_samples
    from ..model.hex_cnn import HexPolicyValueNet, ModelConfig

    p = argparse.ArgumentParser(description="Evaluate a HexPolicyValueNet checkpoint on a dataset split")
    p.add_argument("--data-dir", type=Path, default=Path("dataset_soft"))
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--device", type=str, default="auto", help="auto|cpu|cuda")
    p.add_argument("--val-split", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache-shards", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--value-weight", type=float, default=1.0)
    p.add_argument(
        "--split-mode",
        type=str,
        default="auto",
        choices=["auto", "sample", "shard"],
        help="Validation split strategy. 'sample' matches old behavior but can be extremely slow on many .npz.gz shards. 'shard' is much faster.",
    )
    p.add_argument("--max-val-batches", type=int, default=0, help="If >0, stop after this many val batches")
    p.add_argument("--max-val-samples", type=int, default=0, help="If >0, stop after this many val samples")
    args = p.parse_args(argv)

    device = (
        torch.device("cuda")
        if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()))
        else torch.device("cpu")
    )

    ds_all = StreamingEndgameDataset(
        shard_dir=args.data_dir,
        cache_shards=int(args.cache_shards),
        include_debug=False,
        device=None,
    )

    split_mode = str(args.split_mode).lower().strip()
    if split_mode == "auto":
        # Heuristic: sample-level Subset becomes painfully slow when there are many compressed shards.
        split_mode = "shard" if len(ds_all.shards) >= 50 else "sample"

    rng = np.random.default_rng(int(args.seed))

    val_shards: List[Path] = []

    if split_mode == "sample":
        n = len(ds_all)
        idx = np.arange(n, dtype=np.int64)
        rng.shuffle(idx)
        val_n = int(round(float(args.val_split) * n))
        val_idx = idx[:val_n].tolist()
        val_ds = Subset(ds_all, val_idx)
        val_loader = DataLoader(
            val_ds,
            batch_size=int(args.batch_size),
            shuffle=False,
            num_workers=int(args.num_workers),
            persistent_workers=int(args.num_workers) > 0,
            prefetch_factor=2 if int(args.num_workers) > 0 else None,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_samples,
        )
        val_n_eff = int(val_n)
    else:
        # Shard-level split: much faster because iteration is mostly sequential within shards.
        shards = list(ds_all.shards)
        shard_idx = np.arange(len(shards), dtype=np.int64)
        rng.shuffle(shard_idx)
        val_shards_n = int(round(float(args.val_split) * float(len(shards))))
        val_shards_n = int(min(max(val_shards_n, 1), max(1, len(shards) - 1)))
        val_shards = [Path(shards[int(i)]) for i in shard_idx[:val_shards_n].tolist()]
        # We'll evaluate shard-by-shard directly (no DataLoader) to avoid per-sample __getitem__/collate overhead.
        val_loader = None
        val_n_eff = 0

    # Safer loading: avoids pickle execution for untrusted checkpoints.
    # Falls back for older PyTorch versions that don't support weights_only.
    try:
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    except TypeError:  # pragma: no cover
        ckpt = torch.load(args.ckpt, map_location="cpu")
    cfg_dict = ckpt.get("cfg") if isinstance(ckpt, dict) else None
    cfg = ModelConfig(**cfg_dict) if isinstance(cfg_dict, dict) else ModelConfig()
    model = HexPolicyValueNet(cfg).to(device)
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()

    total = Metrics(n=0, acc=0.0, optimal_top1=0.0, optimal_top3=0.0, optimal_top5=0.0, loss=0.0)
    max_val_batches = int(args.max_val_batches)
    max_val_samples = int(args.max_val_samples)
    batch_size = int(args.batch_size)

    with torch.inference_mode():
        start_t = time.time()
        last_t = start_t
        batch_i = 0

        if split_mode == "sample":
            assert val_loader is not None
            n_batches = None
            try:
                n_batches = len(val_loader)
            except Exception:  # pragma: no cover
                n_batches = None

            print(f"split_mode={split_mode} n_val={val_n_eff}")
            if n_batches is not None:
                print(f"n_val_batches={n_batches}")

            val_iter = val_loader
            if _TQDM is not None and n_batches is not None:
                val_iter = _TQDM(val_loader, desc="eval", unit="batch")

            for i, batch in enumerate(val_iter, start=1):
                batch_i = i
                x = batch.x.to(device, non_blocking=(device.type == "cuda"))
                policy = batch.policy.to(device, non_blocking=(device.type == "cuda"))
                value = batch.value.to(device, non_blocking=(device.type == "cuda"))

                logits, v = model(x)
                v = v.squeeze(1)
                m = _compute_metrics(torch, logits, policy, v, value, value_weight=float(args.value_weight))
                total = _add(total, m)

                if _TQDM is None and (i == 1 or i % 50 == 0):
                    now = time.time()
                    dt = now - last_t
                    elapsed = now - start_t
                    last_t = now
                    rate = (50.0 / dt) if i > 1 and dt > 0 else (i / elapsed if elapsed > 0 else 0.0)
                    if n_batches is not None and rate > 0:
                        remaining = max(0.0, (n_batches - i) / rate)
                        print(f"eval progress: {i}/{n_batches} batches | {rate:.2f} batch/s | eta~{remaining/60.0:.1f} min")
                    elif rate > 0:
                        print(f"eval progress: {i} batches | {rate:.2f} batch/s")

                if max_val_batches > 0 and i >= max_val_batches:
                    break
                if max_val_samples > 0 and total.n >= max_val_samples:
                    break
        else:
            # Fast shard-wise eval.
            if _TQDM is not None:
                shard_iter = _TQDM(val_shards, desc="eval_shards", unit="shard")
            else:
                shard_iter = val_shards

            # Optional: estimate size cheaply via turn length reads already done by ds_all.
            print(f"split_mode={split_mode} n_val_shards={len(val_shards)}")

            for shard_path in shard_iter:
                arrs = load_npz_gz(Path(shard_path))
                x_cpu = torch.from_numpy(arrs["x"])  # float32 [N,C,H,W]
                policy_cpu = torch.from_numpy(arrs["policy"])  # float32 [N,A]
                value_cpu = torch.from_numpy(arrs["value"])  # float32 [N]

                n = int(x_cpu.shape[0])
                val_n_eff += n
                for start in range(0, n, batch_size):
                    end = min(n, start + batch_size)
                    batch_i += 1

                    xb = x_cpu[start:end].to(device, non_blocking=(device.type == "cuda"))
                    pb = policy_cpu[start:end].to(device, non_blocking=(device.type == "cuda"))
                    vb = value_cpu[start:end].to(device, non_blocking=(device.type == "cuda"))

                    logits, v = model(xb)
                    v = v.squeeze(1)
                    m = _compute_metrics(torch, logits, pb, v, vb, value_weight=float(args.value_weight))
                    total = _add(total, m)

                    if _TQDM is None and (batch_i == 1 or batch_i % 50 == 0):
                        now = time.time()
                        dt = now - last_t
                        elapsed = now - start_t
                        last_t = now
                        rate = (50.0 / dt) if batch_i > 1 and dt > 0 else (batch_i / elapsed if elapsed > 0 else 0.0)
                        if rate > 0:
                            print(f"eval progress: {batch_i} batches | {rate:.2f} batch/s")

                    if max_val_batches > 0 and batch_i >= max_val_batches:
                        break
                    if max_val_samples > 0 and total.n >= max_val_samples:
                        break

                if max_val_batches > 0 and batch_i >= max_val_batches:
                    break
                if max_val_samples > 0 and total.n >= max_val_samples:
                    break

    print(f"ckpt={args.ckpt}")
    print(f"n_val={total.n}")
    print(f"loss={total.loss:.4f}")
    print(f"acc={total.acc:.4f}")
    print(f"optimal_top1={total.optimal_top1:.4f}")
    print(f"optimal_top3={total.optimal_top3:.4f}")
    print(f"optimal_top5={total.optimal_top5:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
