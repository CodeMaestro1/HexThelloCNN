from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional, Tuple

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


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train HexPolicyValueNet on endgame dataset shards")
    p.add_argument("--data-dir", type=Path, default=Path("dataset"))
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
        default=Path("models/hexcnn_endgame.pt"),
        help="Checkpoint path (torch.save dict)",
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
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        return torch.device("cuda")
    # auto
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main(argv: Optional[list[str]] = None) -> int:
    torch = _require_torch()
    from torch.utils.data import DataLoader, Subset

    from ..dataset.torch_dataset import StreamingEndgameDataset, collate_samples
    from ..model.hex_cnn import HexPolicyValueNet, ModelConfig

    args = _build_arg_parser().parse_args(argv)

    rng = np.random.default_rng(int(args.seed))
    device = _pick_device(torch, args.device)

    # On CPU instances, explicit thread caps are often faster + more stable.
    if device.type == "cpu":
        if int(args.torch_threads) > 0:
            torch.set_num_threads(int(args.torch_threads))
        if int(args.torch_interop_threads) > 0:
            torch.set_num_interop_threads(int(args.torch_interop_threads))

    ds = StreamingEndgameDataset(
        shard_dir=args.data_dir,
        cache_shards=args.cache_shards,
        include_debug=bool(args.color_swap_aug),
        device=None,  # keep tensors on CPU; move per-batch
    )
    n = len(ds)
    if n == 0:
        raise RuntimeError(f"Dataset is empty in {args.data_dir}")

    idx = np.arange(n, dtype=np.int64)
    rng.shuffle(idx)
    val_n = int(round(float(args.val_split) * n))
    val_idx = idx[:val_n].tolist()
    train_idx = idx[val_n:].tolist()

    train_loader = DataLoader(
        Subset(ds, train_idx),
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.num_workers),
        persistent_workers=bool(args.persistent_workers) and int(args.num_workers) > 0,
        prefetch_factor=int(args.prefetch_factor) if int(args.num_workers) > 0 else None,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_samples,
    )
    val_loader = DataLoader(
        Subset(ds, val_idx),
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        persistent_workers=bool(args.persistent_workers) and int(args.num_workers) > 0,
        prefetch_factor=int(args.prefetch_factor) if int(args.num_workers) > 0 else None,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_samples,
    )

    cfg = ModelConfig(
        channels=int(args.channels),
        blocks=int(args.blocks),
        norm=str(args.norm),
        dropout=float(args.dropout),
    )
    model = HexPolicyValueNet(cfg).to(device)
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

    best_val_acc = -1.0
    best_val_optimal_top1 = -1.0
    args.save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, int(args.epochs) + 1):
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

            # Augmentation: swap colors on the absolute board AND flip turn.
            # Requires debug fields (board, turn) from the dataset.
            if bool(args.color_swap_aug) and batch.board is not None and batch.turn is not None:
                board = batch.board.to(device)
                turn = batch.turn.to(device).to(torch.int64)
                swap_mask = torch.rand((int(board.shape[0]),), device=board.device) < 0.5
                if bool(swap_mask.any().item()):
                    # swap WHITE(0)<->BLACK(1)
                    b = board
                    b2 = torch.where(b == 0, torch.tensor(1, dtype=b.dtype, device=b.device), b)
                    b2 = torch.where(b2 == 1, torch.tensor(0, dtype=b.dtype, device=b.device), b2)
                    t2 = 1 - turn

                    cur = t2.view(-1, 1, 1)
                    opp = (1 - t2).view(-1, 1, 1)
                    empty_v = torch.tensor(2, dtype=b2.dtype, device=b2.device)
                    oob_v = torch.tensor(4, dtype=b2.dtype, device=b2.device)

                    x2 = torch.empty(
                        (int(b2.shape[0]), 5, int(b2.shape[1]), int(b2.shape[2])),
                        device=b2.device,
                        dtype=x.dtype,
                    )
                    x2[:, 0] = (b2 == cur).to(dtype=x.dtype)
                    x2[:, 1] = (b2 == opp).to(dtype=x.dtype)
                    x2[:, 2] = (b2 == empty_v).to(dtype=x.dtype)
                    x2[:, 3] = (b2 == oob_v).to(dtype=x.dtype)
                    x2[:, 4] = 1.0

                    x[swap_mask] = x2[swap_mask]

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
            }
            torch.save(ckpt, args.save_path)
            print(f"saved: {args.save_path} (val_optimal_top1={val_optimal_top1:.4f})")

    print(f"done. best_val_optimal_top1={best_val_optimal_top1:.4f} (best_val_acc={best_val_acc:.4f})")
    print("Tip: set env HEXOTHELLO_MODEL_PATH to this checkpoint for inference.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
