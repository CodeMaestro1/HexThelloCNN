from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
except Exception as e:  # pragma: no cover
    raise ImportError("torch is required for hex_cnn") from e


@dataclass(frozen=True)
class ModelConfig:
    in_channels: int = 5
    channels: int = 64
    blocks: int = 6
    board_size: int = 15
    norm: str = "none"  # none|batch|group
    dropout: float = 0.0


def _make_norm(norm: str, ch: int) -> nn.Module:
    norm = (norm or "none").lower().strip()
    if norm in ("none", "", "off"):
        return nn.Identity()
    if norm in ("batch", "bn"):
        return nn.BatchNorm2d(ch)
    if norm in ("group", "gn"):
        # A reasonable default that works across widths.
        groups = 8
        while groups > 1 and (ch % groups) != 0:
            groups //= 2
        return nn.GroupNorm(num_groups=max(1, groups), num_channels=ch)
    raise ValueError(f"Unknown norm='{norm}'. Use none|batch|group")


class HexNeighborhoodConv(nn.Module):
    """Hexagonal 7-point convolution on the (row,col) embedding used by board.c.

    Uses neighbor offsets:
      (-1,0), (-1,+1), (0,-1), (0,+1), (+1,-1), (+1,0) plus center.

    This avoids treating diagonals (i-1,j-1) and (i+1,j+1) as neighbors
    (which would be a square-grid artifact).
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        # 7 weights per (out,in): center + 6 neighbors
        self.weight = nn.Parameter(torch.empty(out_ch, in_ch, 7))
        self.bias = nn.Parameter(torch.zeros(out_ch))
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)

    @staticmethod
    def _shift(x: Any, dr: int, dc: int) -> Any:
        # x: (B,C,H,W). Shift with zero padding (no wrap).
        b, c, h, w = x.shape
        y = torch.zeros_like(x)

        r_src0 = max(0, -dr)
        r_src1 = h - max(0, dr)
        c_src0 = max(0, -dc)
        c_src1 = w - max(0, dc)

        r_dst0 = max(0, dr)
        r_dst1 = r_dst0 + (r_src1 - r_src0)
        c_dst0 = max(0, dc)
        c_dst1 = c_dst0 + (c_src1 - c_src0)

        if r_src1 <= r_src0 or c_src1 <= c_src0:
            return y

        y[:, :, r_dst0:r_dst1, c_dst0:c_dst1] = x[:, :, r_src0:r_src1, c_src0:c_src1]
        return y

    def forward(self, x: Any) -> Any:
        # IMPORTANT: do not materialize (B,C,H,W,7) stacked tensor.
        # That blows up VRAM for large batches. Instead, accumulate each neighbor
        # contribution sequentially.

        out = self.bias.view(1, -1, 1, 1)

        # k=0 is center
        out = out + torch.einsum("bihw,oi->bohw", x, self.weight[:, :, 0])

        offsets = [(-1, 0), (-1, +1), (0, -1), (0, +1), (+1, -1), (+1, 0)]
        for k, (dr, dc) in enumerate(offsets, start=1):
            shifted = self._shift(x, dr, dc)
            out = out + torch.einsum("bihw,oi->bohw", shifted, self.weight[:, :, k])

        return out


class ResidBlock(nn.Module):
    def __init__(self, ch: int, norm: str = "none", dropout: float = 0.0):
        super().__init__()
        self.conv1 = HexNeighborhoodConv(ch, ch)
        self.conv2 = HexNeighborhoodConv(ch, ch)
        self.norm1 = _make_norm(norm, ch)
        self.norm2 = _make_norm(norm, ch)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout2d(p=float(dropout)) if float(dropout) > 0 else nn.Identity()

    def forward(self, x: Any) -> Any:
        y = self.act(self.norm1(self.conv1(x)))
        y = self.norm2(self.conv2(y))
        y = self.drop(y)
        return self.act(x + y)


class HexPolicyValueNet(nn.Module):
    """Policy + value network with hex-neighborhood convolutions.

    Output shapes:
    - logits: (B, A) where A = N*N + 1
    - value: (B, 1)

    Notes:
    - This is a scaffold: training loop and board encoding must be wired.
    - Legal move masking is done outside the model.
    """

    def __init__(self, cfg: ModelConfig = ModelConfig()):
        if torch is None:
            raise RuntimeError("PyTorch is required for HexPolicyValueNet")
        super().__init__()
        self.cfg = cfg
        n = cfg.board_size
        self.actions = n * n + 1

        norm = cfg.norm
        dropout = float(cfg.dropout)

        self.stem = nn.Sequential(
            HexNeighborhoodConv(cfg.in_channels, cfg.channels),
            _make_norm(norm, cfg.channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            *[ResidBlock(cfg.channels, norm=norm, dropout=dropout) for _ in range(cfg.blocks)]
        )

        # Policy head
        self.policy_conv = nn.Sequential(
            HexNeighborhoodConv(cfg.channels, 2),
            _make_norm(norm, 2),
            nn.ReLU(inplace=True),
        )
        self.policy_fc = nn.Linear(2 * n * n, n * n)
        self.null_fc = nn.Linear(2 * n * n, 1)

        # Value head
        self.value_conv = nn.Sequential(
            HexNeighborhoodConv(cfg.channels, 1),
            _make_norm(norm, 1),
            nn.ReLU(inplace=True),
        )
        self.value_fc = nn.Sequential(
            nn.Linear(n * n, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, x: Any) -> Tuple[Any, Any]:
        # x: (B,C,H,W)
        h = self.blocks(self.stem(x))

        p = self.policy_conv(h).flatten(1)
        board_logits = self.policy_fc(p)
        null_logit = self.null_fc(p)
        logits = torch.cat([board_logits, null_logit], dim=1)

        v = self.value_conv(h).flatten(1)
        value = self.value_fc(v)

        return logits, value

    def forward_numpy(self, x: np.ndarray) -> Tuple[np.ndarray, float]:
        """Convenience wrapper for inference without managing torch tensors."""
        with torch.no_grad():
            xt = torch.from_numpy(x).unsqueeze(0)
            try:
                dev = next(self.parameters()).device
            except StopIteration:  # pragma: no cover
                dev = torch.device("cpu")
            if dev.type != "cpu":
                xt = xt.to(dev, non_blocking=True)
            logits, value = self.forward(xt)
            return logits.squeeze(0).detach().cpu().numpy(), float(value.detach().item())
