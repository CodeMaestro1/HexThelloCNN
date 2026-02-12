from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
except Exception as e:  # pragma: no cover
    torch = None
    nn = None


@dataclass(frozen=True)
class ModelConfig:
    in_channels: int = 5
    channels: int = 64
    blocks: int = 6
    board_size: int = 15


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
        # Build the 7 stacked neighbor tensors: (B,C,H,W,7)
        neigh = [
            x,  # center
            self._shift(x, -1, 0),
            self._shift(x, -1, +1),
            self._shift(x, 0, -1),
            self._shift(x, 0, +1),
            self._shift(x, +1, -1),
            self._shift(x, +1, 0),
        ]
        stacked = torch.stack(neigh, dim=-1)
        # Weighted sum over in_channels and 7 neighbors
        # out[b,o,h,w] = sum_{i,k} stacked[b,i,h,w,k] * weight[o,i,k]
        out = torch.einsum("bihwk,oik->bohw", stacked, self.weight) + self.bias.view(1, -1, 1, 1)
        return out


class ResidBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = HexNeighborhoodConv(ch, ch)
        self.conv2 = HexNeighborhoodConv(ch, ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: Any) -> Any:
        y = self.act(self.conv1(x))
        y = self.conv2(y)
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

        self.stem = nn.Sequential(
            HexNeighborhoodConv(cfg.in_channels, cfg.channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[ResidBlock(cfg.channels) for _ in range(cfg.blocks)])

        # Policy head
        self.policy_conv = nn.Sequential(
            HexNeighborhoodConv(cfg.channels, 2),
            nn.ReLU(inplace=True),
        )
        self.policy_fc = nn.Linear(2 * n * n, n * n)
        self.null_fc = nn.Linear(2 * n * n, 1)

        # Value head
        self.value_conv = nn.Sequential(
            HexNeighborhoodConv(cfg.channels, 1),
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
            logits, value = self.forward(xt)
            return logits.squeeze(0).cpu().numpy(), float(value.item())
