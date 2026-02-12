from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

import hexothello_rules as rules


@dataclass
class Node:
    pos: "rules.Position"
    to_play: int
    prior: float = 0.0
    visits: int = 0
    value_sum: float = 0.0
    children: Optional[Dict[int, "Node"]] = None  # action -> Node

    def q(self) -> float:
        return 0.0 if self.visits == 0 else self.value_sum / self.visits


class MCTS:
    """PUCT-style MCTS scaffold.

    Key invariant: expansion & state transitions go through C rules.

    TODO: wire in CNN priors/values from HexPolicyValueNet.
    """

    def __init__(self, c_puct: float = 1.5, sims: int = 128):
        self.c_puct = c_puct
        self.sims = sims

    def search(self, root: Node) -> Tuple[int, np.ndarray]:
        # Placeholder: just return uniform over legal actions.
        legal = rules.legal_moves(root.pos, int(root.to_play))
        n = rules.ARRAY_BOARD_SIZE
        actions = n * n + 1
        policy = np.zeros((actions,), dtype=np.float32)
        if len(legal) == 0:
            policy[-1] = 1.0
            return actions - 1, policy
        for r, c in legal:
            policy[r * n + c] = 1.0 / len(legal)
        best = int(np.argmax(policy))
        return best, policy
