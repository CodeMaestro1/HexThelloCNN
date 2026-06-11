from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from ..utils.rules import optional_hexothello_rules, require_hexothello_rules

rules = optional_hexothello_rules()


PolicyValueFn = Callable[["rules.Position", int], Tuple[np.ndarray, float]]


@dataclass
class Node:
    pos: "rules.Position"
    to_play: int
    prior: float = 0.0
    visits: int = 0
    value_sum: float = 0.0
    children: Optional[Dict[int, "Node"]] = None  # action -> Node

    def q(self) -> float:
        return 0.0 if self.visits == 0 else self.value_sum / float(self.visits)


class MCTS:
    """PUCT-style MCTS using authoritative C rules.

    The policy/value function must return:
    - priors: float32[A] over actions (already masked/normalized is ideal)
    - value: scalar in [-1,1] from the perspective of `to_play`
    """

    def __init__(self, policy_value_fn: PolicyValueFn, c_puct: float = 1.5, sims: int = 128):
        self.policy_value_fn = policy_value_fn
        self.c_puct = float(c_puct)
        self.sims = int(sims)

        self._r = require_hexothello_rules()
        n = int(getattr(self._r, "ARRAY_BOARD_SIZE"))
        self._actions = int(n * n + 1)
        self._n = n

    def _expand(self, node: Node) -> float:
        priors, value = self.policy_value_fn(node.pos, int(node.to_play))
        priors = np.asarray(priors, dtype=np.float32)
        if priors.shape != (self._actions,):
            raise ValueError(f"priors must have shape {(self._actions,)}, got {priors.shape}")

        legal = self._r.legal_moves(node.pos, chr(int(node.to_play)))
        if len(legal) == 0:
            # Only NULL move.
            node.children = {
                self._actions - 1: Node(
                    pos=self._r.apply_null_move(node.pos),
                    to_play=1 - int(node.to_play),
                    prior=1.0,
                )
            }
            return float(value)

        children: Dict[int, Node] = {}
        # If priors are all zero (can happen if model is very unsure), fall back to uniform.
        total_p = 0.0
        for (r, c) in legal:
            a = int(r) * self._n + int(c)
            p = float(priors[a])
            if p < 0:
                p = 0.0
            total_p += p
            next_pos = self._r.apply_move(node.pos, int(r), int(c), chr(int(node.to_play)))
            children[a] = Node(pos=next_pos, to_play=1 - int(node.to_play), prior=p)

        if total_p <= 0.0:
            u = 1.0 / float(len(children))
            for ch in children.values():
                ch.prior = u
        else:
            inv = 1.0 / float(total_p)
            for ch in children.values():
                ch.prior = float(ch.prior) * inv

        node.children = children
        return float(value)

    def _select_child(self, node: Node) -> Tuple[int, Node]:
        assert node.children is not None
        parent_visits = max(1, node.visits)
        sqrt_parent = float(np.sqrt(parent_visits))
        best_a = -1
        best_child: Optional[Node] = None
        best_score = -1e30
        for a, ch in node.children.items():
            u = self.c_puct * float(ch.prior) * sqrt_parent / float(1 + ch.visits)
            score = -float(ch.q()) + float(u)
            if score > best_score:
                best_score = score
                best_a = int(a)
                best_child = ch
        assert best_child is not None
        return best_a, best_child

    def _simulate(self, node: Node) -> float:
        # Returns value from the perspective of node.to_play.
        if node.children is None:
            v = self._expand(node)
        else:
            _a, child = self._select_child(node)
            v = -self._simulate(child)

        node.visits += 1
        node.value_sum += float(v)
        return float(v)

    def search(self, root: Node) -> Tuple[int, np.ndarray]:
        for _ in range(self.sims):
            self._simulate(root)

        policy = np.zeros((self._actions,), dtype=np.float32)
        if root.children is None or len(root.children) == 0:
            policy[self._actions - 1] = 1.0
            return self._actions - 1, policy

        for a, ch in root.children.items():
            policy[int(a)] = float(ch.visits)

        s = float(policy.sum())
        if s <= 0.0:
            # With very low sims (e.g. 1), it's possible that no child was ever
            # selected and all visit counts stay at 0. Fall back to priors so we
            # still return a legal action.
            for a, ch in root.children.items():
                policy[int(a)] = float(max(0.0, ch.prior))
            s = float(policy.sum())
            if s <= 0.0:
                # Last resort: uniform over legal children.
                u = 1.0 / float(len(root.children))
                for a in root.children.keys():
                    policy[int(a)] = float(u)
                s = float(policy.sum())

        if s > 0.0:
            policy /= s
        best = int(np.argmax(policy))
        return best, policy
