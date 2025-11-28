"""
Monte Carlo Tree Search with PUCT using the policy-value network.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from config import Config, DEFAULT_CONFIG
from go_env import GoState
from utils import coord_to_move


@dataclass
class MCTSNode:
    state: GoState
    parent: Optional["MCTSNode"] = None
    prior: float = 0.0
    children: Dict[int, "MCTSNode"] = field(default_factory=dict)
    visit_count: int = 0
    total_value: float = 0.0

    @property
    def q(self) -> float:
        return self.total_value / self.visit_count if self.visit_count > 0 else 0.0

    def expand(self, policy: np.ndarray) -> None:
        legal_moves = self.state.get_legal_moves()
        for move in legal_moves:
            if move not in self.children:
                child_state = self.state.clone()
                child_state.play_move(move)
                self.children[move] = MCTSNode(
                    state=child_state, parent=self, prior=float(policy[move])
                )

    def is_leaf(self) -> bool:
        return len(self.children) == 0


def softmax_temperature(counts: Dict[int, int], temperature: float) -> Dict[int, float]:
    if temperature <= 1e-3:
        best = max(counts.items(), key=lambda x: x[1])[0]
        return {best: 1.0}
    probs = {a: c ** (1 / temperature) for a, c in counts.items()}
    total = sum(probs.values())
    return {a: v / total for a, v in probs.items()}


class MCTS:
    def __init__(self, model: torch.nn.Module, config: Config = DEFAULT_CONFIG, device: Optional[torch.device] = None):
        self.model = model
        self.config = config
        self.device = device or torch.device("cpu")
        self.model.eval()

    def run(self, root_state: GoState) -> Tuple[np.ndarray, int]:
        root = MCTSNode(state=root_state.clone())
        # initial eval
        self._add_dirichlet_noise(root)
        for _ in range(self.config.num_mcts_simulations):
            node, path = self._select(root)
            value = self._evaluate(node)
            self._backpropagate(path, value)
        visit_counts = {a: child.visit_count for a, child in root.children.items()}
        policy = np.zeros(self.config.policy_size(), dtype=np.float32)
        total = sum(visit_counts.values()) + 1e-8
        for a, c in visit_counts.items():
            policy[a] = c / total
        temp = self._temperature_for_move(len(root_state.move_history))
        move = self._sample_move(visit_counts, temp)
        # Safety: ensure move is legal in the original root state; otherwise fallback.
        if not root_state.is_legal(move):
            legal = root_state.get_legal_moves()
            if legal:
                move = random.choice(legal)
        return policy, move

    def _temperature_for_move(self, move_idx: int) -> float:
        if move_idx < self.config.temperature_decay_move:
            return self.config.temperature_start
        return self.config.temperature_end

    def _select(self, root: MCTSNode) -> Tuple[MCTSNode, List[MCTSNode]]:
        node = root
        path = [node]
        while not node.is_leaf() and not node.state.is_terminal():
            best_score = -float("inf")
            best_child = None
            total_visits = sum(child.visit_count for child in node.children.values()) + 1
            for action, child in node.children.items():
                u = self.config.c_puct * child.prior * math.sqrt(total_visits) / (1 + child.visit_count)
                score = child.q + u
                if score > best_score:
                    best_score = score
                    best_child = child
            if best_child is None:
                break
            node = best_child
            path.append(node)
        return node, path

    def _evaluate(self, node: MCTSNode) -> float:
        state = node.state
        if state.is_terminal():
            winner = state.compute_winner()
            return 1.0 if winner == state.current_player else -1.0 if winner == -state.current_player else 0.0
        # Expand
        tensor = state.to_tensor(state.current_player).unsqueeze(0).to(self.device, non_blocking=True)
        with torch.no_grad():
            policy_logits, value = self.model(tensor.float())
            policy = torch.softmax(policy_logits[0], dim=0).cpu().numpy()
            value = float(value.item())
        node.expand(policy)
        return value

    def _backpropagate(self, path: List[MCTSNode], value: float) -> None:
        # Alternate value sign while walking back (value is from current player's perspective at leaf)
        for node in reversed(path):
            node.visit_count += 1
            node.total_value += value
            value = -value

    def _sample_move(self, counts: Dict[int, int], temperature: float) -> int:
        dist = softmax_temperature(counts, temperature)
        moves, probs = zip(*dist.items())
        return int(np.random.choice(moves, p=np.array(probs)))

    def _add_dirichlet_noise(self, root: MCTSNode) -> None:
        policy = np.ones(self.config.policy_size(), dtype=np.float32) / self.config.policy_size()
        root.expand(policy)
        if self.config.dirichlet_alpha > 0 and self.config.dirichlet_weight > 0:
            noise = np.random.dirichlet([self.config.dirichlet_alpha] * len(root.children))
            for (action, child), n in zip(root.children.items(), noise):
                child.prior = (1 - self.config.dirichlet_weight) * child.prior + self.config.dirichlet_weight * n


def run_mcts(
    root_state: GoState,
    model: torch.nn.Module,
    config: Config = DEFAULT_CONFIG,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, int]:
    mcts = MCTS(model, config=config, device=device)
    return mcts.run(root_state)
