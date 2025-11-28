"""
Self-play data generation for AlphaZero Go.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import torch

from config import Config, DEFAULT_CONFIG
from go_env import GoState
from mcts import run_mcts
from utils import get_device


@dataclass
class ReplayBuffer:
    capacity: int
    states: List[np.ndarray] = field(default_factory=list)
    policies: List[np.ndarray] = field(default_factory=list)
    values: List[float] = field(default_factory=list)

    def append(self, state: np.ndarray, policy: np.ndarray, value: float) -> None:
        if len(self.states) >= self.capacity:
            # simple FIFO
            self.states.pop(0)
            self.policies.pop(0)
            self.values.pop(0)
        self.states.append(state)
        self.policies.append(policy)
        self.values.append(value)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, states=np.stack(self.states), policies=np.stack(self.policies), values=np.array(self.values))

    @staticmethod
    def load(path: Path) -> "ReplayBuffer":
        data = np.load(path)
        buf = ReplayBuffer(capacity=len(data["states"]))
        buf.states = [s for s in data["states"]]
        buf.policies = [p for p in data["policies"]]
        buf.values = [float(v) for v in data["values"]]
        return buf

    def sample_batches(self, batch_size: int) -> Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        indices = list(range(len(self.states)))
        random.shuffle(indices)
        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i : i + batch_size]
            yield (
                np.stack([self.states[j] for j in batch_idx]),
                np.stack([self.policies[j] for j in batch_idx]),
                np.array([self.values[j] for j in batch_idx], dtype=np.float32),
            )


def generate_self_play(
    model: torch.nn.Module,
    config: Config = DEFAULT_CONFIG,
    games: int | None = None,
    buffer: ReplayBuffer | None = None,
    device: torch.device | None = None,
) -> ReplayBuffer:
    device = device or get_device(config.device_preference)
    buffer = buffer or ReplayBuffer(capacity=config.replay_buffer_size)
    model.to(device)
    for g in range(games or config.self_play_games):
        state = GoState(board_size=config.board_size, komi=config.komi)
        game_history: List[Tuple[np.ndarray, np.ndarray, int]] = []
        while not state.is_terminal() and len(state.move_history) < config.max_game_len:
            policy, move = run_mcts(state, model, config=config, device=device)
            state_tensor = state.to_tensor(state.current_player).numpy()
            game_history.append((state_tensor, policy, state.current_player))
            try:
                state.play_move(move)
            except ValueError:
                # Fallback: choose a random legal move (or pass) to keep game progressing
                legal = state.get_legal_moves()
                move = random.choice(legal)
                state.play_move(move)
        winner = state.compute_winner()
        for state_tensor, policy, player in game_history:
            outcome = 1.0 if winner == player else -1.0 if winner == -player else 0.0
            buffer.append(state_tensor, policy, outcome)
        print(f"[Self-Play] Game {g+1}/{games or config.self_play_games} winner: {'Black' if winner==1 else 'White' if winner==-1 else 'Draw'}")
    return buffer


if __name__ == "__main__":
    from model import GoModel

    cfg = DEFAULT_CONFIG
    device = get_device(cfg.device_preference)
    model = GoModel(cfg).to(device)
    buffer = generate_self_play(model, config=cfg, games=2, device=device)
    buffer.save(Path(cfg.data_dir) / "self_play.npz")
