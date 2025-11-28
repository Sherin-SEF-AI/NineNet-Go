"""
Central configuration for the 9x9 AlphaZero-style Go engine.
All defaults are conservative for laptop GPUs and can be overridden via CLI args.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    board_size: int = 9
    komi: float = 5.5
    num_mcts_simulations: int = 200
    c_puct: float = 1.4
    dirichlet_alpha: float = 0.03
    dirichlet_weight: float = 0.25
    temperature_start: float = 1.0
    temperature_decay_move: int = 20
    temperature_end: float = 0.1
    replay_buffer_size: int = 50_000
    batch_size: int = 128
    learning_rate: float = 1e-3
    num_epochs: int = 5
    value_loss_weight: float = 1.0
    l2_weight_decay: float = 1e-4
    device_preference: str = "auto"  # "auto" | "cuda" | "cpu"
    model_channels: int = 64
    num_res_blocks: int = 6
    self_play_games: int = 10
    max_game_len: int = 200
    seed: int = 42
    data_dir: Path = field(default_factory=lambda: Path("data"))
    model_dir: Path = field(default_factory=lambda: Path("models"))

    def policy_size(self) -> int:
        return self.board_size * self.board_size + 1  # +1 for pass

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)


DEFAULT_CONFIG = Config()
