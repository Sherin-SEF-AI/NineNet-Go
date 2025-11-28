"""
Evaluation script to pit two models or model vs random baseline.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch

from config import Config, DEFAULT_CONFIG
from go_env import GoState
from model import GoModel
from mcts import run_mcts
from utils import get_device, load_checkpoint


def random_policy(state: GoState) -> int:
    return random.choice(state.get_legal_moves())


def play_match(model_black: GoModel, model_white: GoModel | None, config: Config, device: torch.device) -> int:
    state = GoState(board_size=config.board_size, komi=config.komi)
    while not state.is_terminal():
        if state.current_player == 1:
            policy, move = run_mcts(state, model_black, config=config, device=device)
        else:
            if model_white:
                policy, move = run_mcts(state, model_white, config=config, device=device)
            else:
                move = random_policy(state)
        state.play_move(move)
    return state.compute_winner()


def run_evaluation(
    model_path_a: Path,
    model_path_b: Path | None = None,
    games: int = 10,
    config: Config = DEFAULT_CONFIG,
) -> None:
    device = get_device(config.device_preference)
    model_a = GoModel(config).to(device)
    load_checkpoint(model_a, model_path_a)
    model_b = None
    if model_path_b:
        model_b = GoModel(config).to(device)
        load_checkpoint(model_b, model_path_b)

    wins_a = wins_b = draws = 0
    for g in range(games):
        black_model = model_a if g % 2 == 0 else model_b or None
        white_model = model_b if g % 2 == 0 else model_a
        winner = play_match(black_model or model_a, white_model, config, device)
        if winner == 1 and black_model is model_a or winner == -1 and white_model is model_a:
            wins_a += 1
        elif winner == 0:
            draws += 1
        else:
            wins_b += 1
        print(f"[Eval] Game {g+1}/{games} winner: {winner}")
    print(f"Model A wins: {wins_a}, Model B wins: {wins_b}, Draws: {draws}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Go models.")
    parser.add_argument("--model_a", type=Path, required=True)
    parser.add_argument("--model_b", type=Path, default=None, help="Optional second model; if omitted, baseline random is used.")
    parser.add_argument("--games", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = DEFAULT_CONFIG
    run_evaluation(args.model_a, args.model_b, games=args.games, config=cfg)
