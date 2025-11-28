"""
Utility helpers for device selection, checkpointing, move conversions, and logging.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional, Tuple

import torch
import numpy as np


def get_device(preference: str = "auto") -> torch.device:
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_checkpoint(model: torch.nn.Module, optimizer: Optional[torch.optim.Optimizer], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state": model.state_dict()}
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, path)


def load_checkpoint(model: torch.nn.Module, path: Path, optimizer: Optional[torch.optim.Optimizer] = None) -> None:
    payload = torch.load(path, map_location="cpu")
    model.load_state_dict(payload["model_state"])
    if optimizer is not None and "optimizer_state" in payload:
        optimizer.load_state_dict(payload["optimizer_state"])


def move_to_coord(move: int, board_size: int) -> Optional[Tuple[int, int]]:
    """Convert move index to (row, col). Pass returns None."""
    if move == board_size * board_size:
        return None
    return divmod(move, board_size)


def coord_to_move(row: Optional[int], col: Optional[int], board_size: int) -> int:
    """Convert (row, col) to move index. Pass uses None values."""
    if row is None or col is None:
        return board_size * board_size
    return row * board_size + col


def format_coord(move: int, board_size: int) -> str:
    coord = move_to_coord(move, board_size)
    if coord is None:
        return "pass"
    row, col = coord
    letters = "ABCDEFGHJKLMNOPQRSTUVWXYZ"
    return f"{letters[col]}{row + 1}"


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def flatten_board(board: np.ndarray) -> str:
    mapping = {0: ".", 1: "X", -1: "O"}
    rows = []
    for r in range(board.shape[0]):
        rows.append(" ".join(mapping[v] for v in board[r]))
    return "\n".join(rows)


# --- SGF helpers (minimal) ---------------------------------------------
def _sgf_coord(row: int, col: int) -> str:
    return chr(ord("a") + col) + chr(ord("a") + row)


def move_to_sgf_token(move: int, board_size: int, player_black: bool) -> str:
    coord = move_to_coord(move, board_size)
    color = "B" if player_black else "W"
    if coord is None:
        return f";{color}[]"
    row, col = coord
    return f";{color}[{_sgf_coord(row, col)}]"


def save_sgf(path: Path, move_history: list[int], board_size: int) -> None:
    tokens = []
    for idx, mv in enumerate(move_history):
        tokens.append(move_to_sgf_token(mv, board_size, player_black=idx % 2 == 0))
    content = f"(;GM[1]SZ[{board_size}]" + "".join(tokens) + ")"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def load_sgf(path: Path, board_size: int) -> list[int]:
    text = path.read_text(encoding="utf-8")
    sz_match = re.search(r"SZ\[(\d+)\]", text)
    if sz_match:
        sz_val = int(sz_match.group(1))
        if sz_val != board_size:
            raise ValueError(f"SGF size {sz_val} does not match board size {board_size}")
    moves: list[int] = []
    for match in re.finditer(r";([BW])\[([a-z]{0,2})\]", text):
        coord = match.group(2)
        if coord == "" or len(coord) != 2:
            move = board_size * board_size  # pass
        else:
            col = ord(coord[0]) - ord("a")
            row = ord(coord[1]) - ord("a")
            if not (0 <= row < board_size and 0 <= col < board_size):
                raise ValueError(f"Bad coord in SGF: {coord}")
            move = coord_to_move(row, col, board_size)
        moves.append(move)
    return moves
