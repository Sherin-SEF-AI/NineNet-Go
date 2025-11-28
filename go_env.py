"""
Minimal Go environment for 9x9 play with ko and suicide checks.
Board uses 1 for black, -1 for white, 0 for empty.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import torch

from utils import coord_to_move, move_to_coord


@dataclass
class GoState:
    board_size: int = 9
    komi: float = 5.5
    board: np.ndarray = field(default_factory=lambda: np.zeros((9, 9), dtype=np.int8))
    current_player: int = 1  # 1 for black, -1 for white
    move_history: List[int] = field(default_factory=list)
    capture_history: List[int] = field(default_factory=list)
    capture_counts: dict[int, int] = field(default_factory=lambda: {1: 0, -1: 0})
    previous_board: Optional[np.ndarray] = None
    pass_count: int = 0

    def clone(self) -> "GoState":
        return GoState(
            board_size=self.board_size,
            komi=self.komi,
            board=self.board.copy(),
            current_player=self.current_player,
            move_history=self.move_history.copy(),
            capture_history=self.capture_history.copy(),
            capture_counts=self.capture_counts.copy(),
            previous_board=None if self.previous_board is None else self.previous_board.copy(),
            pass_count=self.pass_count,
        )

    # --- Core rules -----------------------------------------------------
    def get_liberties(self, row: int, col: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        """Return stones in the group and their liberties."""
        color = self.board[row, col]
        if color == 0:
            return [], []
        visited = set()
        group = []
        liberties = []

        def dfs(r: int, c: int) -> None:
            if (r, c) in visited:
                return
            visited.add((r, c))
            group.append((r, c))
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.board_size and 0 <= nc < self.board_size:
                    val = self.board[nr, nc]
                    if val == 0:
                        liberties.append((nr, nc))
                    elif val == color:
                        dfs(nr, nc)

        dfs(row, col)
        return group, liberties

    def remove_dead_stones(self, color: int) -> int:
        removed = 0
        visited = set()
        for r in range(self.board_size):
            for c in range(self.board_size):
                if self.board[r, c] == color and (r, c) not in visited:
                    group, libs = self.get_liberties(r, c)
                    visited.update(group)
                    if not libs:
                        for gr, gc in group:
                            self.board[gr, gc] = 0
                            removed += 1
        return removed

    def is_legal(self, move: int) -> bool:
        if move == self.board_size * self.board_size:  # pass
            return True
        coord = move_to_coord(move, self.board_size)
        if coord is None:
            return True
        row, col = coord
        if self.board[row, col] != 0:
            return False
        test_state = self.clone()
        test_state.play_move(move, check_legal=False)
        # suicide: after placing and captures, the played stone must have liberties
        group, libs = test_state.get_liberties(row, col)
        if not libs:
            return False
        # Ko rule: board position cannot repeat previous_board
        if self.previous_board is not None and np.array_equal(test_state.board, self.previous_board):
            return False
        return True

    def get_legal_moves(self) -> List[int]:
        moves = []
        for r in range(self.board_size):
            for c in range(self.board_size):
                move = coord_to_move(r, c, self.board_size)
                if self.is_legal(move):
                    moves.append(move)
        moves.append(self.board_size * self.board_size)  # pass
        return moves

    def play_move(self, move: int, check_legal: bool = True) -> int:
        """Execute move. Raises ValueError on illegal moves when check_legal is True. Returns captures."""
        if check_legal and not self.is_legal(move):
            raise ValueError(f"Illegal move: {move}")
        self.previous_board = self.board.copy()
        captured = 0
        if move == self.board_size * self.board_size:
            self.pass_count += 1
        else:
            row, col = move_to_coord(move, self.board_size)
            assert row is not None and col is not None
            self.board[row, col] = self.current_player
            captured = self.remove_dead_stones(-self.current_player)
            if captured > 0:
                self.capture_counts[self.current_player] += captured
            # suicide check: ensure own group still has liberties
            group, libs = self.get_liberties(row, col)
            if not libs and captured == 0 and check_legal:
                # revert
                self.board[row, col] = 0
                raise ValueError("Suicidal move")
            self.pass_count = 0
        self.move_history.append(move)
        self.capture_history.append(captured)
        self.current_player *= -1
        return captured

    # --- Terminal and scoring ------------------------------------------
    def is_terminal(self) -> bool:
        if self.pass_count >= 2:
            return True
        if len(self.move_history) >= self.board_size * self.board_size * 2:
            return True
        return False

    def compute_score(self) -> Tuple[float, float]:
        """Simple Tromp-Taylor-like scoring with territory fill and komi."""
        black_stones = np.sum(self.board == 1)
        white_stones = np.sum(self.board == -1)
        territory_black = 0
        territory_white = 0
        visited = np.zeros_like(self.board, dtype=bool)

        for r in range(self.board_size):
            for c in range(self.board_size):
                if self.board[r, c] != 0 or visited[r, c]:
                    continue
                # flood fill empty region
                stack = [(r, c)]
                region = []
                owners = set()
                while stack:
                    rr, cc = stack.pop()
                    if visited[rr, cc]:
                        continue
                    visited[rr, cc] = True
                    region.append((rr, cc))
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nr, nc = rr + dr, cc + dc
                        if 0 <= nr < self.board_size and 0 <= nc < self.board_size:
                            val = self.board[nr, nc]
                            if val == 0 and not visited[nr, nc]:
                                stack.append((nr, nc))
                            elif val != 0:
                                owners.add(val)
                if len(owners) == 1:
                    owner = owners.pop()
                    if owner == 1:
                        territory_black += len(region)
                    else:
                        territory_white += len(region)

        black_score = float(black_stones + territory_black)
        white_score = float(white_stones + territory_white + self.komi)
        return black_score, white_score

    def territory_map(self) -> np.ndarray:
        """Return array with 1 for black territory, -1 for white territory, 0 otherwise."""
        owners_map = np.zeros_like(self.board, dtype=np.int8)
        visited = np.zeros_like(self.board, dtype=bool)
        for r in range(self.board_size):
            for c in range(self.board_size):
                if self.board[r, c] != 0 or visited[r, c]:
                    continue
                stack = [(r, c)]
                region = []
                owners = set()
                while stack:
                    rr, cc = stack.pop()
                    if visited[rr, cc]:
                        continue
                    visited[rr, cc] = True
                    region.append((rr, cc))
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nr, nc = rr + dr, cc + dc
                        if 0 <= nr < self.board_size and 0 <= nc < self.board_size:
                            val = self.board[nr, nc]
                            if val == 0 and not visited[nr, nc]:
                                stack.append((nr, nc))
                            elif val != 0:
                                owners.add(val)
                if len(owners) == 1:
                    owner = owners.pop()
                    for rr, cc in region:
                        owners_map[rr, cc] = owner
        return owners_map

    def compute_winner(self) -> int:
        """Return 1 if black wins, -1 if white wins, 0 draw (with komi and territory)."""
        black, white = self.compute_score()
        if abs(black - white) < 1e-6:
            return 0
        return 1 if black > white else -1

    # --- Neural net conversion -----------------------------------------
    def to_tensor(self, player: int) -> torch.Tensor:
        """Return tensor [C=3, H, W] with current, opponent, player-to-move planes."""
        current = (self.board == player).astype(np.float32)
        opp = (self.board == -player).astype(np.float32)
        player_plane = np.full_like(current, 1.0 if self.current_player == player else 0.0, dtype=np.float32)
        stacked = np.stack([current, opp, player_plane], axis=0)
        return torch.from_numpy(stacked)

    # --- Examples ------------------------------------------------------
    """
    Example usage:

    >>> state = GoState(board_size=9)
    >>> legal = state.get_legal_moves()
    >>> state.play_move(0)  # Black at (0,0)
    >>> state.play_move(coord_to_move(0, 1, 9))  # White at (0,1)
    >>> tensor = state.to_tensor(player=1)
    """
