"""
wxPython GUI for playing Go against the AlphaZero engine.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, replace, field
import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import wx

from config import Config, DEFAULT_CONFIG
from go_env import GoState
from mcts import run_mcts
from model import GoModel
from utils import format_coord, get_device, load_checkpoint, save_checkpoint, save_sgf, load_sgf


BOARD_MARGIN = 30
STONE_RADIUS = 14
HEATMAP_MAX_RADIUS = 18


@dataclass
class GameController:
    config: Config
    model: GoModel
    device: torch.device
    state: GoState = None
    ai_as_black: bool = False
    ai_as_white: bool = True
    thinking: bool = False
    hinting: bool = False
    auto_playing: bool = False
    policy_last: Optional[np.ndarray] = None
    hint_move: Optional[int] = None
    last_value: Optional[float] = None
    value_history: List[float] = field(default_factory=list)
    last_search_time: Optional[float] = None
    score_history: List[float] = field(default_factory=list)
    review_index: Optional[int] = None

    def __post_init__(self) -> None:
        self.state = GoState(board_size=self.config.board_size, komi=self.config.komi)
        self.model.to(self.device)

    def reset(self) -> None:
        self.state = GoState(board_size=self.config.board_size, komi=self.config.komi)
        self.policy_last = None
        self.hint_move = None
        self.last_value = None
        self.value_history.clear()
        self.last_search_time = None
        self.score_history.clear()
        self.review_index = None

    def toggle_player_sides(self, human_plays_black: bool) -> None:
        self.ai_as_black = not human_plays_black
        self.ai_as_white = human_plays_black
        self.review_index = None

    def ai_should_play(self) -> bool:
        return (self.state.current_player == 1 and self.ai_as_black) or (
            self.state.current_player == -1 and self.ai_as_white
        )

    def play_move(self, move: int) -> int:
        self.hint_move = None
        self.review_index = None
        res = self.state.play_move(move)
        self._record_score()
        return res

    def run_ai_move(self, callback: callable) -> None:
        if self.thinking:
            return
        self.thinking = True

        def worker() -> None:
            try:
                import time
                t0 = time.perf_counter()
                policy, move = run_mcts(self.state, self.model, config=self.config, device=self.device)
                self.last_search_time = time.perf_counter() - t0
                self.policy_last = policy
                self.state.play_move(move)
                self._evaluate_current_value()
                self._record_score()
                wx.CallAfter(callback, None)
            except Exception as exc:  # noqa: BLE001
                wx.CallAfter(callback, exc)
            finally:
                self.thinking = False

    def request_hint(self, callback: callable) -> None:
        if self.thinking or self.hinting:
            return
        self.hinting = True

        def worker() -> None:
            try:
                hint_move, policy = self.suggest_move()
                self.hint_move = hint_move
                self.policy_last = policy
                self.last_value = None
                self.last_search_time = None
                wx.CallAfter(callback, hint_move, None)
            except Exception as exc:  # noqa: BLE001
                wx.CallAfter(callback, None, exc)
            finally:
                self.hinting = False

        threading.Thread(target=worker, daemon=True).start()

    def suggest_move(self) -> Tuple[int, np.ndarray]:
        # use a lighter search budget for hinting
        hint_cfg = replace(self.config)
        hint_cfg.num_mcts_simulations = max(30, self.config.num_mcts_simulations // 3)
        policy, move = run_mcts(self.state, self.model, config=hint_cfg, device=self.device)
        return move, policy

    def analyze_position(self, callback: callable) -> None:
        if self.thinking or self.hinting:
            return

        def worker() -> None:
            try:
                import time
                t0 = time.perf_counter()
                tensor = self.state.to_tensor(self.state.current_player).unsqueeze(0).to(self.device, non_blocking=True)
                with torch.no_grad():
                    policy_logits, value = self.model(tensor.float())
                    policy = torch.softmax(policy_logits[0], dim=0).cpu().numpy()
                    val = float(value.item())
                self.policy_last = policy
                self.last_value = val
                self.value_history.append(val)
                self.last_search_time = time.perf_counter() - t0
                wx.CallAfter(callback, val, None)
            except Exception as exc:  # noqa: BLE001
                wx.CallAfter(callback, None, exc)

        threading.Thread(target=worker, daemon=True).start()

    def toggle_auto_play(self, callback: callable) -> None:
        if self.auto_playing:
            self.auto_playing = False
            return
        self.auto_playing = True

        def worker() -> None:
            try:
                while self.auto_playing and not self.state.is_terminal():
                    if not (self.ai_as_black and self.ai_as_white):
                        # force AI vs AI for autoplay
                        self.ai_as_black = True
                        self.ai_as_white = True
                    import time
                    t0 = time.perf_counter()
                    policy, move = run_mcts(self.state, self.model, config=self.config, device=self.device)
                    self.last_search_time = time.perf_counter() - t0
                    self.policy_last = policy
                    self.state.play_move(move)
                    self._evaluate_current_value()
                    self._record_score()
                    wx.CallAfter(callback, None)
                wx.CallAfter(callback, "done")
            except Exception as exc:  # noqa: BLE001
                wx.CallAfter(callback, exc)
            finally:
                self.auto_playing = False

        threading.Thread(target=worker, daemon=True).start()

    def _evaluate_current_value(self) -> None:
        """Lightweight value eval for stats; ignores policy head."""
        try:
            tensor = self.state.to_tensor(self.state.current_player).unsqueeze(0).to(self.device, non_blocking=True)
            with torch.no_grad():
                _, value = self.model(tensor.float())
                val = float(value.item())
            self.last_value = val
            self.value_history.append(val)
        except Exception:
            pass

    def move_log_text(self, limit: int = 200) -> str:
        lines: List[str] = []
        for idx, (mv, caps) in enumerate(zip(self.state.move_history, self.state.capture_history)):
            color = "B" if idx % 2 == 0 else "W"
            coord = format_coord(mv, self.config.board_size)
            cap_txt = f" x{caps}" if caps else ""
            lines.append(f"{idx+1:3d}. {color} {coord}{cap_txt}")
        if len(lines) > limit:
            lines = lines[-limit:]
        return "\n".join(lines)

    def save_sgf_file(self, path: Path) -> None:
        save_sgf(path, self.state.move_history, self.config.board_size)

    def load_sgf_file(self, path: Path) -> None:
        moves = load_sgf(path, self.config.board_size)
        new_state = GoState(board_size=self.config.board_size, komi=self.config.komi)
        for mv in moves:
            new_state.play_move(mv)
        self.state = new_state
        self.policy_last = None
        self.hint_move = None
        self.last_value = None
        self.value_history.clear()
        self.review_index = None
        self._rebuild_score_history()

    def set_review_index(self, idx: Optional[int]) -> None:
        if idx is None:
            self.review_index = None
        else:
            self.review_index = max(0, min(idx, len(self.state.move_history)))

    def get_render_state(self) -> GoState:
        """Return current state or a reconstructed review state if review_index is set."""
        if self.review_index is None:
            return self.state
        new_state = GoState(board_size=self.config.board_size, komi=self.config.komi)
        for mv in self.state.move_history[: self.review_index]:
            new_state.play_move(mv)
        return new_state

    def _record_score(self) -> None:
        black, white = self.state.compute_score()
        self.score_history.append(black - white)

    def _rebuild_score_history(self) -> None:
        self.score_history.clear()
        temp = GoState(board_size=self.config.board_size, komi=self.config.komi)
        for mv in self.state.move_history:
            temp.play_move(mv)
            black, white = temp.compute_score()
            self.score_history.append(black - white)


class BoardPanel(wx.Panel):
    def __init__(self, parent: wx.Window, controller: GameController, on_update: callable):
        super().__init__(parent, style=wx.WANTS_CHARS)
        self.controller = controller
        self.on_update = on_update
        self.heatmap_enabled = False
        self.territory_enabled = False
        self.last_click: Optional[Tuple[int, int]] = None
        self.Bind(wx.EVT_PAINT, self.on_paint)
        self.Bind(wx.EVT_LEFT_DOWN, self.on_left_down)
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)

    def toggle_heatmap(self) -> None:
        self.heatmap_enabled = not self.heatmap_enabled
        self.Refresh()

    def toggle_territory(self) -> None:
        self.territory_enabled = not self.territory_enabled
        self.Refresh()

    def on_left_down(self, event: wx.MouseEvent) -> None:
        if self.controller.review_index is not None:
            return  # ignore clicks during review mode
        pos = event.GetPosition()
        coord = self.pixel_to_coord(pos)
        if coord is None:
            return
        move = coord[0] * self.controller.config.board_size + coord[1]
        if move not in self.controller.state.get_legal_moves():
            return
        self.controller.play_move(move)
        self.last_click = coord
        self.on_update()

    def pixel_to_coord(self, pos: wx.Point) -> Optional[Tuple[int, int]]:
        size = self.GetClientSize()
        board_px = min(size.width, size.height) - 2 * BOARD_MARGIN
        cell = board_px / (self.controller.config.board_size - 1)
        origin_x = (size.width - board_px) / 2
        origin_y = (size.height - board_px) / 2
        x = round((pos.x - origin_x) / cell)
        y = round((pos.y - origin_y) / cell)
        if 0 <= x < self.controller.config.board_size and 0 <= y < self.controller.config.board_size:
            return y, x  # row, col
        return None

    def coord_to_pixel(self, row: int, col: int) -> Tuple[int, int]:
        size = self.GetClientSize()
        board_px = min(size.width, size.height) - 2 * BOARD_MARGIN
        cell = board_px / (self.controller.config.board_size - 1)
        origin_x = (size.width - board_px) / 2
        origin_y = (size.height - board_px) / 2
        x = origin_x + col * cell
        y = origin_y + row * cell
        return int(x), int(y)

    def on_paint(self, _event: wx.PaintEvent) -> None:
        dc = wx.AutoBufferedPaintDC(self)
        dc.Clear()
        size = self.GetClientSize()
        render_state = self.controller.get_render_state()
        board_px = min(size.width, size.height) - 2 * BOARD_MARGIN
        cell = board_px / (self.controller.config.board_size - 1)
        origin_x = (size.width - board_px) / 2
        origin_y = (size.height - board_px) / 2

        # grid
        for i in range(self.controller.config.board_size):
            x1 = origin_x + i * cell
            dc.DrawLine(int(x1), int(origin_y), int(x1), int(origin_y + board_px))
            y1 = origin_y + i * cell
            dc.DrawLine(int(origin_x), int(y1), int(origin_x + board_px), int(y1))

        # territory overlay (light shading on empties)
        if self.territory_enabled:
            territory = render_state.territory_map()
            for r in range(self.controller.config.board_size):
                for c in range(self.controller.config.board_size):
                    if render_state.board[r, c] != 0:
                        continue
                    owner = territory[r, c]
                    if owner == 0:
                        continue
                    x, y = self.coord_to_pixel(r, c)
                    color = wx.Colour(200, 230, 255, 110) if owner == 1 else wx.Colour(255, 210, 210, 110)
                    dc.SetBrush(wx.Brush(color))
                    dc.SetPen(wx.Pen(color))
                    dc.DrawRectangle(int(x - cell * 0.4), int(y - cell * 0.4), int(cell * 0.8), int(cell * 0.8))

        # stones
        for r in range(self.controller.config.board_size):
            for c in range(self.controller.config.board_size):
                val = render_state.board[r, c]
                if val == 0:
                    continue
                x, y = self.coord_to_pixel(r, c)
                color = wx.Colour(20, 20, 20) if val == 1 else wx.Colour(240, 240, 240)
                dc.SetBrush(wx.Brush(color))
                dc.DrawCircle(x, y, STONE_RADIUS)

        # last move marker
        if render_state.move_history:
            last_move = render_state.move_history[-1]
            coord = move_to_coord(last_move, self.controller.config.board_size)
            if coord:
                x, y = self.coord_to_pixel(*coord)
                dc.SetPen(wx.Pen(wx.Colour(255, 0, 0), width=2))
                dc.DrawCircle(x, y, STONE_RADIUS // 2)

        # hint marker
        if self.controller.hint_move is not None:
            coord = move_to_coord(self.controller.hint_move, self.controller.config.board_size)
            if coord:
                x, y = self.coord_to_pixel(*coord)
                dc.SetPen(wx.Pen(wx.Colour(0, 180, 0), width=3))
                dc.SetBrush(wx.TRANSPARENT_BRUSH)
                dc.DrawRectangle(x - STONE_RADIUS, y - STONE_RADIUS, STONE_RADIUS * 2, STONE_RADIUS * 2)

        # heatmap
        if self.heatmap_enabled and self.controller.policy_last is not None and self.controller.review_index is None:
            max_prob = float(np.max(self.controller.policy_last[:-1]))
            if max_prob > 0:
                for idx, prob in enumerate(self.controller.policy_last[:-1]):
                    if prob <= 0:
                        continue
                    coord = move_to_coord(idx, self.controller.config.board_size)
                    if coord is None:
                        continue
                    x, y = self.coord_to_pixel(*coord)
                    alpha = int(80 + 120 * prob / max_prob)
                    radius = int(HEATMAP_MAX_RADIUS * prob / max_prob)
                    dc.SetBrush(wx.Brush(wx.Colour(255, 120, 0, alpha)))
                    dc.SetPen(wx.Pen(wx.Colour(255, 120, 0, alpha), width=1))
                    dc.DrawCircle(x, y, radius)


def move_to_coord(move: int, board_size: int) -> Optional[Tuple[int, int]]:
    if move == board_size * board_size:
        return None
    return divmod(move, board_size)


class ControlPanel(wx.Panel):
    def __init__(self, parent: wx.Window, controller: GameController, board_panel: BoardPanel, on_update: callable):
        super().__init__(parent)
        self.controller = controller
        self.board_panel = board_panel
        self.on_update = on_update
        self.status = wx.StaticText(self, label="NineNet Go ready")
        self.win_prob = wx.StaticText(self, label="Win prob: N/A")
        self.top_moves = wx.StaticText(self, label="Top moves: N/A")
        self.btn_new = wx.Button(self, label="New Game")
        self.btn_pass = wx.Button(self, label="Pass")
        self.btn_resign = wx.Button(self, label="Resign")
        self.btn_undo = wx.Button(self, label="Undo")
        self.btn_heatmap = wx.Button(self, label="Toggle Heatmap")
        self.btn_territory = wx.Button(self, label="Toggle Territory")
        self.btn_load = wx.Button(self, label="Load Model")
        self.btn_save = wx.Button(self, label="Save Model")
        self.btn_save_sgf = wx.Button(self, label="Save SGF")
        self.btn_load_sgf = wx.Button(self, label="Load SGF")
        self.btn_hint = wx.Button(self, label="Hint")
        self.btn_analyze = wx.Button(self, label="Analyze Position")
        self.btn_autoplay = wx.Button(self, label="Auto Play (AI vs AI)")
        self.btn_selfplay = wx.Button(self, label="Quick Self-Play")
        self.btn_review = wx.ToggleButton(self, label="Review Mode")
        self.btn_export = wx.Button(self, label="Export Analysis")
        self.choice_side = wx.Choice(self, choices=["Human Black", "Human White", "AI vs AI"])
        self.choice_side.SetSelection(0)
        self.choice_diff = wx.Choice(self, choices=["Easy", "Medium", "Hard"])
        self.choice_diff.SetSelection(1)
        self.log_box = wx.TextCtrl(self, style=wx.TE_MULTILINE | wx.TE_READONLY, size=(240, 220))
        self.score_text = wx.StaticText(self, label="Score: -")
        self.captures_text = wx.StaticText(self, label="Captures: -")
        self.value_text = wx.StaticText(self, label="Value: -")
        self.review_slider = wx.Slider(self, value=0, minValue=0, maxValue=0, style=wx.SL_HORIZONTAL)
        self.review_label = wx.StaticText(self, label="Review: off")
        self.SetMinSize((320, 720))

        sizer = wx.BoxSizer(wx.VERTICAL)
        for w in [
            self.status,
            self.win_prob,
            self.top_moves,
            self.value_text,
            self.btn_new,
            self.btn_pass,
            self.btn_resign,
            self.btn_undo,
            self.btn_heatmap,
            self.btn_territory,
            self.btn_hint,
            self.btn_analyze,
            self.btn_autoplay,
            self.btn_load,
            self.btn_save,
            self.btn_save_sgf,
            self.btn_load_sgf,
            self.btn_selfplay,
            self.btn_review,
            self.btn_export,
            self.review_label,
            self.review_slider,
            wx.StaticText(self, label="Side"),
            self.choice_side,
            wx.StaticText(self, label="Difficulty"),
            self.choice_diff,
            self.score_text,
            self.captures_text,
            wx.StaticText(self, label="Move log"),
            self.log_box,
        ]:
            sizer.Add(w, 0, wx.ALL | wx.EXPAND, 4)
        self.SetSizer(sizer)
        self.bind_events()

    def bind_events(self) -> None:
        self.btn_new.Bind(wx.EVT_BUTTON, self.on_new)
        self.btn_pass.Bind(wx.EVT_BUTTON, self.on_pass)
        self.btn_resign.Bind(wx.EVT_BUTTON, self.on_resign)
        self.btn_undo.Bind(wx.EVT_BUTTON, self.on_undo)
        self.btn_heatmap.Bind(wx.EVT_BUTTON, lambda _e: self.board_panel.toggle_heatmap())
        self.btn_territory.Bind(wx.EVT_BUTTON, lambda _e: self.board_panel.toggle_territory())
        self.btn_hint.Bind(wx.EVT_BUTTON, self.on_hint)
        self.btn_analyze.Bind(wx.EVT_BUTTON, self.on_analyze)
        self.btn_autoplay.Bind(wx.EVT_BUTTON, self.on_autoplay)
        self.btn_load.Bind(wx.EVT_BUTTON, self.on_load)
        self.btn_save.Bind(wx.EVT_BUTTON, self.on_save)
        self.btn_save_sgf.Bind(wx.EVT_BUTTON, self.on_save_sgf)
        self.btn_load_sgf.Bind(wx.EVT_BUTTON, self.on_load_sgf)
        self.btn_selfplay.Bind(wx.EVT_BUTTON, self.on_selfplay)
        self.btn_review.Bind(wx.EVT_TOGGLEBUTTON, self.on_review_toggle)
        self.review_slider.Bind(wx.EVT_SLIDER, self.on_review_slider)
        self.btn_export.Bind(wx.EVT_BUTTON, self.on_export)
        self.choice_side.Bind(wx.EVT_CHOICE, self.on_side_change)
        self.choice_diff.Bind(wx.EVT_CHOICE, self.on_diff_change)

    def on_new(self, _evt: wx.CommandEvent) -> None:
        self.controller.reset()
        self.status.SetLabel("New game started")
        self.board_panel.Refresh()
        self.on_update()

    def on_pass(self, _evt: wx.CommandEvent) -> None:
        move = self.controller.config.board_size * self.controller.config.board_size
        self.controller.play_move(move)
        self.on_update()

    def on_resign(self, _evt: wx.CommandEvent) -> None:
        winner = "White" if self.controller.state.current_player == 1 else "Black"
        self.status.SetLabel(f"Resigned. Winner: {winner}")

    def on_undo(self, _evt: wx.CommandEvent) -> None:
        if len(self.controller.state.move_history) >= 1:
            history = self.controller.state.move_history[:-1]
            self.controller.state = GoState(board_size=self.controller.config.board_size, komi=self.controller.config.komi)
            for mv in history:
                self.controller.state.play_move(mv)
            self.status.SetLabel("Undid last move")
            self.controller.hint_move = None
            self.board_panel.Refresh()
            self.on_update()

    def on_load(self, _evt: wx.CommandEvent) -> None:
        with wx.FileDialog(self, "Open model", wildcard="*.pt", style=wx.FD_OPEN) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                path = Path(dlg.GetPath())
                load_checkpoint(self.controller.model, path)
                self.status.SetLabel(f"Loaded model {path.name}")

    def on_save(self, _evt: wx.CommandEvent) -> None:
        with wx.FileDialog(self, "Save model", wildcard="*.pt", style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                path = Path(dlg.GetPath())
                save_checkpoint(self.controller.model, None, path)
                self.status.SetLabel(f"Saved model to {path.name}")

    def on_save_sgf(self, _evt: wx.CommandEvent) -> None:
        with wx.FileDialog(self, "Save SGF", wildcard="*.sgf", style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                path = Path(dlg.GetPath())
                self.controller.save_sgf_file(path)
                self.status.SetLabel(f"Saved SGF to {path.name}")

    def on_load_sgf(self, _evt: wx.CommandEvent) -> None:
        with wx.FileDialog(self, "Load SGF", wildcard="*.sgf", style=wx.FD_OPEN) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                path = Path(dlg.GetPath())
                try:
                    self.controller.load_sgf_file(path)
                    self.status.SetLabel(f"Loaded SGF {path.name}")
                    self.board_panel.Refresh()
                    self.on_update()
                except Exception as exc:  # noqa: BLE001
                    self.status.SetLabel(f"Load failed: {exc}")

    def on_selfplay(self, _evt: wx.CommandEvent) -> None:
        # Run a quick background self-play to slightly update model via policy target average
        self.status.SetLabel("Running quick self-play...")
        threading.Thread(target=self._selfplay_worker, daemon=True).start()

    def _selfplay_worker(self) -> None:
        try:
            from self_play import generate_self_play
            from train import train_once

            cfg = self.controller.config
            buf = generate_self_play(self.controller.model, config=cfg, games=2, device=self.controller.device)
            path = cfg.data_dir / "quick_selfplay.npz"
            buf.save(path)
            train_once(cfg, path, cfg.model_dir / "quick_model.pt")
            load_checkpoint(self.controller.model, cfg.model_dir / "quick_model.pt")
            wx.CallAfter(self.status.SetLabel, "Self-play + training done")
        except Exception as exc:  # noqa: BLE001
            wx.CallAfter(self.status.SetLabel, f"Error: {exc}")

    def on_side_change(self, _evt: wx.CommandEvent) -> None:
        choice = self.choice_side.GetSelection()
        if choice == 0:
            self.controller.toggle_player_sides(human_plays_black=True)
        elif choice == 1:
            self.controller.toggle_player_sides(human_plays_black=False)
        else:
            self.controller.ai_as_black = True
            self.controller.ai_as_white = True
        self.on_update()

    def on_diff_change(self, _evt: wx.CommandEvent) -> None:
        sel = self.choice_diff.GetSelection()
        if sel == 0:
            self.controller.config.num_mcts_simulations = 50
        elif sel == 1:
            self.controller.config.num_mcts_simulations = 200
        else:
            self.controller.config.num_mcts_simulations = 800
        self.status.SetLabel(f"Difficulty set to {self.choice_diff.GetString(sel)}")

    def on_hint(self, _evt: wx.CommandEvent) -> None:
        self.status.SetLabel("Hint: thinking...")
        self.controller.request_hint(callback=self._after_hint)

    def _after_hint(self, move: Optional[int], error: Exception | None) -> None:
        if error:
            self.status.SetLabel(f"Hint error: {error}")
            return
        if move is not None:
            self.status.SetLabel(f"Hint: {format_coord(move, self.controller.config.board_size)}")
        self.board_panel.Refresh()
        self.on_update()

    def on_analyze(self, _evt: wx.CommandEvent) -> None:
        self.status.SetLabel("Analyzing position...")
        self.controller.analyze_position(callback=self._after_analyze)

    def _after_analyze(self, value: Optional[float], error: Exception | None) -> None:
        if error:
            self.status.SetLabel(f"Analysis error: {error}")
            return
        if value is not None:
            self.value_text.SetLabel(f"Value (to-move): {value:+.3f}")
            self.status.SetLabel("Analysis done")
        self.board_panel.Refresh()
        self.on_update()

    def on_autoplay(self, _evt: wx.CommandEvent) -> None:
        if self.controller.auto_playing:
            self.controller.toggle_auto_play(callback=self._after_autoplay)
            self.status.SetLabel("Auto-play stopping...")
        else:
            self.status.SetLabel("Auto-play running (AI vs AI)")
            self.controller.toggle_auto_play(callback=self._after_autoplay)

    def _after_autoplay(self, result: Optional[str] | Exception | None) -> None:
        if isinstance(result, Exception):
            self.status.SetLabel(f"Auto-play error: {result}")
        elif result == "done":
            self.status.SetLabel("Auto-play finished")
        else:
            self.status.SetLabel("Auto-play tick")
        self.board_panel.Refresh()
        self.on_update()

    def on_review_toggle(self, evt: wx.CommandEvent) -> None:
        if self.btn_review.GetValue():
            self.controller.set_review_index(len(self.controller.state.move_history))
            self.review_slider.Enable(True)
            self.review_slider.SetMax(max(0, len(self.controller.state.move_history)))
            self.review_slider.SetValue(len(self.controller.state.move_history))
            self.review_label.SetLabel(f"Review: {self.review_slider.GetValue()}/{len(self.controller.state.move_history)}")
            self.status.SetLabel("Review mode on")
        else:
            self.controller.set_review_index(None)
            self.review_slider.SetValue(0)
            self.review_slider.Enable(False)
            self.review_label.SetLabel("Review: off")
            self.status.SetLabel("Review mode off")
        self.board_panel.Refresh()
        self.on_update()

    def on_review_slider(self, _evt: wx.CommandEvent) -> None:
        if not self.btn_review.GetValue():
            return
        val = self.review_slider.GetValue()
        self.controller.set_review_index(val)
        self.review_label.SetLabel(f"Review: {val}/{len(self.controller.state.move_history)}")
        self.board_panel.Refresh()
        self.on_update()

    def on_export(self, _evt: wx.CommandEvent) -> None:
        # Export current analysis to JSON
        render_state = self.controller.get_render_state()
        bs, ws = render_state.compute_score()
        data = {
            "board_size": self.controller.config.board_size,
            "komi": render_state.komi,
            "current_player": render_state.current_player,
            "move_history": render_state.move_history,
            "capture_history": render_state.capture_history,
            "captures": render_state.capture_counts,
            "score": {"black": bs, "white": ws},
            "policy": self.controller.policy_last.tolist() if self.controller.policy_last is not None else None,
            "value": self.controller.last_value,
            "app": "NineNet Go",
        }
        path = Path(self.controller.config.data_dir) / "ninenet_analysis.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        self.status.SetLabel(f"Exported analysis to {path}")


class StatsPanel(wx.Panel):
    """Custom-drawn stats/analysis panel with charts."""

    def __init__(self, parent: wx.Window, controller: GameController):
        super().__init__(parent)
        self.controller = controller
        self.last_policy: Optional[np.ndarray] = None
        self.last_value: Optional[float] = None
        self.value_history: List[float] = []
        self.last_search_time: Optional[float] = None
        self.score_history: List[float] = []
        self.SetMinSize((300, 260))
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self.Bind(wx.EVT_PAINT, self.on_paint)

    def set_data(
        self,
        policy: Optional[np.ndarray],
        value: Optional[float],
        history: List[float],
        search_time: Optional[float],
        score_history: List[float],
    ) -> None:
        self.last_policy = policy
        self.last_value = value
        self.value_history = history[-60:] if history else []
        self.last_search_time = search_time
        self.score_history = score_history[-60:] if score_history else []
        self.Refresh()

    def on_paint(self, _evt: wx.PaintEvent) -> None:
        dc = wx.AutoBufferedPaintDC(self)
        dc.Clear()
        size = self.GetClientSize()
        margin = 8
        x = margin
        y = margin

        # Win gauge from value
        dc.SetFont(wx.Font(10, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
        dc.DrawText("Win probability (to-move)", x, y)
        y += 18
        gauge_w = size.width - 2 * margin
        gauge_h = 18
        dc.SetPen(wx.Pen(wx.Colour(200, 200, 200)))
        dc.SetBrush(wx.Brush(wx.Colour(240, 240, 240)))
        dc.DrawRectangle(x, y, gauge_w, gauge_h)
        val = self.last_value if self.last_value is not None else 0.0
        pct = (val + 1) / 2.0  # map [-1,1] -> [0,1]
        pct = max(0.0, min(1.0, pct))
        dc.SetBrush(wx.Brush(wx.Colour(80, 160, 255)))
        dc.DrawRectangle(x, y, int(gauge_w * pct), gauge_h)
        dc.DrawText(f"{pct*100:5.1f}%", x + 4, y - 1)
        y += gauge_h + 12

        # Policy bar chart (top 6)
        dc.DrawText("Top policy moves", x, y)
        y += 18
        bar_area_w = size.width - 2 * margin
        bar_height = 14
        gap = 6
        if self.last_policy is not None and self.last_policy.size > 0:
            policy = self.last_policy[:-1]  # exclude pass
            top_idx = np.argsort(policy)[-6:][::-1]
            max_prob = float(policy[top_idx[0]]) if len(top_idx) > 0 else 1.0
            max_prob = max(max_prob, 1e-6)
            for idx in top_idx:
                prob = float(policy[idx])
                label = format_coord(idx, self.controller.config.board_size)
                dc.DrawText(f"{label}", x, y)
                bar_w = int(bar_area_w * (prob / max_prob))
                dc.SetBrush(wx.Brush(wx.Colour(255, 170, 60)))
                dc.DrawRectangle(x + 50, y, max(4, bar_w), bar_height)
                dc.DrawText(f"{prob*100:4.1f}%", x + 55 + max(4, bar_w), y)
                y += bar_height + gap
        else:
            dc.DrawText("No policy yet", x, y)
            y += bar_height + gap

        # Value history sparkline
        y += 6
        dc.DrawText("Value history", x, y)
        y += 18
        spark_h = 60
        spark_w = size.width - 2 * margin
        dc.SetPen(wx.Pen(wx.Colour(210, 210, 210)))
        dc.DrawRectangle(x, y, spark_w, spark_h)
        if self.value_history:
            vals = np.array(self.value_history[-60:])
            xs = np.linspace(x, x + spark_w, len(vals))
            # normalize to [0,1] from [-1,1]
            ys = y + spark_h * (1 - ((vals + 1) / 2))
            pts = list(zip(xs.tolist(), ys.tolist()))
            dc.SetPen(wx.Pen(wx.Colour(80, 160, 255), width=2))
            for i in range(len(pts) - 1):
                dc.DrawLine(int(pts[i][0]), int(pts[i][1]), int(pts[i + 1][0]), int(pts[i + 1][1]))
        else:
            dc.DrawText("No history yet", x + 6, y + 6)

        # Score diff sparkline (B-W)
        y += spark_h + 10
        dc.DrawText("Score diff (B-W)", x, y)
        y += 18
        score_h = 60
        score_w = size.width - 2 * margin
        dc.SetPen(wx.Pen(wx.Colour(210, 210, 210)))
        dc.DrawRectangle(x, y, score_w, score_h)
        if self.score_history:
            vals = np.array(self.score_history[-60:])
            minv, maxv = float(vals.min()), float(vals.max())
            span = max(1e-6, maxv - minv)
            xs = np.linspace(x, x + score_w, len(vals))
            ys = y + score_h * (1 - ((vals - minv) / span))
            pts = list(zip(xs.tolist(), ys.tolist()))
            dc.SetPen(wx.Pen(wx.Colour(40, 160, 80), width=2))
            for i in range(len(pts) - 1):
                dc.DrawLine(int(pts[i][0]), int(pts[i][1]), int(pts[i + 1][0]), int(pts[i + 1][1]))
        else:
            dc.DrawText("No score history", x + 6, y + 6)

        # Policy heat-grid mini board
        y += score_h + 10
        dc.DrawText("Policy heat grid", x, y)
        y += 18
        grid_size = min(160, size.width - 2 * margin)
        if self.last_policy is not None:
            cell = grid_size / self.controller.config.board_size
            base_x = x
            base_y = y
            policy = self.last_policy[:-1]
            max_prob = float(policy.max()) if policy.size > 0 else 1.0
            max_prob = max(max_prob, 1e-6)
            for idx, prob in enumerate(policy):
                r, c = divmod(idx, self.controller.config.board_size)
                color_intensity = int(255 * prob / max_prob)
                color = wx.Colour(255, 140, 0, 60 + min(180, color_intensity))
                dc.SetBrush(wx.Brush(color))
                dc.SetPen(wx.Pen(wx.Colour(220, 220, 220)))
                dc.DrawRectangle(int(base_x + c * cell), int(base_y + r * cell), int(cell), int(cell))
        else:
            dc.DrawText("No policy yet", x + 6, y + 6)

        # Search time
        y += grid_size + 10
        if self.last_search_time is not None:
            dc.DrawText(f"Last search: {self.last_search_time*1000:.1f} ms", x, y)
        else:
            dc.DrawText("Last search: N/A", x, y)

class MainFrame(wx.Frame):
    def __init__(self, config: Config):
        super().__init__(None, title="NineNet Go - AlphaZero 9x9", size=(1000, 720))
        device = get_device(config.device_preference)
        model = GoModel(config)
        controller = GameController(config=config, model=model, device=device)

        panel = wx.Panel(self)
        self.board_panel = BoardPanel(panel, controller, on_update=self.on_board_update)

        right_panel = wx.Panel(panel)
        scrolled = wx.ScrolledWindow(right_panel, style=wx.VSCROLL)
        scrolled.SetScrollRate(5, 5)
        self.control_panel = ControlPanel(scrolled, controller, self.board_panel, on_update=self.on_board_update)
        self.stats_panel = StatsPanel(scrolled, controller)
        self.controller = controller

        scrolled.SetSizer(wx.BoxSizer(wx.VERTICAL))
        scrolled.GetSizer().Add(self.control_panel, 0, wx.EXPAND | wx.ALL, 5)
        scrolled.GetSizer().Add(self.stats_panel, 0, wx.EXPAND | wx.ALL, 5)

        right_sizer = wx.BoxSizer(wx.VERTICAL)
        right_sizer.Add(scrolled, 1, wx.EXPAND)
        right_panel.SetSizer(right_sizer)
        right_panel.SetMinSize((340, 720))

        sizer = wx.BoxSizer(wx.HORIZONTAL)
        sizer.Add(self.board_panel, 2, wx.EXPAND | wx.ALL, 5)
        sizer.Add(right_panel, 0, wx.EXPAND | wx.ALL, 5)
        panel.SetSizer(sizer)

        self.statusbar = self.CreateStatusBar()
        self.on_board_update()

    def on_board_update(self) -> None:
        self.board_panel.Refresh()
        if self.controller.auto_playing:
            self.statusbar.SetStatusText("Auto-play running...")
        elif self.controller.ai_should_play():
            self.statusbar.SetStatusText("AI thinking...")
            self.controller.run_ai_move(callback=self._after_ai_move)
        else:
            self.statusbar.SetStatusText("Your move")

        # Update info panel
        if self.controller.policy_last is not None:
            policy = self.controller.policy_last
            top_indices = np.argsort(policy)[-3:][::-1]
            top_str = ", ".join(
                f"{format_coord(idx, self.controller.config.board_size)} {policy[idx]*100:.1f}%"
                for idx in top_indices
            )
            self.control_panel.top_moves.SetLabel(f"Top moves: {top_str}")
            self.control_panel.win_prob.SetLabel(
                f"Win prob: {(policy[:-1].max()*100):.1f}% (policy max)"
            )
        else:
            self.control_panel.top_moves.SetLabel("Top moves: N/A")
            self.control_panel.win_prob.SetLabel("Win prob: N/A")

        # move log
        self.control_panel.log_box.SetValue(self.controller.move_log_text())

        # score + captures
        render_state = self.controller.get_render_state()
        black_score, white_score = render_state.compute_score()
        caps = render_state.capture_counts
        self.control_panel.score_text.SetLabel(
            f"Score B:{black_score:.1f} W:{white_score:.1f} (komi {render_state.komi})"
        )
        self.control_panel.captures_text.SetLabel(
            f"Captures B:{caps.get(1,0)} W:{caps.get(-1,0)}"
        )
        self.stats_panel.set_data(
            self.controller.policy_last,
            self.controller.last_value,
            self.controller.value_history,
            self.controller.last_search_time,
            self.controller.score_history,
        )

        # review slider sync
        total = len(self.controller.state.move_history)
        self.control_panel.review_slider.SetMax(max(0, total))
        if self.control_panel.btn_review.GetValue():
            val = self.controller.review_index or total
            self.control_panel.review_slider.SetValue(val)
            self.control_panel.review_label.SetLabel(f"Review: {val}/{total}")
            self.control_panel.review_slider.Enable(True)
        else:
            self.control_panel.review_label.SetLabel("Review: off")
            self.control_panel.review_slider.Enable(False)

    def _after_ai_move(self, error: Exception | None) -> None:
        if error:
            self.statusbar.SetStatusText(f"Error: {error}")
        else:
            self.statusbar.SetStatusText("AI move done")
        self.board_panel.Refresh()
        if self.controller.state.is_terminal():
            winner = self.controller.state.compute_winner()
            msg = "Draw" if winner == 0 else "Black wins" if winner == 1 else "White wins"
            self.statusbar.SetStatusText(msg)
        else:
            self.on_board_update()


def main() -> None:
    cfg = DEFAULT_CONFIG
    cfg.ensure_dirs()
    app = wx.App(False)
    frame = MainFrame(cfg)
    frame.Show()
    app.MainLoop()


if __name__ == "__main__":
    main()
