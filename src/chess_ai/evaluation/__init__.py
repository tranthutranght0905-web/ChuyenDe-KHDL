"""Gói con ``evaluation`` — suy luận, chơi cờ và vẽ biểu đồ.

File chính:
    predict.py : predict_top_moves, PolicyValueEngine (mask + temperature).
    play.py    : đấu với đối thủ ngẫu nhiên hoặc Stockfish.
    plots.py   : vẽ đường loss / top-1 từ history.json.
"""

from __future__ import annotations

from .mcts import PolicyValueMCTS
from .play import (
    MatchResult,
    play_single_game,
    play_vs_random,
    play_vs_stockfish,
    random_opponent,
    run_match,
)
from .plots import plot_history, plot_history_file
from .predict import (
    PolicyValueEngine,
    load_model_from_checkpoint,
    predict_top_moves,
)

__all__ = [
    "MatchResult",
    "PolicyValueEngine",
    "PolicyValueMCTS",
    "load_model_from_checkpoint",
    "play_single_game",
    "play_vs_random",
    "play_vs_stockfish",
    "plot_history",
    "plot_history_file",
    "predict_top_moves",
    "random_opponent",
    "run_match",
]
