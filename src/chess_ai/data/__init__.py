"""Gói con ``data`` — toàn bộ pipeline dữ liệu.

Các file:
    encoding.py : mã hoá bàn cờ (15 kênh) và nước đi (4096 lớp), mask hợp lệ.
    dataset.py  : đọc PGN -> Position -> Dataset/DataLoader, chia train/val.
    download.py : tải PGN hoặc sinh dữ liệu mẫu.

Gói này export các hàm hay dùng để nơi khác chỉ cần::

    from chess_ai.data import build_dataloaders, board_to_tensor
"""

from __future__ import annotations

from .dataset import (
    ChessDataset,
    build_dataloaders,
    build_positions_from_pgn,
    build_random_positions,
    collate_fn,
    split_by_game,
)
from .encoding import (
    NUM_CHANNELS,
    POLICY_SIZE,
    board_to_tensor,
    decode_top_moves,
    index_to_move,
    legal_move_indices,
    legal_moves_mask,
    masked_softmax,
    mirror_move,
    mirror_square,
    move_to_index,
    square_to_rowcol,
)

__all__ = [
    "NUM_CHANNELS",
    "POLICY_SIZE",
    "board_to_tensor",
    "decode_top_moves",
    "index_to_move",
    "legal_move_indices",
    "legal_moves_mask",
    "masked_softmax",
    "mirror_move",
    "mirror_square",
    "move_to_index",
    "square_to_rowcol",
    "ChessDataset",
    "build_dataloaders",
    "build_positions_from_pgn",
    "build_random_positions",
    "collate_fn",
    "split_by_game",
]
