"""Kiểm thử pipeline dữ liệu PGN -> Position -> Dataset/DataLoader.

Các test xác nhận:
    - đọc PGN mẫu ra đủ thế cờ và nhãn Value chỉ thuộc {-1, 0, +1};
    - mỗi mẫu Dataset có shape (15, 8, 8), target trong [0, 4095], value scalar;
    - collate_fn gộp đúng dtype/shape cho PyTorch;
    - chia train/val theo VÁN không bị rò rỉ (không ván nào nằm cả hai phía);
    - augmentation vẫn tạo mẫu hợp lệ;
    - dữ liệu sinh ngẫu nhiên chạy được (smoke test).
"""

from __future__ import annotations

from pathlib import Path

import torch

from chess_ai.data.dataset import (
    ChessDataset,
    build_positions_from_pgn,
    build_random_positions,
    collate_fn,
    split_by_game,
)

# File PGN 4 ván nổi tiếng đi kèm dự án.
SAMPLE_PGN = Path(__file__).resolve().parents[1] / "data" / "sample_games.pgn"


def test_build_positions_from_sample():
    """Đọc PGN mẫu phải ra hơn 50 thế cờ; Value luôn theo bên đang đi.

    Nhãn Value chỉ có thể là +1 (bên đi thắng ván), 0 (hoà) hoặc -1 (thua),
    vì được suy từ kết quả cuối ván và đổi dấu theo màu bên đang đi.
    """
    positions = build_positions_from_pgn(SAMPLE_PGN)
    assert len(positions) > 50
    # Value luôn xét theo góc nhìn bên đang đi.
    assert all(p.value in (-1.0, 0.0, 1.0) for p in positions)


def test_dataset_item_shapes():
    """Một mẫu Dataset gồm: state (15,8,8), target int 0..4095, value scalar."""
    positions = build_positions_from_pgn(SAMPLE_PGN)
    dataset = ChessDataset(positions)
    state, target, value = dataset[0]
    assert state.shape == (15, 8, 8)
    assert isinstance(target, int) and 0 <= target < 4096
    assert value.shape == ()  # tensor 0 chiều (scalar)


def test_collate_shapes():
    """collate_fn phải tạo batch đúng dtype cho vòng huấn luyện.

    states : (B, 15, 8, 8) float32  -> đầu vào model
    targets: (B,)          int64    -> CrossEntropyLoss yêu cầu long
    values : (B,)          float32  -> MSELoss
    """
    positions = build_positions_from_pgn(SAMPLE_PGN)
    batch = [ChessDataset(positions)[i] for i in range(4)]
    states, targets, values = collate_fn(batch)
    assert states.shape == (4, 15, 8, 8)
    assert targets.dtype == torch.long and targets.shape == (4,)
    assert values.dtype == torch.float32 and values.shape == (4,)


def test_split_by_game_has_no_leakage():
    """Chia theo ván: tập game_id của train và val phải RỜI NHAU hoàn toàn.

    Đồng thời tổng số mẫu hai phía phải bằng ban đầu (không mất mẫu nào,
    trừ trường hợp val rỗng đặc biệt đã xử lý riêng trong split_by_game).
    """
    positions = build_positions_from_pgn(SAMPLE_PGN)
    train, val = split_by_game(positions, val_split=0.25, seed=1)
    train_games = {p.game_id for p in train}
    val_games = {p.game_id for p in val}
    assert train_games.isdisjoint(val_games)  # không rò rỉ giữa train và val
    assert len(train) + len(val) == len(positions)


def test_augmentation_produces_valid_samples():
    """Bật augment (lật bàn + đổi màu 50%) vẫn phải cho mẫu hợp lệ.

    Kiểm tra 30 mẫu đầu: shape giữ nguyên, target vẫn trong 0..4095,
    value vẫn là scalar (không cần đổi dấu vì đã xét theo bên đang đi).
    """
    positions = build_positions_from_pgn(SAMPLE_PGN)
    dataset = ChessDataset(positions, augment=True)
    for index in range(min(30, len(dataset))):
        state, target, value = dataset[index]
        assert state.shape == (15, 8, 8)
        assert 0 <= target < 4096
        assert value.shape == ()


def test_random_positions_smoke():
    """Smoke test dữ liệu ngẫu nhiên: chỉ cần pipeline chạy, không cần học.

    Nước đi ngẫu nhiên không mang tín hiệu cờ vua; test này đảm bảo
    build_random_positions + Dataset không lỗi.
    """
    positions = build_random_positions(num_games=3, seed=0, max_plies=20)
    assert len(positions) > 0
    dataset = ChessDataset(positions)
    state, target, _ = dataset[0]
    assert state.shape == (15, 8, 8)
