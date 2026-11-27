"""Kiểm thử mạng Policy–Value.

Ba điều được khoá:
    1. forward trả đúng shape: policy (B, 4096), value (B, 1);
    2. value luôn nằm trong [-1, 1] nhờ tanh ở đầu ra;
    3. build_model(cfg) dựng đúng kiến trúc từ ModelConfig và chạy được.
"""

from __future__ import annotations

import chess
import torch

from chess_ai.config import ModelConfig
from chess_ai.evaluation.predict import PolicyValueEngine
from chess_ai.models import ChessPolicyValueNet, build_model


def test_forward_shapes():
    """Với batch 4 thế cờ: logits phải (4, 4096), value phải (4, 1).

    Dùng mạng nhỏ (16 kênh, 2 block) để test nhanh.
    """
    model = ChessPolicyValueNet(in_channels=15, channels=16, num_res_blocks=2)
    x = torch.randn(4, 15, 8, 8)
    logits, value = model(x)
    assert logits.shape == (4, 4096)
    assert value.shape == (4, 1)


def test_value_range():
    """Value head kết thúc bằng tanh nên mọi giá trị phải nằm trong [-1, 1]."""
    model = ChessPolicyValueNet(in_channels=15, channels=16, num_res_blocks=1)
    x = torch.randn(8, 15, 8, 8)
    _, value = model(x)
    assert torch.all(value >= -1.0) and torch.all(value <= 1.0)


def test_build_model_from_config():
    """build_model phải dựng mạng từ ModelConfig và cho forward đúng shape.

    Đây là hàm được dùng chung ở train / evaluate / API, nên kiểm tra nó
    tương đương với việc kiểm tra kiến trúc được nạp từ checkpoint.
    """
    cfg = ModelConfig(in_channels=15, channels=8, num_res_blocks=1, policy_size=4096)
    model = build_model(cfg)
    assert model.count_parameters() > 0
    logits, value = model(torch.randn(2, 15, 8, 8))
    assert logits.shape == (2, 4096) and value.shape == (2, 1)


def test_smart_lookahead_finds_mate_in_one():
    """Smart Lookahead 1-ply phải luôn tìm ra nước chiếu hết 1 nước (Rd8#)."""
    model = ChessPolicyValueNet(in_channels=15, channels=8, num_res_blocks=1)
    engine = PolicyValueEngine(model)
    # Thế cờ back-rank mate: Trắng đi Rd8# (d1d8) chiếu hết ngay.
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
    move, value = engine.select_move_with_value(board, temperature=0.5, lookahead=1)
    assert move == chess.Move.from_uci("d1d8")
    assert value == 1.0


def test_smart_lookahead_avoids_blundering_mate_in_one():
    """Smart Lookahead phải né nước cho đối phương chiếu hết ngay ở nước sau."""
    model = ChessPolicyValueNet(in_channels=15, channels=8, num_res_blocks=1)
    engine = PolicyValueEngine(model)
    # Trắng có Vua g1, Tốt f2/g2/h2, Xe d1; Đen có Xe a8, Vua g8.
    # Nếu Xe Trắng rời hàng 1 (như d1d2), Đen đi Ra1# chiếu hết.
    # Một nước an toàn là g2g3 / h2h3 tạo ô thoát cho Vua hoặc giữ hàng 1.
    board = chess.Board("r5k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
    move = engine.select_move(board, temperature=0.0, lookahead=1, top_k=20)
    board.push(move)
    # Đảm bảo sau nước của Trắng, Đen không có nước chiếu hết ngay trong 1 nước.
    opponent_has_mate = False
    for reply in board.legal_moves:
        board.push(reply)
        if board.is_checkmate():
            opponent_has_mate = True
        board.pop()
        if opponent_has_mate:
            break
    assert not opponent_has_mate
