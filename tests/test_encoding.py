"""Kiểm thử phần mã hoá bàn cờ / nước đi — lõi quan trọng nhất của dự án.

Vì sao phần này quan trọng?
    Nếu mã hoá lúc train và lúc suy luận khác nhau (dù chỉ một ô), model sẽ
    "học một đằng, chơi một nẻo". Các test dưới đây khoá chặt:
        - toạ độ ô <-> (hàng, cột) phải round-trip đúng;
        - 15 kênh đúng nghĩa (12 quân + lượt đi + 2 kênh nước trước);
        - index nước đi = from*64 + to nằm trong [0, 4095];
        - mask chỉ cho phép nước hợp lệ và masked_softmax triệt tiêu nước sai luật;
        - phép lật bàn (mirror) dùng cho augmentation đúng.
"""

from __future__ import annotations

import chess
import torch

from chess_ai.data.encoding import (
    NUM_CHANNELS,
    POLICY_SIZE,
    board_to_tensor,
    index_to_move,
    legal_moves_mask,
    masked_softmax,
    mirror_move,
    mirror_square,
    move_to_index,
    rowcol_to_square,
    square_to_rowcol,
)


def test_square_roundtrip():
    """Mọi ô 0..63: square -> (row, col) -> square phải quay về đúng ô ban đầu."""
    for square in range(64):
        row, col = square_to_rowcol(square)
        assert rowcol_to_square(row, col) == square


def test_board_tensor_shape_and_turn():
    """Tensor phải có shape (15, 8, 8); kênh 12 phản ánh đúng lượt đi.

    Kênh 12 = toàn 1 nếu Trắng đi, toàn 0 nếu Đen đi.
    Sau khi Trắng đi e4, lượt chuyển sang Đen -> kênh 12 toàn 0.
    """
    board = chess.Board()
    tensor = board_to_tensor(board)
    assert tensor.shape == (NUM_CHANNELS, 8, 8)
    assert torch.allclose(tensor[12], torch.ones(8, 8))  # Trắng đang đi

    board.push_san("e4")
    tensor = board_to_tensor(board)
    assert torch.allclose(tensor[12], torch.zeros(8, 8))  # giờ đến lượt Đen


def test_piece_planes():
    """Đếm quân trên từng kênh ở thế ban đầu.

    Kênh 0..5 = quân Trắng (Tốt, Mã, Tượng, Xe, Hậu, Vua),
    kênh 6..11 = quân Đen cùng thứ tự.
    Thế ban đầu: 8 tốt mỗi bên, 1 vua mỗi bên, tổng 32 quân.
    """
    board = chess.Board()
    tensor = board_to_tensor(board)
    # Mỗi bên có 2 mã, 2 tượng, 2 xe, 1 hậu, 1 vua và 8 tốt.
    assert tensor[0].sum().item() == 8   # tốt Trắng
    assert tensor[6].sum().item() == 8   # tốt Đen
    assert tensor[5].sum().item() == 1   # vua Trắng
    assert tensor[11].sum().item() == 1  # vua Đen
    # Đúng 32 ô có quân trên 12 kênh quân cờ.
    assert tensor[:12].sum().item() == 32


def test_last_move_planes():
    """Kênh 13 (ô đi) và 14 (ô đến) phải bật đúng 1 ô khi biết nước trước.

    FEN không lưu nước trước, nên chỉ khi truyền last_move mới có thông tin.
    """
    board = chess.Board()
    move = chess.Move.from_uci("e2e4")
    board.push(move)
    tensor = board_to_tensor(board, last_move=move)
    assert tensor[13].sum().item() == 1
    assert tensor[14].sum().item() == 1


def test_move_index_roundtrip():
    """Công thức index = from*64 + to và phép giải mã phải khớp nhau.

    Ví dụ e2e4: e2 = 12, e4 = 28 -> 12*64 + 28 = 796.
    """
    index = move_to_index(chess.Move.from_uci("e2e4"))
    assert 0 <= index < POLICY_SIZE
    assert index == chess.E2 * 64 + chess.E4
    assert index_to_move(index) == chess.Move.from_uci("e2e4")


def test_promotion_decoding():
    """Phong cấp: index không lưu quân phong, giải mã mặc định thành Hậu.

    Thế cờ: Tốt Trắng ở e7, đi e7e8q. index_to_move(index, board) phải
    tự gắn promotion=QUEEN để nước đi hợp lệ.
    """
    # Tốt Trắng ở e7 phong cấp ở e8.
    board = chess.Board("8/4P3/8/8/8/8/8/4K2k w - - 0 1")
    index = move_to_index(chess.Move.from_uci("e7e8q"))
    move = index_to_move(index, board)
    assert move.promotion == chess.QUEEN
    assert board.is_legal(move)


def test_legal_mask_matches_legal_moves():
    """Mask phải có shape (4096,) và bật đúng số nước hợp lệ.

    Thế ban đầu có 20 nước hợp lệ (16 tốt + 4 mã). Mask dùng set() nên các
    biến thể phong cấp trùng index chỉ tính một lần.
    """
    board = chess.Board()
    mask = legal_moves_mask(board)
    assert mask.shape == (POLICY_SIZE,)
    # 20 nước hợp lệ ở thế ban đầu; không có phong cấp nên không bị gộp.
    assert mask.sum().item() == 20
    assert mask[move_to_index(chess.Move.from_uci("e2e4"))].item()


def test_mirror_square_and_move():
    """Lật bàn theo chiều dọc: a1 <-> a8, e4 <-> e5, e2e4 <-> e7e5.

    Đây là phép biến đổi dùng cho augmentation đổi màu: lật bàn + đổi màu quân
    cho ta góc nhìn của đối thủ, nhãn Value giữ nguyên.
    """
    assert mirror_square(chess.A1) == chess.A8
    assert mirror_square(chess.E4) == chess.E5
    assert mirror_move(chess.Move.from_uci("e2e4")) == chess.Move.from_uci("e7e5")
    promo = chess.Move.from_uci("e7e8q")
    assert mirror_move(promo) == chess.Move.from_uci("e2e1q")


def test_masked_softmax_zeroes_illegal_moves():
    """masked_softmax: tổng xác suất = 1 và nước sai luật có xác suất đúng 0.

    Cho logits toàn 0 (mọi nước "ngang nhau"), sau mask chỉ 20 nước hợp lệ
    được chia đều 1/20; nước a1a8 (không hợp lệ) phải bằng 0.
    """
    board = chess.Board()
    logits = torch.zeros(1, POLICY_SIZE)
    mask = legal_moves_mask(board).unsqueeze(0)
    probs = masked_softmax(logits, mask, dim=1)
    assert torch.isclose(probs.sum(), torch.tensor(1.0), atol=1e-5)
    illegal_index = move_to_index(chess.Move.from_uci("a1a8"))
    assert probs[0, illegal_index].item() == 0.0
