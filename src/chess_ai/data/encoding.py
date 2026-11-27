"""Mã hoá bàn cờ và nước đi — "nguồn chân lý" duy nhất cho biểu diễn dữ liệu.

================================================================================
TẠI SAO CẦN MODULE NÀY?
================================================================================
Mạng nơ-ron chỉ hiểu số, không hiểu ký hiệu FEN hay nước đi kiểu "e2e4". Module
này quy định cách chuyển:

    bàn cờ (chess.Board)  ──►  tensor (15, 8, 8)
    nước đi (chess.Move)  ──►  số nguyên 0..4095

Mọi nơi trong dự án (train, đánh giá, web API) đều dùng chung các hàm này, nhờ
vậy biểu diễn lúc huấn luyện và lúc suy luận luôn khớp nhau.

--------------------------------------------------------------------------------
A. BIỂU DIỄN BÀN CỜ: 15 KÊNH, MỖI KÊNH LÀ LƯỚI 8×8
--------------------------------------------------------------------------------
Kênh 0..5   : 6 loại quân TRẮNG (Tốt, Mã, Tượng, Xe, Hậu, Vua)
Kênh 6..11  : 6 loại quân ĐEN   (cùng thứ tự)
Kênh 12     : lượt đi — toàn số 1 nếu Trắng đi, toàn số 0 nếu Đen đi
Kênh 13     : ô XUẤT PHÁT của nước đi ngay trước đó (last move from)
Kênh 14     : ô ĐÍCH     của nước đi ngay trước đó (last move to)

Mỗi ô: có quân tương ứng -> 1.0, không có -> 0.0.
Kênh 13/14 cần biết nước đi trước; FEN không lưu thông tin này nên khi phân
tích một FEN bất kỳ, hai kênh đó sẽ bằng 0.

Hướng của lưới (giống cách vẽ bàn cờ trên màn hình):
    hàng 0 = hạng 8 (phía trên), hàng 7 = hạng 1 (phía dưới)
    cột  0 = cột a,             cột  7 = cột h

--------------------------------------------------------------------------------
B. MÃ HOÁ NƯỚC ĐI: 4096 LỚP
--------------------------------------------------------------------------------
    index = from_square * 64 + to_square      ∈ [0, 4095]

``from_square`` và ``to_square`` là chỉ số ô của python-chess (a1=0 … h8=63).
Phong cấp KHÔNG được mã hoá riêng: e7e8q và e7e8n dùng chung một index; khi
giải mã ta mặc định phong Hậu (queen). Đây là điểm đơn giản hoá có chủ ý.

--------------------------------------------------------------------------------
C. MASK NƯỚC HỢP LỆ
--------------------------------------------------------------------------------
Đầu ra Policy có 4096 lớp, nhưng tại một thế cờ chỉ vài chục nước là hợp lệ.
Khi suy luận, ta tạo mask ``(4096,)`` = True ở các nước hợp lệ rồi đặt logits
của nước sai luật thành -inf trước softmax -> xác suất nước sai luật = 0.
Hàm tương ứng: :func:`legal_moves_mask` và :func:`masked_softmax`.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import chess
import torch

# =============================================================================
# HẰNG SỐ
# =============================================================================
BOARD_SIZE = 8
NUM_SQUARES = 64
NUM_PIECE_CHANNELS = 12                 # 6 quân Trắng + 6 quân Đen
NUM_CHANNELS = 15                       # đủ 15 mặt phẳng (12 quân + lượt + 2 last move)
POLICY_SIZE = NUM_SQUARES * NUM_SQUARES  # 4096 lớp đầu ra Policy

# Vị trí các kênh đặc biệt (đặt tên để tránh "magic number").
TURN_CHANNEL = 12
LAST_MOVE_FROM_CHANNEL = 13
LAST_MOVE_TO_CHANNEL = 14

# Hạng 1 và hạng 8 (chỉ số 0-based) — nơi xảy ra phong cấp.
_PROMOTION_RANKS = (0, 7)


# =============================================================================
# TOẠ ĐỘ Ô CỜ <-> (hàng, cột) TRONG TENSOR
# =============================================================================
def square_to_rowcol(square: int) -> Tuple[int, int]:
    """Đổi chỉ số ô của python-chess sang ``(row, col)`` trong tensor.

    python-chess: a1=0, b1=1, …, h1=7, a2=8, …, h8=63 (hạng tăng dần).
    Tensor của ta: hàng 0 là hạng 8 (trên cùng) nên phải lật ngược hạng.

    Ví dụ: e2 = 12 -> rank=1, file=4 -> (row=6, col=4).
    """

    rank, file = divmod(square, 8)
    return 7 - rank, file


def rowcol_to_square(row: int, col: int) -> int:
    """Phép nghịch đảo của :func:`square_to_rowcol`."""

    rank = 7 - row
    return rank * 8 + col


def mirror_square(square: int) -> int:
    """Lật ô theo chiều dọc (hạng 1 <-> hạng 8), giữ nguyên cột.

    Dùng cho augmentation đổi màu: bàn cờ lật ngược + đổi màu quân tương đương
    với việc nhìn từ phía đối thủ. Phép ``square ^ 56`` đảo 3 bit cao (phần hạng)
    vì 56 = 0b111000.
    """

    return square ^ 56


def mirror_move(move: chess.Move) -> chess.Move:
    """Trả về nước đi đã lật dọc (dùng cho augmentation đổi màu)."""

    return chess.Move(
        mirror_square(move.from_square),
        mirror_square(move.to_square),
        promotion=move.promotion,
    )


def _piece_channel(piece: chess.Piece) -> int:
    """Trả về chỉ số kênh (0..11) của một quân cờ.

    ``piece.piece_type``: PAWN=1, KNIGHT=2, …, KING=6 (theo python-chess).
    Trừ 1 để thành 0..5. Quân Đen cộng thêm 6 -> kênh 6..11.
    """

    base = piece.piece_type - 1  # PAWN(1) -> 0
    return base if piece.color == chess.WHITE else base + 6


# =============================================================================
# BÀN CỜ -> TENSOR (15, 8, 8)
# =============================================================================
def board_to_tensor(
    board: chess.Board,
    last_move: Optional[chess.Move] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Mã hoá ``board`` thành tensor shape ``(15, 8, 8)``.

    Tham số:
        board:      thế cờ cần mã hoá (hàm không làm thay đổi board).
        last_move:  nước đi dẫn đến thế cờ này, dùng cho kênh 13/14.
                    Truyền ``None`` nếu không biết (ví dụ FEN nhập tay).
        dtype:      kiểu dữ liệu đầu ra, mặc định float32.

    Trả về:
        Tensor ``(NUM_CHANNELS, 8, 8)``.
    """

    # Bắt đầu với tensor toàn số 0.
    tensor = torch.zeros(NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE, dtype=dtype)

    # --- 12 kênh quân cờ -----------------------------------------------------
    # piece_map() trả về {square_index: Piece} cho mọi quân trên bàn.
    for square, piece in board.piece_map().items():
        row, col = square_to_rowcol(square)
        tensor[_piece_channel(piece), row, col] = 1.0

    # --- Kênh 12: lượt đi ----------------------------------------------------
    # Toàn 1 nếu Trắng đi; toàn 0 nếu Đen đi (tensor đã khởi tạo bằng 0).
    if board.turn == chess.WHITE:
        tensor[TURN_CHANNEL, :, :] = 1.0

    # --- Kênh 13/14: nước đi ngay trước đó ----------------------------------
    if last_move is not None:
        from_row, from_col = square_to_rowcol(last_move.from_square)
        to_row, to_col = square_to_rowcol(last_move.to_square)
        tensor[LAST_MOVE_FROM_CHANNEL, from_row, from_col] = 1.0
        tensor[LAST_MOVE_TO_CHANNEL, to_row, to_col] = 1.0

    return tensor


# =============================================================================
# NƯỚC ĐI <-> CHỈ SỐ LỚP (0..4095)
# =============================================================================
def move_to_index(move: chess.Move) -> int:
    """Mã hoá nước đi thành số nguyên ``[0, 4095]`` (bỏ qua phong cấp).

    Công thức: ``from_square * 64 + to_square``.
    Ví dụ: e2e4 -> from=12, to=28 -> 12*64 + 28 = 796.
    """

    return move.from_square * NUM_SQUARES + move.to_square


def index_to_move(
    index: int,
    board: Optional[chess.Board] = None,
    promotion: int = chess.QUEEN,
) -> chess.Move:
    """Giải mã số nguyên thành :class:`chess.Move`.

    Khi truyền ``board`` và nước đi trông giống tốt đi đến hàng cuối, hàm tự
    gắn quân phong cấp (mặc định Hậu) để nước đi hợp lệ.

    Tham số:
        index:     số trong [0, 4095].
        board:     thế cờ hiện tại (để kiểm tra phong cấp), có thể None.
        promotion: quân phong cấp mặc định, ``chess.QUEEN``.
    """

    if not 0 <= index < POLICY_SIZE:
        raise ValueError(f"Move index out of range: {index}")

    # divmod(796, 64) = (12, 28) -> from=12 (e2), to=28 (e4).
    from_square, to_square = divmod(index, NUM_SQUARES)
    move = chess.Move(from_square, to_square)

    if board is not None:
        piece = board.piece_at(from_square)
        # Là phong cấp nếu: có quân tại ô đi, đó là Tốt, và ô đến ở hàng 1/8.
        is_promotion = (
            piece is not None
            and piece.piece_type == chess.PAWN
            and to_square // 8 in _PROMOTION_RANKS
        )
        if is_promotion:
            move = chess.Move(from_square, to_square, promotion=promotion)

    return move


# =============================================================================
# MASK NƯỚC HỢP LỆ
# =============================================================================
def legal_move_indices(board: chess.Board) -> List[int]:
    """Trả về danh sách ĐÃ SẮP XẾP các index của mọi nước hợp lệ.

    Dùng ``set`` vì nhiều nước phong cấp khác nhau (q/r/b/n) có cùng index;
    ta chỉ cần một index cho mỗi cặp (from, to).
    """

    return sorted({move_to_index(move) for move in board.legal_moves})


def legal_moves_mask(
    board: chess.Board, device: Optional[torch.device] = None, dtype: torch.dtype = torch.bool
) -> torch.Tensor:
    """Trả về mask ``(4096,)``: ``True`` tại mọi nước HỢP LỆ, ``False`` nơi khác.

    Cách dùng điển hình::

        logits = logits.masked_fill(~mask, float("-inf"))
        probs  = torch.softmax(logits, dim=-1)

    Nhờ đó mọi xác suất rơi vào nước sai luật đều bằng 0.
    """

    mask = torch.zeros(POLICY_SIZE, dtype=dtype, device=device)
    mask[legal_move_indices(board)] = True
    return mask


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Softmax chỉ trên các vị trí ``mask == True``.

    Các vị trí bị mask được gán giá trị rất nhỏ (``-inf`` của dtype) trước khi
    softmax, nên xác suất của chúng xấp xỉ 0.

    ``logits`` và ``mask`` broadcast được với nhau, ví dụ logits (B, 4096) và
    mask (B, 4096) hoặc (1, 4096).
    """

    neg_inf = torch.finfo(logits.dtype).min
    masked = logits.masked_fill(~mask, neg_inf)
    return torch.softmax(masked, dim=dim)


# =============================================================================
# TIỆN ÍCH GIẢI MÃ TOP-K
# =============================================================================
def decode_top_moves(
    board: chess.Board, indices: Sequence[int], probs: Sequence[float], top_k: Optional[int] = None
) -> List[Tuple[chess.Move, float]]:
    """Ghép cặp index/xác suất thành ``[(Move, prob), ...]``.

    Nước giải mã ra không hợp lệ (có thể xảy ra nếu KHÔNG dùng mask) sẽ bị bỏ
    qua, nhờ vậy nơi gọi luôn nhận được nước đi chơi được.

    Tham số:
        board:   thế cờ hiện tại.
        indices: danh sách index lớp (đã sắp theo xác suất giảm dần).
        probs:   xác suất tương ứng.
        top_k:   dừng sau khi gom đủ ``top_k`` nước hợp lệ (None = lấy hết).
    """

    results: List[Tuple[chess.Move, float]] = []
    for index, prob in zip(indices, probs):
        move = index_to_move(int(index), board)
        if board.is_legal(move):
            results.append((move, float(prob)))
        if top_k is not None and len(results) >= top_k:
            break
    return results
