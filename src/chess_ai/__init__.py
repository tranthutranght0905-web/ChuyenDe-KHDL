"""
chess_ai — Gói mã nguồn chính của đồ án "Deep Learning cho Cờ vua".

================================================================================
BẢN ĐỒ LUỒNG CODE (đọc từ trên xuống để hiểu toàn bộ dự án)
================================================================================

Mục tiêu: huấn luyện mạng Policy–Value để:
  - POLICY: dự đoán nước đi tốt nhất (phân phối xác suất trên 4096 nước đi).
  - VALUE : đánh giá thế cờ trong [-1, 1] theo góc nhìn BÊN ĐANG ĐI.

--------------------------------------------------------------------------------
A. DỮ LIỆU ĐẦU VÀO ĐẾN TỪ ĐÂU?
--------------------------------------------------------------------------------
  1) File PGN thô nằm ở: data/raw/*.pgn.zst (hoặc .pgn/.gz/.bz2)
     - Ví dụ đã tải: data/raw/lichess_2013-01.pgn.zst
     - Nếu chưa có dữ liệu lớn, dùng data/sample_games.pgn (4 ván mẫu).
  2) Hàm đọc PGN:
       chess_ai/data/dataset.py :: build_positions_from_pgn()
     Nó duyệt từng ván, từng nước đi, và tạo ra danh sách các "Position":
       Position(
           game_id       = số thứ tự ván (dùng để chia train/val theo ván),
           fen           = thế cờ TRƯỚC khi đi nước đó,
           last_move_uci = nước đi ngay trước đó (để tô 2 kênh 13/14),
           move_uci      = nước đi thực tế con người đã đi (NHÃN POLICY),
           value         = kết quả ván theo góc nhìn bên đang đi (NHÃN VALUE),
       )
     Quy ước nhãn VALUE:
       - Nếu bên đang đi thắng cuối ván  -> +1.0
       - Nếu hoà                          ->  0.0
       - Nếu bên đang đi thua cuối ván    -> -1.0
     (Nếu kết quả ván là "*" — chưa xác định — thì tạm gán 0.0.)

--------------------------------------------------------------------------------
B. DỮ LIỆU ĐƯỢC BIẾN THÀNH SỐ NHƯ THẾ NÀO?
--------------------------------------------------------------------------------
  3) chess_ai/data/encoding.py :: board_to_tensor(board, last_move)
     Biến bàn cờ thành tensor shape (15, 8, 8):
       - kênh 0..5   : 6 loại quân TRẮNG (Tốt, Mã, Tượng, Xe, Hậu, Vua)
       - kênh 6..11  : 6 loại quân ĐEN
       - kênh 12     : lượt đi (toàn 1 nếu Trắng đi, toàn 0 nếu Đen đi)
       - kênh 13     : ô XUẤT PHÁT của nước đi trước
       - kênh 14     : ô ĐÍCH của nước đi trước
     Mỗi ô có quân = 1.0, không có quân = 0.0.
  4) Mã hoá nước đi:
       move_to_index(move) = move.from_square * 64 + move.to_square
     => mỗi nước đi là một số nguyên trong [0, 4095] (4096 lớp).
     Phong cấp chưa mã hoá riêng; khi giải mã mặc định phong Hậu.

--------------------------------------------------------------------------------
C. DATASET & DATALOADER
--------------------------------------------------------------------------------
  5) chess_ai/data/dataset.py
       - ChessDataset.__getitem__() : FEN + nước đi -> (tensor 15x8x8, index, value)
       - split_by_game()            : chia TRAIN/VALIDATION THEO VÁN (chống rò rỉ)
       - build_dataloaders()        : tạo 2 DataLoader (train shuffle, val không)
     Khi bật augment: lật bàn + đổi màu (Board.mirror + mirror_move) để tăng dữ liệu.

--------------------------------------------------------------------------------
D. MÔ HÌNH Ở ĐÂU?
--------------------------------------------------------------------------------
  6) chess_ai/models/policy_value_net.py :: ChessPolicyValueNet
     Input  : (batch, 15, 8, 8)
     Body   : stem Conv3x3 -> N ResidualBlock (Conv-BN-ReLU)
     Output : policy_logits (batch, 4096)  +  value (batch, 1) trong [-1, 1]
     Cấu hình đã huấn luyện: channels=64, num_res_blocks=6, ~985.479 tham số.

--------------------------------------------------------------------------------
E. HUẤN LUYỆN Ở ĐÂU? GIÁ TRỊ BAO NHIÊU?
--------------------------------------------------------------------------------
  7) chess_ai/training/trainer.py :: Trainer.fit()
     Vòng lặp mỗi epoch:
       - lấy batch (states, targets, values) từ DataLoader
       - forward: policy_logits, value_pred = model(states)
       - policy_loss = CrossEntropy(policy_logits, targets)
       - value_loss  = MSE(value_pred, values)
       - loss        = policy_loss + value_loss_weight * value_loss
       - backward + optimizer.step()
     Đánh giá mỗi epoch bằng:
       - top-1 accuracy = % thế cờ mà nước đi đúng nằm trong dự đoán số 1
       - top-3 accuracy = % thế cờ mà nước đi đúng nằm trong 3 dự đoán đầu
       - value MAE      = trung bình |value_pred - value_true|
     Cấu hình chạy thật (configs/lichess.yaml):
       - 3000 ván, lọc Elo >= 1500 -> 201.807 thế cờ
       - 191.650 train / 10.157 validation
       - epochs=8, batch=256, lr=1e-3, Adam, cosine scheduler, augment=true
       - KẾT QUẢ cuối: val loss 3.418 | top-1 26.2% | top-3 47.2% | MAE 0.810
  8) Checkpoint tốt nhất được lưu tại: checkpoints/best.pt
     - best.pt.meta.json chứa epoch, val loss, metrics để web UI đọc nhanh.

--------------------------------------------------------------------------------
F. SUY LUẬN / ĐÁNH GIÁ / CHƠI
--------------------------------------------------------------------------------
  9) chess_ai/evaluation/predict.py
       - predict_top_moves() : trả về top-k nước đi + xác suất + value
       - PolicyValueEngine  : chọn nước đi (greedy hoặc sampling theo temperature)
     Ở lúc suy luận, dùng legal_moves_mask() để ÉP xác suất các nước SAI LUẬT = 0.
 10) chess_ai/evaluation/play.py
       - play_vs_random()    : đấu với đối thủ ngẫu nhiên
       - play_vs_stockfish() : đấu với Stockfish (giới hạn Elo/depth)
 11) chess_ai/evaluation/plots.py : vẽ đường loss / top-1.

--------------------------------------------------------------------------------
G. TRIỂN KHAI WEB
--------------------------------------------------------------------------------
 12) chess_ai/api/ (FastAPI)
       - service.py          : nạp checkpoint + gọi suy luận
       - training_manager.py : chạy huấn luyện ở thread nền cho web UI
       - app.py              : các route /api/*
 13) web/ (React + TypeScript + Tailwind)
       - Play / Analyze / Train / Model
       - Gọi API qua /api/*, hiển thị bàn cờ, xác suất nước đi, biểu đồ loss.

--------------------------------------------------------------------------------
G. CÔNG THỨC ĐÁNH GIÁ (tóm tắt)
--------------------------------------------------------------------------------
  Policy loss (Cross-Entropy):
      L_policy = -1/N * Σ log( softmax(logits)[target_class] )
  Value loss (MSE):
      L_value  = 1/N * Σ (value_pred - value_true)^2
  Tổng loss:
      L = L_policy + value_loss_weight * L_value     (value_loss_weight = 0.5)
  Top-k accuracy:
      acc_k = số mẫu có target nằm trong k logits lớn nhất / tổng số mẫu
  Value MAE:
      MAE = 1/N * Σ |value_pred - value_true|
  Eval bar trên web (quy về góc nhìn Trắng):
      white_share = 50 + 50 * (value nếu Trắng đi, ngược lại -value)

================================================================================
"""

from __future__ import annotations

# Phiên bản gói — chỉ mang tính thông tin.
__version__ = "0.1.0"

__all__ = ["__version__"]
