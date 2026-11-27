# BÁO CÁO ĐỒ ÁN

## ỨNG DỤNG HỌC SÂU (DEEP LEARNING) XÂY DỰNG MÔ HÌNH POLICY–VALUE CHO CỜ VUA

**Công nghệ:** Python 3.12 · PyTorch · python-chess · FastAPI · React + TypeScript + Tailwind CSS
**Mục tiêu:** Học có giám sát (supervised learning) từ dữ liệu ván đấu người (Lichess), dự đoán **nước đi tốt nhất (Policy)** và **đánh giá thế cờ (Value)**.

> Tài liệu này phản ánh đúng kết quả của mã nguồn kèm theo. Mọi số liệu (số ván, số thế cờ, loss, độ chính xác) đều được trích từ lần chạy thật trên dữ liệu Lichess 2013-01.

---

## MỤC LỤC

- [CHƯƠNG 1: GIỚI THIỆU VÀ CHUẨN BỊ DỮ LIỆU](#chương-1-giới-thiệu-và-chuẩn-bị-dữ-liệu)
- [CHƯƠNG 2: KHÁM PHÁ DỮ LIỆU VÀ LỰA CHỌN MÔ HÌNH](#chương-2-khám-phá-dữ-liệu-và-lựa-chọn-mô-hình)
- [CHƯƠNG 3: HUẤN LUYỆN, TỐI ƯU HÓA VÀ ĐÁNH GIÁ MÔ HÌNH](#chương-3-huấn-luyện-tối-ưu-hóa-và-đánh-giá-mô-hình)
- [CHƯƠNG 4: TRIỂN KHAI, ỨNG DỤNG VÀ KẾT LUẬN](#chương-4-triển-khai-ứng-dụng-và-kết-luận)

---

# CHƯƠNG 1: GIỚI THIỆU VÀ CHUẨN BỊ DỮ LIỆU

## 1.1. Đặt vấn đề

Cờ vua là bài toán kinh điển của trí tuệ nhân tạo: không gian trạng thái khoảng `10^47` thế cờ, hệ số phân nhánh trung bình ~35. Các động cơ truyền thống (Stockfish) dùng tìm kiếm + hàm đánh giá thủ công. Cách tiếp cận hiện đại (AlphaZero, Leela Chess Zero) thay thế bằng **mạng nơ-ron Policy–Value**:

- **Policy** `p(a|s)`: phân phối xác suất trên các nước đi, cho biết nên đi nước nào.
- **Value** `v(s)`: đánh giá thế cờ trong `[-1, 1]` (thắng/hoà/thua) theo góc nhìn bên đang đi.

Đồ án xây dựng mạng Policy–Value bằng **học có giám sát**: học từ nước đi thực tế của con người trong các ván đấu Lichess, và học Value từ kết quả cuối ván.

## 1.2. Mục tiêu và phạm vi

**Mục tiêu**
1. Xây dựng pipeline dữ liệu: PGN → tensor, mã hoá bàn cờ và nước đi, chia tập chống rò rỉ.
2. Thiết kế mạng CNN dư (ResNet) với hai đầu ra Policy (4096 nước) và Value (scalar).
3. Huấn luyện, tối ưu và đánh giá trên cả cấu hình nhẹ (CPU, 3.000 ván) lẫn cấu hình mở rộng (Colab T4 GPU, 30.000 ván, `128×8`).
4. Tích hợp thuật toán tìm kiếm thuần Policy–Value (**Smart Lookahead 1-ply** và **MCTS PUCT kiểu AlphaZero** — không dùng Minimax, không Alpha–Beta, không bảng điểm quân thủ công).
5. Triển khai thành ứng dụng web 5 phân hệ (REST API FastAPI + React UI: **Play, Analyze, History, Train, Model**).

**Phạm vi**
- Dữ liệu: dump chuẩn của Lichess (tháng 2013-01), lọc Elo ≥ 1500 (baseline CPU 3.000 ván) và Elo ≥ 1600 (bản mở rộng GPU 30.000 ván).
- Học có giám sát thuần (chưa dùng self-play reinforcement learning); suy luận hỗ trợ **Policy-only**, **Smart Lookahead 1-ply** và **MCTS (PUCT)**.
- Phần cứng thực nghiệm: **CPU** (kiểm thử/baseline) và **Google Colab Tesla T4 GPU** (bản checkpoint hiện hành `checkpoints/best.pt`).

## 1.3. Cơ sở lý thuyết

### 1.3.1. Biểu diễn bàn cờ (15 kênh)
Mạng nơ-ron không hiểu ký hiệu FEN, nên bàn cờ được mã hoá thành tensor `(15, 8, 8)`:

| Kênh | Ý nghĩa |
|------|---------|
| 0–5 | Quân Trắng: Tốt, Mã, Tượng, Xe, Hậu, Vua (1 nếu có quân tại ô) |
| 6–11 | Quân Đen: Tốt, Mã, Tượng, Xe, Hậu, Vua |
| 12 | Lượt đi (toàn 1 nếu Trắng đi, toàn 0 nếu Đen đi) |
| 13 | Ô **xuất phát** của nước đi ngay trước đó |
| 14 | Ô **đích** của nước đi ngay trước đó |

Quy ước hướng: hàng 0 = hạng 8 (trên cùng), hàng 7 = hạng 1, cột 0 = cột a — giống cách vẽ bàn cờ trên màn hình.

```python
def board_to_tensor(board, last_move=None):
    tensor = torch.zeros(15, 8, 8)
    for square, piece in board.piece_map().items():
        row, col = square_to_rowcol(square)
        channel = (piece.piece_type - 1) + (0 if piece.color == chess.WHITE else 6)
        tensor[channel, row, col] = 1.0
    if board.turn == chess.WHITE:
        tensor[12, :, :] = 1.0
    if last_move is not None:
        fr, fc = square_to_rowcol(last_move.from_square)
        tr, tc = square_to_rowcol(last_move.to_square)
        tensor[13, fr, fc] = 1.0
        tensor[14, tr, tc] = 1.0
    return tensor
```

### 1.3.2. Mã hoá nước đi (4096 lớp)
Mỗi nước đi là cặp (ô đi, ô đến): `index = from_square * 64 + to_square ∈ [0, 4095]`. Phong cấp không mã hoá riêng (khi giải mã mặc định phong Hậu). Có thể loại các nước không hợp lệ bằng **mask** ở lúc suy luận.

### 1.3.3. Nhãn Value
Với mỗi thế cờ, nhãn Value lấy từ **kết quả ván đấu**, quy về góc nhìn bên đang đi:
`thắng = +1`, `hoà = 0`, `thua = -1` (đảo dấu nếu bên đang đi là Đen).

## 1.4. Môi trường và công cụ

| Thành phần | Phiên bản |
|------------|-----------|
| Python | 3.12.10 |
| PyTorch | 2.7.1+cpu |
| python-chess | 1.11.2 |
| FastAPI / Uvicorn | 0.141 / 0.52 |
| Node.js / npm | 22.22 / 10.9 |
| Frontend | React 19, TypeScript 5.9, Vite 8, Tailwind CSS 4, react-chessboard 5, chess.js 1.4, Recharts 3 |

## 1.5. Chuẩn bị dữ liệu

### 1.5.1. Nguồn dữ liệu
Sử dụng **Lichess Open Database** — dump chuẩn tháng 2013-01:

```
https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst
```

Kích thước tải về: **17.8 MB** (nén `.zst`), lưu tại `data/raw/lichess_2013-01.pgn.zst`. Ngoài ra dự án có `data/sample_games.pgn` (4 ván nổi tiếng: Opera, Immortal, Evergreen, Réti–Tartakower) để chạy thử offline không cần mạng.

### 1.5.2. Pipeline tiền xử lý
```
PGN (.pgn/.gz/.bz2/.zst)
        │  build_positions_from_pgn()      # đọc PGN, lọc Elo
        ▼
List[Position(game_id, fen, last_move_uci, move_uci, value)]
        │  split_by_game()                 # chia train/val THEO VÁN (chống rò rỉ)
        ▼
ChessDataset ──► board_to_tensor() (15,8,8) + move_to_index() (0..4095)
        ▼
DataLoader (batch)
```

Điểm quan trọng chống **rò rỉ dữ liệu**: chia tập **theo `game_id`** thay vì theo từng thế cờ, vì các thế cờ trong cùng một ván rất giống nhau.

```python
def split_by_game(positions, val_split=0.05, seed=42):
    game_ids = sorted({p.game_id for p in positions})
    random.Random(seed).shuffle(game_ids)
    n_val = int(round(len(game_ids) * val_split))
    val_ids = set(game_ids[:n_val])
    train = [p for p in positions if p.game_id not in val_ids]
    val   = [p for p in positions if p.game_id in val_ids]
    return train, val
```

### 1.5.3. Cấu hình cấu trúc dữ liệu
```python
class Position(NamedTuple):
    game_id: int
    fen: str                 # bàn cờ (lưu FEN để tiết kiệm bộ nhớ)
    last_move_uci: str | None
    move_uci: str            # nước đi thực tế (nhãn Policy)
    value: float             # nhãn Value theo góc nhìn bên đi
```

## 1.6. Cấu trúc mã nguồn

```
deep-learning/
├── configs/{default.yaml, lichess.yaml}   # cấu hình
├── src/chess_ai/
│   ├── data/      encoding.py · dataset.py · download.py
│   ├── models/    policy_value_net.py
│   ├── training/  metrics.py · trainer.py
│   ├── evaluation/predict.py · mcts.py (PUCT) · play.py · plots.py
│   ├── api/       app.py · service.py · game_history.py · training_manager.py · schemas.py
│   └── utils/     seed.py · logging_utils.py
├── scripts/       train · evaluate · predict · play · download_data · serve …
├── web/           React + TypeScript + Tailwind UI (5 trang: Play/Analyze/History/Train/Model)
├── train_colab.ipynb · train_kaggle.ipynb # notebook huấn luyện GPU miễn phí
└── tests/         pytest (29 test)
```

## 1.7. Kết luận chương 1
Đã chuẩn bị đầy đủ môi trường, dữ liệu Lichess và pipeline biến PGN thành tensor `(15,8,8)` với nhãn Policy (4096 lớp) và Value (kết quả ván). Nền tảng đã sẵn sàng cho bước khám phá dữ liệu và thiết kế mô hình ở chương sau.

---

# CHƯƠNG 2: KHÁM PHÁ DỮ LIỆU VÀ LỰA CHỌN MÔ HÌNH

## 2.1. Khám phá dữ liệu (EDA)

Tập dữ liệu dùng để huấn luyện: **3000 ván** (lọc Elo ≥ 1500, bỏ 495 ván yếu), tương ứng **201,807 thế cờ**.

### 2.1.1. Thống kê tổng quan

| Chỉ số | Giá trị |
|--------|---------|
| Số ván | 3,000 |
| Số thế cờ | 201,807 |
| Elo trung bình (Trắng/Đen) | 1653 / 1645 |
| Số ply trung bình / ván | 67.3 |
| Số ply trung vị | 63 |
| Số ply ngắn nhất / dài nhất | 2 / 244 |
| Thế cờ có Trắng đi | 50.4% |

### 2.1.2. Phân bố kết quả ván

| Kết quả | Số ván | Tỉ lệ |
|---------|--------|-------|
| Trắng thắng (1-0) | 1,519 | 50.6% |
| Đen thắng (0-1) | 1,379 | 46.0% |
| Hoà (1/2-1/2) | 102 | 3.4% |

**Nhận xét:** lợi thế đi trước thể hiện rõ (Trắng thắng ~50.6%), tỉ lệ hoà thấp (3.4%) — phù hợp với trình độ nghiệp dư ~1650 Elo (hoà ít hơn so với đỉnh cao).

### 2.1.3. Phân bố nước đi đầu tiên của Trắng

| Nước đi | Số ván | Tỉ lệ |
|---------|--------|-------|
| `e4` | 1,741 | 58.0% |
| `d4` | 788 | 26.3% |
| `e3` | 127 | 4.2% |
| `c4` | 90 | 3.0% |
| `Nf3` | 71 | 2.4% |
| `g3` / `d3` / `b3` | 45 / 34 / 31 | ~1% mỗi nước |

**Nhận xét:** `e4` và `d4` chiếm tới **84.3%** khai cuộc — đây là tín hiệu mạnh để mô hình học Policy. Đây cũng là căn cứ kiểm chứng ở chương 3: mô hình dự đoán `e4` 57.8% và `d4` 27.8% cho thế cờ xuất phát — gần như trùng khớp phân bố thực tế.

### 2.1.4. Vấn đề mất cân bằng
- Ván hoà chỉ 3.4% → nhãn Value lệch về `±1`; cần theo dõi MAE của Value.
- Nước đi phân bố rất lệch (long-tail): một vài nước đi phổ biến, vô số nước đi hiếm → Policy dùng Cross-Entropy là phù hợp.

## 2.2. Lựa chọn mô hình

### 2.2.1. So sánh các kiến trúc

| Kiến trúc | Ưu điểm | Nhược điểm | Phù hợp |
|-----------|---------|------------|---------|
| **CNN / ResNet** | Bàn cờ như ảnh 8×8; dễ huấn luyện; kinh nghiệm AlphaZero | Khó nắm quan hệ xa tức thời | ✅ Chọn |
| GNN | Mỗi ô là một node, học quan hệ động | Phức tạp, hội tụ chậm hơn | Mở rộng |
| Transformer | 64 ô là 64 token, quan hệ toàn cục | Cần dữ liệu rất lớn, nặng | Mở rộng |

Đồ án chọn **ResNet (CNN dư)** vì bàn cờ ánh xạ tự nhiên sang ảnh đa kênh, huấn luyện nhanh trên CPU và là điểm khởi đầu vững chắc.

### 2.2.2. Kiến trúc Policy–Value Network

```
input (15, 8, 8)
   │
   ▼ Stem: Conv 3×3 (64→kênh) + BN + ReLU
   │
   ▼ N = 6 Residual Blocks: [Conv3×3-BN-ReLU → Conv3×3-BN → +residual → ReLU]
   │
   ├──► Policy Head: Conv1×1 (kênh→2) + BN + ReLU → Flatten(128) → Linear → 4096 logits
   │
   └──► Value Head : Conv1×1 (kênh→1) + BN + ReLU → Flatten(64) → Linear(64) → ReLU → Linear(1) → tanh ∈ [-1,1]
```

```python
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + x)

class ChessPolicyValueNet(nn.Module):
    def forward(self, x):
        x = self.res_blocks(self.stem(x))
        p = F.relu(self.policy_bn(self.policy_conv(x))).flatten(1)
        policy_logits = self.policy_fc(p)                     # (B, 4096)
        v = F.relu(self.value_bn(self.value_conv(x))).flatten(1)
        value = torch.tanh(self.value_fc2(F.relu(self.value_fc1(v))))  # (B, 1)
        return policy_logits, value
```

### 2.2.3. Cấu hình mô hình và số tham số

| Siêu tham số | Bản Baseline (CPU) | Bản Chính thức hiện hành (Colab T4 GPU) |
|--------------|--------------------|-----------------------------------------|
| `in_channels` | 15 | 15 |
| `channels` (độ rộng) | 64 | **128** |
| `num_res_blocks` (độ sâu) | 6 | **8** |
| `policy_size` | 4096 | 4096 |
| `dropout` | 0.0 | 0.0 |
| **Tổng tham số** | **985,479** (~1.0 M) | **2,913,927** (~2.91 M) |

## 2.3. Kết luận chương 2
Dữ liệu có cấu trúc rõ ràng, tín hiệu mạnh ở khai cuộc (`e4`/`d4`). Kiến trúc ResNet Policy–Value linh hoạt cho phép chạy bản nhẹ (~1M tham số) trên CPU và mở rộng mượt mà lên bản `128×8` (~2.91M tham số) trên GPU T4 mà không phải thay đổi mã nguồn suy luận.

---

# CHƯƠNG 3: HUẤN LUYỆN, TỐI ƯU HÓA VÀ ĐÁNH GIÁ MÔ HÌNH

## 3.1. Thiết lập huấn luyện

### 3.1.1. Hàm mất mát
Kết hợp hai thành phần:

```
loss = CrossEntropy(policy_logits, nước_đi_thực_tế)  +  λ · MSE(value_pred, kết_quả_ván)
```

với `λ = value_loss_weight = 0.5`.

### 3.1.2. Siêu tham số (config `lichess.yaml`)

| Thành phần | Giá trị |
|-----------|---------|
| Bộ tối ưu | Adam |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| LR scheduler | Cosine Annealing |
| Batch size | 256 |
| Epochs | 8 |
| Gradient clipping | 1.0 (norm) |
| `value_loss_weight` | 0.5 |
| Augmentation | Lật bàn + đổi màu (colour-mirror) |
| Chia tập | 191,650 train / 10,157 val thế cờ |
| Seed | 42 |

### 3.1.3. Kỹ thuật tối ưu hoá
1. **Chia tập theo ván** để tránh rò rỉ dữ liệu.
2. **Augmentation đối xứng**: bàn cờ có tính đối xứng dưới phép "lật ngang + đổi màu" → nhân đôi hiệu dụng dữ liệu, giúp mạng bất biến màu.
3. **Masking nước hợp lệ** ở lúc suy luận: đặt logits nước sai = `-inf` trước softmax.
4. **Gradient clipping** + **Cosine LR** để hội tụ ổn định.
5. **Early stopping** (patience = 3) và lưu checkpoint tốt nhất.

### 3.1.4. Thời gian huấn luyện
Trên CPU: **~4.5 phút/epoch**, tổng **~36 phút** cho 8 epoch. Checkpoint `best.pt` lưu epoch tốt nhất.

## 3.2. Kết quả huấn luyện theo epoch

| Epoch | Train loss | Train top-1 | Val loss | **Val top-1** | Val top-3 | Val MAE |
|:-----:|:----------:|:-----------:|:--------:|:-------------:|:---------:|:-------:|
| 1 | 5.783 | 10.9% | 4.825 | 16.7% | 31.4% | 0.903 |
| 2 | 4.261 | 19.5% | 4.136 | 19.6% | 36.9% | 0.878 |
| 3 | 3.748 | 23.1% | 3.876 | 21.6% | 40.4% | 0.849 |
| 4 | 3.461 | 25.9% | 3.704 | 22.7% | 42.5% | 0.856 |
| 5 | 3.251 | 28.6% | 3.592 | 24.0% | 44.3% | 0.844 |
| 6 | 3.075 | 31.1% | 3.517 | 24.8% | 45.6% | 0.823 |
| 7 | 2.930 | 33.5% | 3.447 | 25.8% | 46.9% | 0.824 |
| **8** | **2.835** | **35.2%** | **3.418** | **26.2%** | **47.2%** | **0.810** |

**Nhận xét (Baseline CPU — 3.000 ván, 64×6, 8 epochs)**
- Cả train và val đều giảm đều đặn → mô hình học ổn định, đạt **Val top-1 = 26.2%**, **Val top-3 = 47.2%**, **Val loss = 3.418**, **Value MAE = 0.810**.

### 3.2.2. Kết quả huấn luyện bản nâng cấp hiện hành (Colab Tesla T4 GPU — 30.000 ván, `128×8`, AMP FP16)

Để nâng cao chất lượng suy luận cho MCTS, mô hình được mở rộng lên **`128` kênh × `8` ResidualBlock (`2,913,927` tham số)**, lọc **`30,000` ván Elo ≥ 1600** (~2 triệu thế cờ), `batch_size = 512`, `value_loss_weight = 1.0`, `amp = true` trên Google Colab T4 GPU (`train_colab.ipynb`):

| Epoch | Train loss | Train top-1 | Val loss | Val policy | Val value | **Val top-1** | **Val top-3** | Val MAE |
|:-----:|:----------:|:-----------:|:--------:|:----------:|:---------:|:-------------:|:-------------:|:-------:|
| 1 | 4.208 | 24.3% | 3.558 | 2.719 | 0.839 | 30.6% | 53.2% | 0.836 |
| 2 | 3.364 | 32.7% | 3.329 | 2.482 | 0.847 | 34.0% | 58.3% | 0.835 |
| 3 | 3.180 | 35.5% | 3.168 | 2.368 | 0.800 | 36.1% | 61.1% | 0.816 |
| **4** | **3.063** | **37.3%** | **3.104** | **2.285** | **0.820** | **37.5%** | **62.9%** | **0.813** |

**Nhận xét bước nhảy vọt (Bản GPU 30k ván vs Baseline CPU 3k ván):**
- **`Val top-1`** nhảy từ **26.2% → 37.5%** (+11.3 điểm %); **`Val top-3`** nhảy từ **47.2% → 62.9%** (+15.7 điểm %).
- **`Val policy loss`** giảm mạnh từ **2.999 → 2.285** (perplexity giảm từ ~20.1 xuống chỉ còn **~9.8** nước!).
- Chênh lệch giữa Train (`37.3%`) và Validation (`37.5%`) gần như bằng 0 → mô hình tổng quát hoá cực tốt, không bị overfitting.

## 3.3. Đánh giá mô hình

### 3.3.1. Độ chính xác dự đoán nước đi (Move Prediction Accuracy)
- Bản hiện hành (`checkpoints/best.pt`, Colab Epoch 4): **Val Top-1 = 37.5%**, **Val Top-3 = 62.9%**.
- So với đoán ngẫu nhiên trên 4096 lớp (~0.024%) → cao hơn gấp **~1.540 lần**; so với chọn ngẫu nhiên nước hợp lệ (~3.3%) → cao hơn gấp **~11.4 lần**.

### 3.3.2. Kiểm chứng định tính trên thế cờ xuất phát
Cho thế cờ ban đầu, mô hình hiện hành (`2.91M` tham số) dự đoán:

| Hạng | Nước | Xác suất |
|:----:|------|:--------:|
| 1 | `e4` | **58.6%** |
| 2 | `d4` | **19.2%** |
| 3 | `e3` | 6.3% |
| 4 | `g3` | 3.2% |
| 5 | `c4` | 2.7% |

Phân bố `e4` (58.6%) khớp sát với thực tế dữ liệu Lichess (`58.0%`).

### 3.3.3. Đánh giá Value & Kiểm chứng lợi thế quân
- MAE trên tập validation đạt **0.813** (bản GPU 4 epoch) và **0.810** (bản CPU 8 epoch).
- Kiểm chứng chiều ưu thế lực lượng trên `best.pt` hiện hành: Trắng hơn 1 Hậu (`+0.116`) > Thế xuất phát (`+0.050`) > Trắng kém 1 Hậu (`-0.007`) — đúng chiều ưu thế, dù biên độ còn hẹp do đặc thù nhiễu của nhãn kết quả cuối ván.

### 3.3.4. Thuật toán suy luận thuần Policy–Value & Đấu đối kháng
Hệ thống triển khai **3 chế độ suy luận thuần Deep Learning** (tuyệt đối **không dùng Minimax, không Alpha–Beta, không bảng điểm quân thủ công**):
1. **Policy-only (`--lookahead 0`)**: 1 lượt forward trực tiếp từ Policy Head.
2. **Smart Lookahead 1-ply (`--lookahead 1`)**: bắt ngay chiếu hết 1 nước (`Rd8#`), tránh nước để đối thủ chiếu hết ngược, và kết hợp Policy + Value Head sau 1 nước đi. Benchmark 10 ván vs Random Bot đạt **`10/10 thắng (100.0%)`**.
3. **MCTS — PUCT (`--mcts 64`, `src/chess_ai/evaluation/mcts.py`)**: Tìm kiếm cây Monte Carlo thuần Policy–Value (Selection theo PUCT, Expansion & Evaluation bằng Policy/Value Head, Backpropagation đảo dấu từng tầng) suy luận sâu 2–4 ply, giải chuẩn các đòn chiếu hết 2 nước bắt buộc (`Rd8+ Rxd8 Rxd8#`). Benchmark 5 ván vs Random (`--mcts 48`) đạt **`5/5 thắng (100.0%)`**.

```powershell
# Đấu với đối thủ ngẫu nhiên bằng Smart Lookahead 1-ply hoặc MCTS PUCT
python scripts/play.py --checkpoint checkpoints/best.pt --vs random --games 10 --lookahead 1
python scripts/play.py --checkpoint checkpoints/best.pt --vs random --games 10 --mcts 64

# Đấu với Stockfish (giới hạn sức mạnh ~1320 Elo)
python scripts/play.py --checkpoint checkpoints/best.pt --vs stockfish `
  --stockfish "C:\engines\stockfish\stockfish.exe" --games 10 --stockfish-elo 1320 --mcts 64
```

Kết quả được tổng hợp theo điểm chuẩn cờ vua (thắng = 1, hoà = 0.5) và ghi ra JSON.

### 3.3.5. Trực quan hoá
- Biểu đồ loss/top-1 theo epoch lưu tại `outputs/loss_curve.png`.
- Tab **Train** trong web UI hiển thị biểu đồ trực tiếp (Recharts) trong lúc huấn luyện.

## 3.4. Hạn chế
1. **Promotion** chưa mã hoá riêng (4 nước phong cấp cùng ô → 1 lớp, mặc định phong Hậu) và đầu vào 15 kênh chưa mã hoá quyền nhập thành / *en passant*.
2. **Nhãn Value học từ kết quả cuối ván** vẫn còn nhiễu (`MAE ≈ 0.81`) nên biên độ đánh giá chênh lệch quân chưa thật sắc bén.
3. Mô hình học có giám sát từ ván đấu con người → trần sức mạnh bị giới hạn bởi chất lượng dữ liệu Lichess (chưa có Self-Play Reinforcement Learning).

## 3.5. Kết luận chương 3
Việc nâng quy mô lên **30.000 ván** và mạng **`128×8` (~2.91M tham số)** trên Colab GPU T4 đã nâng **`Val Top-1`** lên **37.5%** và **`Val Top-3`** lên **62.9%**. Kết hợp cùng **Smart Lookahead 1-ply** và **MCTS (PUCT) thuần Policy–Value**, hệ thống đạt tỉ lệ thắng **100%** trước Random Bot và đủ vững chắc để triển khai ứng dụng hoàn chỉnh ở chương 4.

---

# CHƯƠNG 4: TRIỂN KHAI, ỨNG DỤNG VÀ KẾT LUẬN

## 4.1. Kiến trúc hệ thống

```
┌─────────────────────────────┐        HTTP /api/*        ┌──────────────────────────────┐
│   React + TypeScript UI     │  ───────────────────────► │   FastAPI backend (:8001)    │
│   (Vite, Tailwind CSS 4)    │  ◄─────────────────────── │   src/chess_ai/api/          │
│                             │                           │                              │
│  Play · Analyze · History · │                           │  ModelService (Policy /      │
│  Train · Model              │                           │   1-ply / MCTS PUCT)         │
└─────────────────────────────┘                           │  GameHistoryStore (JSON)     │
                                                          │  TrainingManager (job nền)   │
                                                          └───────────────┬──────────────┘
                                                                          │ PyTorch
                                                          ┌───────────────▼──────────────┐
                                                          │  ChessPolicyValueNet (128×8) │
                                                          │  checkpoints/best.pt (2.91M) │
                                                          └──────────────────────────────┘
```

## 4.2. Backend — FastAPI

Các endpoint chính:

| Method | Endpoint | Chức năng |
|--------|----------|-----------|
| GET | `/api/health` | Kiểm tra trạng thái |
| GET | `/api/model` | Thông tin model (đã nạp, tham số, device, metrics) |
| GET | `/api/checkpoints` | Danh sách checkpoint + epoch/val loss |
| POST | `/api/model/load` | Nạp một checkpoint |
| POST | `/api/model/reload` | Nạp nóng lại `best.pt` |
| POST | `/api/analyze` | Trả về value + top-k nước đi (san, uci, prob) |
| POST | `/api/move` | Trả về nước đi cho AI (`temperature`, `last_move`, `lookahead`, `mcts_simulations`) |
| GET / POST / DELETE | `/api/games` | Lưu, liệt kê và xoá lịch sử các ván đấu (`outputs/games_history.json`) |
| POST | `/api/train` | Bắt đầu huấn luyện nền |
| GET | `/api/train/status` | Tiến độ huấn luyện (epoch, metrics, history) |
| POST | `/api/train/stop` | Dừng huấn luyện |
| GET | `/api/history` | Lịch sử huấn luyện |

Ví dụ gọi API:
```bash
curl -X POST http://127.0.0.1:8001/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"fen":"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1","top_k":5}'
```

Giao diện tài liệu tự sinh tại `http://127.0.0.1:8001/docs`.

## 4.3. Frontend — React + TypeScript + Tailwind

Năm màn hình:

| Màn hình | Chức năng |
|----------|-----------|
| **Play** | Đấu với model trên bàn cờ (kéo–thả), chọn Trắng/Đen, thanh đánh giá (eval bar), slider "độ sáng tạo" (`temperature`), bộ chọn **Search mode (`Policy` · `1-ply` · `MCTS` + slider simulations)**, tự lưu ván hoặc bấm **Save** / **Resign** |
| **Analyze** | Nhập FEN hoặc đi thử; hiển thị top-k nước đi + xác suất, value, mũi tên nước tốt nhất |
| **History** | Danh sách các ván đã đấu, thống kê Thắng/Hoà/Thua, lọc kết quả, **bàn cờ phát lại từng nước** (Auto-play + phím `←/→`), Copy PGN và nút **Analyze position** nhảy thẳng sang tab Analyze |
| **Train** | Cấu hình và chạy huấn luyện trên web; theo dõi tiến độ + biểu đồ loss/top-1 trực tiếp |
| **Model** | Thông tin checkpoint/kiến trúc/dataset; nạp nóng checkpoint khác |

Thư viện chính: `react-chessboard` (bàn cờ), `chess.js` (luật + trạng thái ván), `recharts` (biểu đồ), `lucide-react` (icon).

## 4.4. Hướng dẫn chạy

```powershell
# 1. Cài phụ thuộc
python -m pip install -r requirements.txt
cd web; npm install; cd ..

# 2. Kiểm thử
python -m pytest -q                       # 29 test

# 3. Huấn luyện (CPU hoặc dùng train_colab.ipynb trên GPU T4)
python scripts/train.py --config configs/lichess.yaml

# 4. Triển khai 1 cổng duy nhất
cd web; npm run build; cd ..
python scripts/serve.py                   # mở http://127.0.0.1:8001
```

Chạy thử dòng lệnh:
```powershell
python scripts/predict.py --checkpoint checkpoints/best.pt --top-k 5
python scripts/play.py --checkpoint checkpoints/best.pt --vs random --games 10 --mcts 64
```

## 4.5. Kiểm thử và chất lượng
- **29/29 test pass** bằng `pytest`, bao gồm: biểu diễn bàn cờ 15 kênh, mã hoá/giải mã nước đi, mask hợp lệ, đối xứng mirror, forward của mạng, **Smart Lookahead 1-ply** (giải `Rd8#`, tránh tự sát), **MCTS PUCT** (giải chiếu hết 1 nước và 2 nước bắt buộc `Rd8+ Rxd8 Rxd8#`), pipeline dataset chống rò rỉ, và toàn bộ endpoint API (kể cả `/api/games` CRUD).
- Frontend: `tsc --noEmit` và `npm run build` đều sạch không lỗi.

## 4.6. Kết quả đạt được
1. Pipeline dữ liệu hoàn chỉnh: Lichess PGN → tensor 15 kênh, nhãn Policy/Value, chia tập theo ván chống Data Leakage.
2. Mạng Policy–Value mở rộng lên `128×8` (**2.913.927 tham số**) huấn luyện trên Colab T4 GPU (30.000 ván, 4 epochs): **`Val Top-1 = 37.5%`**, **`Val Top-3 = 62.9%`**, **`Val Loss = 3.104`**, **`Value MAE = 0.813`**.
3. Tích hợp trọn vẹn **Smart Lookahead 1-ply** và **MCTS (PUCT) thuần Policy–Value** (không dùng Minimax, Alpha–Beta hay bảng điểm quân), thắng **100%** trước Random Bot.
4. Ứng dụng web 5 phân hệ (**Play / Analyze / History + Replay / Train / Model**) kèm kiểm thử 29/29 pass và notebook GPU Colab/Kaggle.

## 4.7. Hạn chế
- Nhãn Value học từ kết quả cuối ván vẫn còn nhiễu (`MAE ≈ 0.81`), chưa dùng nhãn Value chất lượng cao từ engine distillation.
- Chưa mã hoá riêng phong cấp dưới Hậu và các kênh quyền nhập thành / *en passant* / lịch sử nhiều nước.
- MCTS chạy trên CPU giới hạn ở ~64–160 mô phỏng mỗi nước để giữ độ trễ tương tác mượt mà.

## 4.8. Hướng phát triển
1. **Reinforcement Learning (Self-Play)** kết hợp trực tiếp với MCTS (PUCT) đã cài đặt để vượt trần dữ liệu con người.
2. **Dataset giá trị chất lượng cao** (`Chess-Alpha-700K` / Lichess `[%eval]`) để Value Head phân biệt sắc bén lợi thế chiến thuật.
3. **Mở rộng biểu diễn bàn cờ & nước đi**: bổ sung kênh nhập thành, *en passant*, lịch sử 8 nước và không gian 4.672 lớp chuẩn AlphaZero.
4. **Tối ưu tốc độ MCTS**: batching nhiều lá MCTS (Virtual Loss) trên GPU và biên dịch ONNX/TorchScript.
5. **Đóng gói triển khai**: Docker và tích hợp đối kháng Stockfish ngay trong UI.

## 4.9. Kết luận
Đồ án đã hoàn thành trọn vẹn chu trình 4 giai đoạn từ chuẩn bị dữ liệu, thiết kế mô hình ResNet Policy–Value, huấn luyện mở rộng trên GPU T4 đạt **37.5% Top-1 / 62.9% Top-3**, đến tích hợp tìm kiếm **MCTS (PUCT)** thuần Deep Learning và triển khai ứng dụng web 5 phân hệ (**Play, Analyze, History, Train, Model**). Đây là hệ thống hoàn chỉnh, sẵn sàng mở rộng lên tự đấu Reinforcement Learning theo chuẩn AlphaZero.

---

## PHỤ LỤC A — Bảng thuật ngữ

| Thuật ngữ | Ý nghĩa |
|-----------|---------|
| Policy | Phân phối xác suất trên các nước đi |
| Value | Giá trị thế cờ trong `[-1, 1]` theo bên đang đi |
| FEN | Chuỗi mô tả thế cờ |
| PGN | Định dạng file ván đấu |
| Ply | Một nước đi của một bên (2 ply = 1 nước đủ) |
| Masking | Loại nước đi không hợp lệ khỏi đầu ra Policy |
| Augmentation | Tăng cường dữ liệu (lật bàn + đổi màu) |
| Top-k accuracy | Tỉ lệ nước đi đúng nằm trong k nước dự đoán cao nhất |

## PHỤ LỤC B — Các lệnh thường dùng

```powershell
# Dữ liệu
python scripts/download_data.py --url "<lichess-url>" --dest data/raw/lichess.pgn.zst
python scripts/make_sample_data.py --games 50

# Huấn luyện & đánh giá
python scripts/train.py --config configs/lichess.yaml
python scripts/evaluate.py --checkpoint checkpoints/best.pt --split val
python scripts/predict.py --checkpoint checkpoints/best.pt --fen "<FEN>" --top-k 5
python scripts/plot_history.py --history outputs/history.json

# Chơi
python scripts/play.py --checkpoint checkpoints/best.pt --vs random --games 10 --lookahead 1
python scripts/play.py --checkpoint checkpoints/best.pt --vs random --games 10 --mcts 64
python scripts/play.py --checkpoint checkpoints/best.pt --vs stockfish --stockfish <path> --stockfish-elo 1320 --mcts 64

# Web
python scripts/serve.py                 # backend + UI (http://127.0.0.1:8001)
cd web; npm run dev                     # dev server (http://localhost:5173)
```

## PHỤ LỤC C — Bảng điều khiển (dashboard) chỉ số then chốt

| Chỉ số | Baseline (CPU · 3k ván · 8 ep) | Hiện hành (Colab T4 · 30k ván · 4 ep) |
|--------|-------------------------------|---------------------------------------|
| Số ván huấn luyện | 3,000 (Elo ≥ 1500) | **30,000** (Elo ≥ 1600) |
| Kiến trúc & tham số | `64×6` (`985,479`) | **`128×8` (`2,913,927`)** |
| Val top-1 | 26.2% | **37.5%** |
| Val top-3 | 47.2% | **62.9%** |
| Val loss (Policy / Value) | 3.418 (`2.999 / 0.839`) | **3.104 (`2.285 / 0.820`)** |
| Value MAE | 0.810 | **0.813** |
| Suy luận nâng cao | Policy-only | **Smart Lookahead 1-ply & MCTS (PUCT)** |
| Đối kháng vs Random | — | **100% (10/10 1-ply · 5/5 MCTS)** |
| Kiểm thử | 21/21 pass | **29/29 pass** |
