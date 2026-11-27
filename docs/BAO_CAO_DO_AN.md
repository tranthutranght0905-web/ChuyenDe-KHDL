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
1. Xây dựng pipeline dữ liệu: PGN → tensor, mã hoá bàn cờ và nước đi.
2. Thiết kế mạng CNN dư (ResNet) với hai đầu ra Policy (4096 nước) và Value (scalar).
3. Huấn luyện, tối ưu và đánh giá độ chính xác dự đoán nước đi.
4. Triển khai thành ứng dụng web (REST API + giao diện React) để chơi và phân tích.

**Phạm vi**
- Dữ liệu: dump chuẩn của Lichess (tháng 2013-01), đã lọc Elo ≥ 1500.
- Học có giám sát thuần (chưa dùng reinforcement learning / MCTS).
- Phần cứng thực nghiệm: **CPU** (không GPU).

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
│   ├── evaluation/predict.py · play.py · plots.py
│   ├── api/       app.py · service.py · training_manager.py · schemas.py
│   └── utils/     seed.py · logging_utils.py
├── scripts/       train · evaluate · predict · play · download_data · serve …
├── web/           React + TypeScript + Tailwind UI
└── tests/         pytest (21 test)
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

| Siêu tham số | Giá trị |
|--------------|---------|
| `in_channels` | 15 |
| `channels` (độ rộng) | 64 |
| `num_res_blocks` (độ sâu) | 6 |
| `policy_size` | 4096 |
| `dropout` | 0.0 |
| **Tổng tham số** | **985,479** (~1.0 M) |

## 2.3. Kết luận chương 2
Dữ liệu có cấu trúc rõ ràng, tín hiệu mạnh ở khai cuộc (`e4`/`d4`). Mạng ResNet nhỏ gọn (~1M tham số) với hai đầu ra Policy/Value được chọn, phù hợp để huấn luyện trên CPU và dễ mở rộng.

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

**Nhận xét**
- Cả train và val đều giảm đều đặn → mô hình học ổn định, chưa overfit nghiêm trọng.
- Val top-1 tăng từ **16.7% → 26.2%**; top-3 đạt **47.2%** (gần một nửa trường hợp nước đi thật nằm trong 3 dự đoán đầu).
- Khoảng cách train (35.2%) và val (26.2%) cho thấy còn dư địa regularization/thêm dữ liệu.

## 3.3. Đánh giá mô hình

### 3.3.1. Độ chính xác dự đoán nước đi (Move Prediction Accuracy)
- **Top-1 = 26.2%**, **Top-3 = 47.2%** (trên tập validation 10,157 thế cờ).
- So với đoán ngẫu nhiên (top-1 ~0.02% trên 4096 lớp) → mô hình **học được chuẩn mực cờ vua**.

### 3.3.2. Kiểm chứng định tính trên thế cờ xuất phát
Cho thế cờ ban đầu, mô hình dự đoán:

| Hạng | Nước | Xác suất |
|:----:|------|:--------:|
| 1 | `e4` | **57.8%** |
| 2 | `d4` | **27.8%** |
| 3 | `e3` | 3.5% |
| 4 | `c4` | 2.8% |
| 5 | `Nf3` | 2.6% |

So sánh với phân bố thực tế trong dữ liệu (`e4` 58.0%, `d4` 26.3%): **gần như trùng khớp** → mô hình đã nắm đúng phân bố khai cuộc phổ biến của con người.

### 3.3.3. Đánh giá Value
- MAE trên tập validation giảm dần và đạt **0.810** ở epoch 8 (thang `[-1,1]`).
- Value dự đoán cho thế cờ xuất phát ≈ `+0.09` (nhích nhẹ về Trắng) — hợp lý với lợi thế đi trước.

### 3.3.4. Đấu với đối thủ
Dự án cung cấp sẵn hai chế độ đấu (không tính Elo tuyệt đối vì trò chơi tham lam greedy):

```powershell
# Đấu với đối thủ ngẫu nhiên
python scripts/play.py --checkpoint checkpoints/best.pt --vs random --games 20

# Đấu với Stockfish (giới hạn sức mạnh ~1320 Elo)
python scripts/play.py --checkpoint checkpoints/best.pt --vs stockfish `
  --stockfish "C:\engines\stockfish\stockfish.exe" --games 10 --stockfish-elo 1320
```

Kết quả được tổng hợp theo điểm chuẩn cờ vua (thắng = 1, hoà = 0.5) và ghi ra JSON.

### 3.3.5. Trực quan hoá
- Biểu đồ loss/top-1 theo epoch lưu tại `outputs/loss_curve.png`.
- Tab **Train** trong web UI hiển thị biểu đồ trực tiếp (Recharts) trong lúc huấn luyện.

## 3.4. Hạn chế
1. **Promotion** chưa mã hoá riêng (4 nước phong cấp cùng ô → 1 lớp).
2. Mô hình chỉ **học con người** → trần sức mạnh bị giới hạn bởi dữ liệu.
3. Chưa dùng **MCTS** lúc suy luận → nước đi "tham lam" dễ mắc lỗi chiến thuật.
4. Chỉ ~1M tham số, ~200k thế cờ → chưa đạt 40–50% top-1 như các mô hình lớn hơn.

## 3.5. Kết luận chương 3
Mạng Policy–Value hội tụ ổn định, đạt **top-1 26.2% / top-3 47.2%** và dự đoán khai cuộc trùng khớp phân bố thực tế. Kết quả đủ tốt để đưa vào triển khai ứng dụng ở chương 4.

---

# CHƯƠNG 4: TRIỂN KHAI, ỨNG DỤNG VÀ KẾT LUẬN

## 4.1. Kiến trúc hệ thống

```
┌─────────────────────────────┐        HTTP /api/*        ┌──────────────────────────────┐
│   React + TypeScript UI     │  ───────────────────────► │   FastAPI backend            │
│   (Vite, Tailwind CSS 4)    │  ◄─────────────────────── │   src/chess_ai/api/          │
│                             │                           │                              │
│  Play · Analyze · Train ·   │                           │  ModelService (nạp model,    │
│  Model                      │                           │   suy luận, mask)            │
└─────────────────────────────┘                           │  TrainingManager (job nền)   │
                                                          └───────────────┬──────────────┘
                                                                          │ PyTorch
                                                          ┌───────────────▼──────────────┐
                                                          │  ChessPolicyValueNet          │
                                                          │  checkpoints/best.pt          │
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
| POST | `/api/analyze` | Trả về value + top-k nước đi (san, uci, prob) |
| POST | `/api/move` | Trả về nước đi cho AI (kèm temperature) |
| POST | `/api/train` | Bắt đầu huấn luyện nền |
| GET | `/api/train/status` | Tiến độ huấn luyện (epoch, metrics, history) |
| POST | `/api/train/stop` | Dừng huấn luyện |
| GET | `/api/history` | Lịch sử huấn luyện |

Ví dụ gọi API:
```bash
curl -X POST http://127.0.0.1:8000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"fen":"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1","top_k":5}'
```

Giao diện tài liệu tự sinh tại `http://127.0.0.1:8000/docs`.

## 4.3. Frontend — React + TypeScript + Tailwind

Bốn màn hình:

| Màn hình | Chức năng |
|----------|-----------|
| **Play** | Đấu với model trên bàn cờ (kéo–thả), chọn Trắng/Đen, thanh đánh giá (eval bar), slider "độ sáng tạo" (temperature), undo/resign |
| **Analyze** | Nhập FEN hoặc đi thử; hiển thị top-k nước đi + xác suất, value, mũi tên nước tốt nhất |
| **Train** | Cấu hình và chạy huấn luyện trên web; theo dõi tiến độ + biểu đồ loss/top-1 trực tiếp |
| **Model** | Thông tin checkpoint/kiến trúc/dataset; nạp checkpoint khác |

Thư viện chính: `react-chessboard` (bàn cờ), `chess.js` (luật + trạng thái ván), `recharts` (biểu đồ), `lucide-react` (icon).

## 4.4. Hướng dẫn chạy

```powershell
# 1. Cài phụ thuộc
python -m pip install -r requirements.txt
cd web; npm install; cd ..

# 2. Kiểm thử
python -m pytest -q                       # 21 test

# 3. Huấn luyện (dữ liệu Lichess)
python scripts/train.py --config configs/lichess.yaml

# 4. Triển khai 1 cổng duy nhất
cd web; npm run build; cd ..
python scripts/serve.py                   # mở http://127.0.0.1:8000
```

Chạy thử dòng lệnh:
```powershell
python scripts/predict.py --checkpoint checkpoints/best.pt --top-k 5
python scripts/evaluate.py --checkpoint checkpoints/best.pt
```

## 4.5. Kiểm thử và chất lượng
- **21/21 test pass** bằng `pytest`, bao gồm: biểu diễn bàn cờ, mã hoá/giải mã nước đi, mask hợp lệ, đối xứng mirror, forward của mạng, pipeline dataset (chống rò rỉ), và các endpoint API.
- Frontend: `npm run typecheck` và `npm run build` đều thành công.

## 4.6. Kết quả đạt được
1. Pipeline dữ liệu hoàn chỉnh: Lichess PGN → tensor 15 kênh, nhãn Policy/Value.
2. Mạng Policy–Value (~1M tham số) huấn luyện thành công: **val top-1 26.2%**, **top-3 47.2%**, Value MAE 0.810.
3. Ứng dụng web đầy đủ: chơi, phân tích, huấn luyện, quản lý model — chạy được trên CPU.
4. Tài liệu, kiểm thử và công cụ dòng lệnh (train/evaluate/predict/play/download/serve) đầy đủ.

## 4.7. Hạn chế
- Chưa dùng MCTS nên sức mạnh thực tế còn thấp (chơi tham lam).
- Chưa mã hoá phong cấp riêng; chưa dùng nhãn Value của Stockfish.
- Quy mô dữ liệu và mô hình còn nhỏ so với AlphaZero/LCZero.

## 4.8. Hướng phát triển
1. **MCTS**: dùng Policy/Value làm prior để tăng sức mạnh khi suy luận.
2. **Reinforcement Learning (self-play)**: vượt giới hạn dữ liệu con người.
3. **Mã hoá nước đi 4672 lớp** kiểu AlphaZero (gồm phong cấp/quân bắt).
4. **Dataset giá trị chất lượng cao** (`Chess-Alpha-700K`) để Value học tốt hơn.
5. **Mở rộng mạng**: thêm residual blocks/kênh, hoặc thử GNN/Transformer.
6. **Đóng gói**: Docker, và nút "Đấu với Stockfish" ngay trong UI.

## 4.9. Kết luận
Đồ án đã hoàn thành trọn vẹn chu trình 4 giai đoạn: chuẩn bị dữ liệu → khám phá và thiết kế mô hình → huấn luyện/tối ưu/đánh giá → triển khai ứng dụng. Mô hình Policy–Value học từ dữ liệu con người đạt độ chính xác hợp lý và được đưa vào một ứng dụng web hoàn chỉnh, có khả năng chơi cờ, phân tích thế cờ và huấn luyện trực tiếp. Đây là nền tảng vững chắc để mở rộng lên AlphaZero (MCTS + self-play) trong các bước tiếp theo.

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
python scripts/play.py --checkpoint checkpoints/best.pt --vs random --games 20
python scripts/play.py --checkpoint checkpoints/best.pt --vs stockfish --stockfish <path> --stockfish-elo 1320

# Web
python scripts/serve.py                 # backend + UI (http://127.0.0.1:8000)
cd web; npm run dev                     # dev server (http://127.0.0.1:5173)
```

## PHỤ LỤC C — Bảng điều khiển (dashboard) chỉ số then chốt

| Chỉ số | Giá trị cuối |
|--------|--------------|
| Số ván huấn luyện | 3,000 |
| Số thế cờ | 201,807 (191,650 train / 10,157 val) |
| Tham số mô hình | 985,479 |
| Val top-1 | 26.2% |
| Val top-3 | 47.2% |
| Val loss | 3.418 |
| Value MAE | 0.810 |
| Thời gian huấn luyện | ~36 phút (CPU) |
| Kiểm thử | 21/21 pass |
