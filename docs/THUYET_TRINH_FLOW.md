# THUYẾT TRÌNH: LUỒNG HOẠT ĐỘNG CỦA DỰ ÁN DEEP LEARNING CỜ VUA

> **Mục đích tài liệu:** giải thích từ A→Z cho người mới: dữ liệu lấy từ đâu, xử lý bằng gì, sau xử lý trông như thế nào, dùng mô hình nào để train/test, các thông số được tính bằng công thức gì, và đánh giá mô hình ra sao.
>
> **Số liệu trong tài liệu** phản ánh **các mốc thực nghiệm thật** của dự án:
> - **Mốc Baseline (CPU):** `3.000` ván Lichess 2013-01 (`Elo ≥ 1500`), ResNet `64×6` (`985.479` tham số), 8 epochs → `Val Top-1 = 26,23%`, `Val Top-3 = 47,18%`, `Val Loss = 3,418`.
> - **Mốc Trung gian (`fast_strong` / `max_power`):** `30.000` ván (`128×8` → `37,52%` Top-1) và `100.000` ván (`128×10` → `43,46%` Top-1).
> - **Mốc Chính thức hiện hành — `grandmaster` (Colab Pro L4 GPU — `checkpoints/best.pt`):** **`150.000` ván Lichess 2015-01 (`Elo ≥ 2000`, ~10,4 triệu thế cờ)**, **SE-ResNet `192×12` (`8.702.119` tham số, `use_se=True`)**, AMP FP16, `value_loss_weight = 1.0`, 10 epochs → **`Val Top-1 = 47,97%`**, **`Val Top-3 = 75,99%`**, **`Val Loss = 2,467`**, **`Value MAE = 0,793`**.
> - **Suy luận & Web hiện tại:** **Batched MCTS nâng cao** (**ONNX Runtime CPU 1,57×**, Fast-mode `4×10` đạt **8 ply trong ~136 ms**, **Background Pondering**, **Syzygy Endgame Tablebase ≤ 7 quân**, FPU, Mate Solver, Tree Reuse, Smart Opening Variety) thuần Policy–Value, **AlphaZero Self-Play RL + Arena Gating**, **Learn from Wins (`lr=1e-5`)**, **Lichess Bot (`scripts/lichess_bot.py`)**, giao diện **5 màn hình** chạy tại `http://127.0.0.1:8001` (hỗ trợ chia sẻ LAN Wi-Fi), đạt **43/43 pytest passed**.

---

## 0. TÓM TẮT TRONG 60 GIÂY

Dự án làm một mạng nơ-ron học cách chơi cờ vua từ **các ván cờ của con người**:

1. Tải bộ dữ liệu cờ thật từ Lichess (**`lichess_2015-01.pgn.zst`**, ~200 MB nén, >1,4 triệu ván), lọc chất lượng cao thủ (**150.000 ván Elo ≥ 2000** cho bản `grandmaster` trên Colab Pro L4 GPU).
2. Dùng thư viện **python-chess** đọc từng ván, từng nước đi.
3. Mỗi thế cờ trước khi đi được biến thành **một mẫu huấn luyện**:
   - Đầu vào: bàn cờ mã hoá thành tensor **15 × 8 × 8**.
   - Nhãn Policy: nước đi thật của con người, mã hoá thành số **0…4095**.
   - Nhãn Value: kết quả cuối ván theo góc nhìn bên đang đi: **+1 / 0 / −1**.
4. Chia **95% train / 5% validation theo ván (`split_by_game`)** để chống Data Leakage, bật augmentation lật bàn + đổi màu.
5. Train mạng **SE-ResNet Policy–Value** 2 đầu ra (bản hiện hành `grandmaster`: `192×12`, `use_se=True` — **8.702.119 tham số**; bản CPU nhẹ: `64×6` — **985.479 tham số**).
6. Kết quả bản hiện hành (Colab Pro L4 GPU · 150.000 ván Elo ≥ 2000 · 10 epochs): **`Val Top-1 = 47,97%`**, **`Val Top-3 = 75,99%`**, **`Value MAE = 0,793`**, **`Val Loss = 2,467`** *(vượt xa baseline CPU `26,23% / 47,18%`)*.
7. Tích hợp **Batched MCTS (PUCT + Virtual Loss + FPU + Mate Solver + Tree Reuse)** thuần Policy–Value, **AlphaZero Self-Play RL**, **Learn from Wins** và **Lichess Bot**, phục vụ qua backend FastAPI (`:8001`) và giao diện React **5 trang** (**Play, Analyze, History, Train, Model**).

### 6 con số cần nhớ (Bản hiện hành `grandmaster` vs Baseline CPU)

| Con số | Baseline CPU (`3k ván`) | Bản hiện hành `grandmaster` (`150k ván`) |
|---|---:|---:|
| **Số ván train / lọc Elo** | 3.000 (`Elo ≥ 1500`, 2013-01) | **150.000 (`Elo ≥ 2000`, 2015-01)** |
| **Kích thước đầu vào / Policy** | `15 × 8 × 8` / `4.096` lớp | `15 × 8 × 8` / `4.096` lớp |
| **Kiến trúc & tham số** | `64×6` · `985.479` | **SE-ResNet `192×12` · `8.702.119`** |
| **Val Top-1 / Val Top-3** | `26,23%` / `47,18%` | **`47,97%` / `75,99%`** |
| **Val Loss / Value MAE** | `3,418` / `0,810` | **`2,467` / `0,793`** |
| **Suy luận & Kiểm thử** | Policy-only · 21 test | **Batched MCTS + ONNX + Pondering + Syzygy · 43/43 test** |

---

## 1. BỨC TRANH TỔNG QUÁT

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. DỮ LIỆU THÔ                                                              │
│    data/raw/lichess_2015-01.pgn.zst  (~200 MB nén, >1,4 triệu ván)          │
│    Mỗi ván có header: WhiteElo, BlackElo, Result; các nước đi e4 e5 Nf3...  │
└───────────────────────────────────┬─────────────────────────────────────────┘
                                    │  python-chess
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. TIỀN XỬ LÝ — build_positions_from_pgn()                                  │
│    - đọc từng ván, lọc Elo >= 2000                                          │
│    - duyệt từng nước đi                                                     │
│    - tạo danh sách Position: (fen, last_move, move, value, game_id)         │
│    Kết quả: ~10.470.000 Position (150.000 ván)                              │
└───────────────────────────────────┬─────────────────────────────────────────┘
                                    │  split_by_game()
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 3. CHIA DỮ LIỆU THEO VÁN                                                    │
│    train: 142.500 ván / ~9.950.000 thế cờ  (95%)                            │
│    val  :   7.500 ván /   ~520.000 thế cờ  ( 5%)                            │
└───────────────────────────────────┬─────────────────────────────────────────┘
                                    │  ChessDataset + collate_fn
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 4. MÃ HOÁ THÀNH TENSOR                                                      │
│    bàn cờ  -> (15, 8, 8)                                                    │
│    nước đi -> số 0…4095                                                     │
│    kết quả -> +1 / 0 / −1                                                   │
│    batch  -> states (B,15,8,8), targets (B,), values (B,)                   │
└───────────────────────────────────┬─────────────────────────────────────────┘
                                    │  build_model()
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 5. MÔ HÌNH POLICY–VALUE (SE-ResNet chuẩn Lc0)                               │
│    SE-ResNet: stem + 12 SE-Residual blocks (192 kênh, use_se=True)          │
│    Policy head -> 4096 logits                                               │
│    Value head  -> 1 giá trị trong [−1, 1]                                   │
│    Tổng: 8.702.119 tham số                                                  │
└───────────────────────────────────┬─────────────────────────────────────────┘
                                    │  Trainer.fit()
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 6. HUẤN LUYỆN (Colab Pro L4 GPU)                                            │
│    loss = policy_loss + 1,0 × value_loss                                    │
│    Adam, lr = 0,001, cosine scheduler, batch = 512, AMP FP16, 10 epoch      │
│    Lưu best.pt / last.pt / history.json (+ AlphaZero 5B -> alphazero_best)  │
└───────────────────────────────────┬─────────────────────────────────────────┘
                                    │  evaluate_model()
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 7. ĐÁNH GIÁ                                                                 │
│    top-1, top-3, Value MAE, loss                                            │
│    Kết quả (grandmaster): 47,97% / 75,99% / 0,793 / 2,467                   │
└───────────────────────────────────┬─────────────────────────────────────────┘
                                    │  PolicyValueEngine (ONNX CPU / GPU)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 8. SUY LUẬN & GIAO DIỆN                                                     │
│    Syzygy (<= 7 quân) / Batched MCTS (Fast 4x10 + Pondering + ONNX 1.57x)   │
│    FastAPI (:8001) + React 5 trang + Lichess Bot (43/43 pytest passed)      │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. BƯỚC 1 — DỮ LIỆU ĐẦU VÀO ĐẾN TỪ ĐÂU?

### 2.1. Nguồn dữ liệu

| Thành phần | Giá trị |
|---|---|
| File | `data/raw/lichess_2015-01.pgn.zst` |
| Nguồn | Lichess database — dump chuẩn tháng 01/2015 (>1,4 triệu ván) |
| URL | `https://database.lichess.org/standard/lichess_db_standard_rated_2015-01.pgn.zst` |
| Dung lượng nén | khoảng **~200 MB** |
| Định dạng | PGN nén bằng Zstandard (`.zst`) |
| Số ván dùng | **150.000 ván** (lọc cao thủ **Elo ≥ 2000**) |
| Số thế cờ | **~10.470.000** |

Lệnh tải dữ liệu:

```bash
python scripts/download_data.py \
  --url "https://database.lichess.org/standard/lichess_db_standard_rated_2015-01.pgn.zst" \
  --dest data/raw/lichess_2015-01.pgn.zst
```

> File `.zst` cần gói `zstandard`. Code `_open_text()` trong `data/dataset.py` tự nhận biết `.gz`, `.bz2`, `.zst` và mở đúng cách.

### 2.2. Một ván PGN trông như thế nào?

```text
[Event "Rated Blitz game"]
[Site "https://lichess.org/xxxx"]
[White "PlayerA"]
[Black "PlayerB"]
[Result "1-0"]
[WhiteElo "1800"]
[BlackElo "1750"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 ...
```

Các thông tin quan trọng:

- `WhiteElo`, `BlackElo`: dùng để lọc ván quá yếu.
- `Result`: `1-0` (Trắng thắng), `0-1` (Đen thắng), `1/2-1/2` (hoà), `*` (chưa xác định).
- Phần nước đi: chuỗi SAN (`e4`, `Nf3`, `O-O`...).

### 2.3. Vì sao chọn Lichess 2013-01?

- Là dữ liệu cờ thật của người chơi, có Elo và kết quả rõ ràng.
- Tháng 2013-01 có file nhỏ (~18 MB), tải nhanh, đủ để chạy trên CPU.
- Có thể thay bằng tháng khác hoặc bộ dữ liệu lớn hơn nếu muốn train nghiêm túc hơn.

---

## 3. BƯỚC 2 — TIỀN XỬ LÝ PGN

### 3.1. Dùng công cụ gì?

- **python-chess**: thư viện chuẩn để đọc PGN, đi nước, kiểm tra luật, lấy FEN.
- **chess.pgn.read_game()**: đọc từng ván.
- **game.mainline_moves()**: duyệt các nước đi chính (bỏ qua biến/comment).
- **board.push(move)**: đi nước để sang thế cờ kế tiếp.

### 3.2. Hàm chính

```python
# src/chess_ai/data/dataset.py
positions = build_positions_from_pgn(
    pgn_path="data/raw/lichess_2013-01.pgn.zst",
    max_games=3000,
    min_elo=1500,
)
```

### 3.3. Quy trình xử lý từng ván

```text
Đọc 1 ván PGN
   │
   ├── Lấy WhiteElo, BlackElo
   │      Nếu max(WhiteElo, BlackElo) < min_elo  -> bỏ ván
   │
   ├── Lấy Result -> đổi thành giá trị theo góc nhìn TRẮNG
   │      1-0       -> +1
   │      0-1       -> −1
   │      1/2-1/2   ->  0
   │      *         ->  0
   │
   ├── board = thế cờ ban đầu
   ├── last_move = None
   │
   └── Với từng nước đi move trong ván:
          value = result_white        nếu bên đang đi là TRẮNG
          value = −result_white       nếu bên đang đi là ĐEN

          Tạo Position(
              game_id       = số thứ tự ván,
              fen           = FEN của thế cờ TRƯỚC khi đi,
              last_move_uci = nước đi ngay trước đó,
              move_uci      = nước đi thật sắp đi,
              value         = value,
          )

          board.push(move)
          last_move = move
```

### 3.4. Một `Position` gồm những gì?

| Trường | Ý nghĩa | Ví dụ |
|---|---|---|
| `game_id` | số thứ tự ván, dùng để chia train/val theo ván | `42` |
| `fen` | thế cờ **trước** khi đi nước đó | `rnbqkbnr/... w KQkq - 0 1` |
| `last_move_uci` | nước đi ngay trước đó (để tô kênh 13/14) | `"e2e4"` hoặc `None` |
| `move_uci` | nước đi thật con người đã đi — **nhãn Policy** | `"g1f3"` |
| `value` | kết quả ván theo góc nhìn bên đang đi — **nhãn Value** | `+1.0`, `0.0`, `-1.0` |

### 3.5. Ví dụ nhãn Value

Giả sử ván có kết quả **Trắng thắng** (`1-0`), tức `result_white = +1`:

| Thế cờ | Bên đang đi | `value` | Ý nghĩa |
|---|---|---|---|
| Sau `1. e4` | Đen | `−1` | Bên đang đi (Đen) đang thua ván |
| Sau `1... e5` | Trắng | `+1` | Bên đang đi (Trắng) đang thắng ván |
| Sau `2. Nf3` | Đen | `−1` | Bên đang đi (Đen) đang thua ván |

> **Điểm quan trọng:** Value luôn được nhìn từ **bên đang đi**, không phải luôn nhìn từ Trắng. Nhờ vậy mạng không cần học thêm "đang là lượt ai" ở đầu ra Value; kênh 12 đã cho biết lượt đi.

### 3.6. Kết quả sau tiền xử lý

| Chỉ số | Giá trị |
|---|---:|
| Số ván đọc | 3.000 |
| Số thế cờ | **201.807** |
| Trung bình mỗi ván | khoảng **67,3 thế cờ** |
| Số ván bị bỏ | các ván cả hai bên dưới 1500 Elo hoặc PGN lỗi |

---

## 4. BƯỚC 3 — CHIA TRAIN / VALIDATION

### 4.1. Nguyên tắc: chia theo VÁN, không chia theo thế cờ

Nếu chia ngẫu nhiên từng thế cờ, hai thế cờ gần như giống nhau trong cùng một ván có thể rơi vào cả train và validation. Mô hình sẽ "học thuộc" thế cờ đó và điểm validation bị thổi phồng.

Vì vậy code dùng `split_by_game()`:

1. Lấy danh sách `game_id` duy nhất.
2. Xáo trộn với seed cố định (`seed = 42`).
3. Lấy `round(n_games × val_split)` ván đầu làm validation.
4. Toàn bộ Position thuộc các ván đó → validation; còn lại → train.

### 4.2. Công thức

```text
n_val_games = round(n_games × val_split)
            = round(3000 × 0,05)
            = 150 ván

n_train_games = 3000 − 150 = 2850 ván
```

### 4.3. Số liệu thực tế

| Tập | Số ván | Tỉ lệ ván | Số thế cờ | Tỉ lệ thế cờ |
|---|---:|---:|---:|---:|
| Train | 2.850 | 95% | **191.650** | 94,97% |
| Validation | 150 | 5% | **10.157** | 5,03% |
| Tổng | 3.000 | 100% | **201.807** | 100% |

### 4.4. Vì sao dùng 5% cho validation?

- Dữ liệu chỉ có 3.000 ván; lấy 5% vẫn đủ **10.157 thế cờ** để đo metrics ổn định.
- Giữ 95% cho train để mô hình học được nhiều dữ liệu nhất.
- Nếu dữ liệu lớn hơn, có thể dùng 10% hoặc tách thêm **test set** riêng.

> **Lưu ý trung thực:** dự án hiện chỉ có **train/validation**, chưa có test set độc lập. Validation được dùng để chọn `best.pt`. Nếu báo cáo theo chuẩn khoa học, nên tách thêm 5–10% ván làm test và chỉ đánh giá đúng một lần trên đó.

---

## 5. BƯỚC 4 — BIẾN BÀN CỜ THÀNH TENSOR

### 5.1. Tensor đầu vào: 15 kênh × 8 × 8

Mỗi thế cờ được biểu diễn bằng **15 mặt phẳng 8×8**:

| Kênh | Nội dung | Quy ước |
|---:|---|---|
| 0 | Tốt Trắng | có quân = 1, không có = 0 |
| 1 | Mã Trắng | |
| 2 | Tượng Trắng | |
| 3 | Xe Trắng | |
| 4 | Hậu Trắng | |
| 5 | Vua Trắng | |
| 6 | Tốt Đen | |
| 7 | Mã Đen | |
| 8 | Tượng Đen | |
| 9 | Xe Đen | |
| 10 | Hậu Đen | |
| 11 | Vua Đen | |
| 12 | Lượt đi | toàn 1 nếu Trắng đi, toàn 0 nếu Đen đi |
| 13 | Ô xuất phát của nước trước | đúng 1 ô = 1 |
| 14 | Ô đích của nước trước | đúng 1 ô = 1 |

**Hướng lưới:** hàng 0 = hạng 8 (trên cùng), hàng 7 = hạng 1 (dưới cùng); cột 0 = cột a, cột 7 = cột h. Cách này khớp với cách vẽ bàn cờ trên màn hình.

### 5.2. Ví dụ sau nước `1. e4`

- Tốt Trắng từ e2 đi e4:
  - e2 → hàng 6, cột 4.
  - e4 → hàng 4, cột 4.
- Kênh 0 (Tốt Trắng): ô `(4, 4) = 1`.
- Kênh 12 (lượt đi): toàn 0 vì giờ là lượt Đen.
- Kênh 13 (ô đi): `(6, 4) = 1`.
- Kênh 14 (ô đến): `(4, 4) = 1`.

### 5.3. Mã hoá nước đi thành số 0…4095

Công thức:

```text
move_index = from_square × 64 + to_square
```

Trong đó `from_square`, `to_square` là chỉ số ô của python-chess:

```text
a1 = 0, b1 = 1, …, h1 = 7
a2 = 8, …, h8 = 63
```

Ví dụ `e2e4`:

```text
e2 = 12
e4 = 28
move_index = 12 × 64 + 28 = 796
```

Vậy nhãn Policy của thế cờ sau `1. e4` (khi con người đi `e4`) là **796**.

### 5.4. Vì sao là 4096 mà không phải 64×64×5?

- 64 ô đi × 64 ô đến = **4096** cặp `(from, to)`.
- Phong cấp **không được mã hoá riêng**: `e7e8q`, `e7e8r`, `e7e8b`, `e7e8n` dùng chung một index.
- Khi giải mã, code mặc định phong **Hậu** (`QUEEN`).
- Đây là điểm đơn giản hoá có chủ ý: giảm số lớp từ 20.480 xuống 4.096, giúp mô hình nhẹ hơn và dễ học hơn.

### 5.5. Mask nước hợp lệ

Đầu ra Policy có 4096 lớp, nhưng tại một thế cờ chỉ vài chục nước là hợp lệ.

Khi suy luận:

```python
mask = legal_moves_mask(board)          # (4096,) True tại nước hợp lệ
logits = logits.masked_fill(~mask, -inf)
probs = softmax(logits)
```

Kết quả: xác suất của nước sai luật = **0**. Nhờ vậy mô hình không bao giờ đi nước phạm luật, kể cả khi logits thô dự đoán sai.

> Lúc **validate**, top-k được tính trên 4096 logits thô (không mask). Lúc **chơi**, mask được bật. Vì nước đi thật luôn hợp lệ, mask chỉ có thể làm hạng của nó tốt lên hoặc giữ nguyên, nên top-k lúc chơi thường **cao hơn hoặc bằng** con số validation.

---

## 6. BƯỚC 5 — DATASET & DATALOADER

### 6.1. Vì sao lưu FEN thay vì lưu tensor?

Mỗi tensor `15 × 8 × 8` kiểu `float32` tốn:

```text
15 × 8 × 8 × 4 byte = 3.840 byte ≈ 3,75 KiB
```

Với 201.807 thế cờ:

```text
201.807 × 3.840 byte ≈ 775 MB (khoảng 739 MiB)
```

Nếu lưu tất cả tensor trong RAM sẽ rất tốn. Vì vậy `Position` chỉ lưu **chuỗi FEN** (khoảng 60–90 byte), còn tensor được dựng lại trong `ChessDataset.__getitem__` khi DataLoader cần.

### 6.2. `ChessDataset.__getitem__` làm gì?

```text
1. Lấy Position thứ i
2. Dựng lại chess.Board(fen)
3. Dựng last_move từ last_move_uci (nếu có)
4. Dựng move từ move_uci
5. (Tuỳ chọn) augmentation: 50% lật bàn + đổi màu
6. state  = board_to_tensor(board, last_move)   -> (15, 8, 8)
7. target = move_to_index(move)                 -> int 0…4095
8. value  = torch.tensor(pos.value)             -> scalar
9. Trả (state, target, value)
```

### 6.3. Augmentation: lật bàn + đổi màu

Khi `augment=True`, mỗi mẫu có **50% xác suất** được biến đổi:

```text
board     -> board.mirror()       # lật bàn + đổi màu quân + đổi lượt
last_move -> mirror_move(last_move)
move      -> mirror_move(move)
```

Vì cả bàn cờ và nhãn Value đều được nhìn từ **bên đang đi**, nhãn Value **không cần đổi dấu**. Phép biến đổi này giúp tăng gấp đôi hiệu dụng dữ liệu.

### 6.4. `collate_fn` gộp batch

| Đầu ra | Shape | Dtype | Dùng cho |
|---|---|---|---|
| `states` | `(B, 15, 8, 8)` | `float32` | đầu vào model |
| `targets` | `(B,)` | `int64` | `CrossEntropyLoss` |
| `values` | `(B,)` | `float32` | `MSELoss` |

### 6.5. Batch và số bước mỗi epoch

Với `batch_size = 256`:

```text
Số batch train = ceil(191.650 / 256) = 749 batch
Số batch val   = ceil( 10.157 / 256) =  40 batch
Tổng mỗi epoch = 749 + 40 = 789 batch
8 epoch        = 789 × 8 = 6.312 batch
```

- Train loader: `shuffle=True`, có augmentation.
- Validation loader: `shuffle=False`, không augmentation.
- `drop_last=False`: giữ cả batch cuối nhỏ hơn 256.

---

## 7. BƯỚC 6 — MÔ HÌNH POLICY–VALUE

### 7.1. Kiến trúc tổng quát

```text
Input: (B, 15, 8, 8)
   │
   ▼
Stem: Conv 3×3 (15 → 64) + BatchNorm + ReLU
   │
   ▼
6 × ResidualBlock:
   Conv 3×3 (64 → 64) + BN + ReLU
   Conv 3×3 (64 → 64) + BN
   + skip connection
   ReLU
   │
   ├──────────────────────────────┐
   ▼                              ▼
POLICY HEAD                    VALUE HEAD
Conv 1×1 (64 → 2)              Conv 1×1 (64 → 1)
BN + ReLU                      BN + ReLU
Flatten 2×8×8 = 128            Flatten 1×8×8 = 64
Linear 128 → 4096              Linear 64 → 64 + ReLU
                               Linear 64 → 1 + tanh
   │                              │
   ▼                              ▼
policy_logits (B, 4096)        value (B, 1) ∈ [−1, 1]
```

### 7.2. Bảng từng tầng và số tham số

| Tầng | Output shape | Công thức tham số | Số tham số |
|---|---|---:|---:|
| Stem Conv 3×3, 15→64 | `(B, 64, 8, 8)` | `3×3×15×64` | 8.640 |
| Stem BatchNorm 64 | `(B, 64, 8, 8)` | `2×64` | 128 |
| Mỗi ResidualBlock | `(B, 64, 8, 8)` | 2 conv + 2 BN | 73.984 |
| 6 ResidualBlock | `(B, 64, 8, 8)` | `6 × 73.984` | 443.904 |
| Policy Conv 1×1, 64→2 | `(B, 2, 8, 8)` | `1×1×64×2` | 128 |
| Policy BatchNorm 2 | `(B, 2, 8, 8)` | `2×2` | 4 |
| Policy Linear 128→4096 | `(B, 4096)` | `128×4096 + 4096` | 528.384 |
| Value Conv 1×1, 64→1 | `(B, 1, 8, 8)` | `1×1×64×1` | 64 |
| Value BatchNorm 1 | `(B, 1, 8, 8)` | `2×1` | 2 |
| Value Linear 64→64 | `(B, 64)` | `64×64 + 64` | 4.160 |
| Value Linear 64→1 | `(B, 1)` | `64×1 + 1` | 65 |
| **Tổng** | | | **985.479** |

### 7.3. Công thức đếm tham số

**Conv2d** (không bias):

```text
params = kernel_h × kernel_w × C_in × C_out
```

Ví dụ conv 3×3, 64→64:

```text
3 × 3 × 64 × 64 = 36.864
```

Mỗi residual block có 2 conv như vậy + 2 BatchNorm:

```text
2 × 36.864 + 2 × (2 × 64) = 73.728 + 256 = 73.984
```

**BatchNorm2d**:

```text
params = 2 × C     # gamma và beta
```

**Linear**:

```text
params = in_features × out_features + out_features
```

Ví dụ `Linear(128, 4096)`:

```text
128 × 4096 + 4096 = 528.384
```

### 7.4. Vì sao dùng residual block?

Khối residual học "phần hiệu chỉnh" cộng thêm vào đầu vào:

```text
out = ReLU( BN(Conv(ReLU(BN(Conv(x))))) + x )
```

Skip connection giúp gradient chảy thẳng qua nhiều tầng, mạng sâu vẫn train ổn định.

### 7.5. Hai đầu ra có ý nghĩa gì?

| Đầu ra | Shape | Ý nghĩa | Loss |
|---|---|---|---|
| `policy_logits` | `(B, 4096)` | điểm thô cho từng nước đi | Cross-Entropy |
| `value` | `(B, 1)` | đánh giá thế cờ theo bên đang đi, trong `[−1, 1]` | MSE |

- Policy trả **logits**, chưa softmax. Khi cần xác suất mới softmax.
- Value kết thúc bằng `tanh` nên luôn nằm trong `(−1, 1)`.

---

## 8. BƯỚC 7 — HUẤN LUYỆN

### 8.1. Một batch chạy qua những gì?

```text
Lấy batch từ DataLoader:
    states  (B, 15, 8, 8)
    targets (B,)          # nước đi thật
    values  (B,)          # +1 / 0 / −1

1. states, targets, values -> device (CPU/GPU)

2. optimizer.zero_grad()

3. forward:
    policy_logits, value_pred = model(states)

4. tính loss:
    policy_loss = CrossEntropy(policy_logits, targets)
    value_loss  = MSE(value_pred.view(-1), values)
    loss        = policy_loss + 0.5 × value_loss

5. backward:
    loss.backward()

6. cắt gradient:
    clip_grad_norm_(model.parameters(), 1.0)

7. cập nhật:
    optimizer.step()
```

### 8.2. Công thức Policy loss

Với batch có `N` mẫu, mỗi mẫu có logits `z_i` (4096 chiều) và nhãn `a_i` (index nước đi đúng):

```text
L_policy = −(1/N) × Σ_{i=1..N} log( softmax(z_i)[a_i] )
```

Trong đó:

```text
softmax(z_i)[a_i] = exp(z_i[a_i]) / Σ_{j=1..4096} exp(z_i[j])
```

Ý nghĩa: mô hình càng gán xác suất cao cho nước đi thật, loss càng nhỏ.

### 8.3. Công thức Value loss

```text
L_value = (1/N) × Σ_{i=1..N} ( value_pred_i − value_target_i )²
```

Đây là MSE (Mean Squared Error).

### 8.4. Tổng loss

```text
L = L_policy + λ × L_value
```

Với cấu hình đã dùng:

```text
λ = value_loss_weight = 0.5
```

Vì sao λ = 0,5?

- Policy là bài toán khó hơn (4096 lớp) và là mục tiêu chính.
- Value chỉ hỗ trợ đánh giá thế cờ.
- λ = 0,5 giúp hai nhánh cùng học mà không lấn át nhau.

### 8.5. Optimizer Adam

Adam cập nhật từng tham số với learning rate riêng, dựa trên moment bậc 1 và bậc 2 của gradient:

```text
m_t = β₁ × m_{t−1} + (1 − β₁) × g_t
v_t = β₂ × v_{t−1} + (1 − β₂) × g_t²

m̂_t = m_t / (1 − β₁^t)
v̂_t = v_t / (1 − β₂^t)

θ_t = θ_{t−1} − η × m̂_t / (√v̂_t + ε)
```

Tham số dùng trong dự án:

```text
η = 0.001
weight_decay = 0.0001
β₁, β₂, ε: mặc định của PyTorch
```

### 8.6. Cosine learning rate schedule

Learning rate giảm dần theo đường cosin qua 8 epoch:

```text
η_t = η_min + 0.5 × (η_max − η_min) × (1 + cos(π × t / T))
```

Với `η_min = 0`, `η_max = 0.001`, `T = 8`:

| Epoch | LR xấp xỉ |
|---:|---:|
| 1 | 0,00096 |
| 2 | 0,00085 |
| 3 | 0,00068 |
| 4 | 0,00050 |
| 5 | 0,00032 |
| 6 | 0,00015 |
| 7 | 0,00004 |
| 8 | 0,00000 |

> LR giảm dần giúp mô hình ổn định ở cuối quá trình train, tránh nhảy qua điểm tối ưu.

### 8.7. Gradient clipping

```text
clip_grad_norm_(model.parameters(), max_norm=1.0)
```

Nếu norm của gradient vượt 1,0, gradient được co lại để tránh "nổ gradient".

### 8.8. Bảng siêu tham số thực tế

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `seed` | 42 | tái lập kết quả |
| `device` | auto | GPU nếu có, ngược lại CPU |
| `epochs` | 8 | số vòng duyệt toàn bộ train |
| `batch_size` | 256 | số mẫu mỗi batch |
| `lr` | 0,001 | learning rate ban đầu |
| `weight_decay` | 0,0001 | L2 regularization |
| `value_loss_weight` | 0,5 | λ trong tổng loss |
| `grad_clip` | 1,0 | cắt gradient theo norm |
| `lr_scheduler` | cosine | giảm LR theo cosin |
| `amp` | false | không dùng mixed precision trên CPU |
| `patience` | 3 | early stopping sau 3 epoch không cải thiện |
| `num_workers` | 0 | nạp dữ liệu trong tiến trình chính (an toàn trên Windows) |
| `augment` | true | lật bàn + đổi màu 50% |

### 8.9. Thời gian train

Trên CPU của máy đã chạy:

```text
khoảng 4,5 phút / epoch
8 epoch ≈ 36 phút
```

### 8.10. Checkpoint lưu gì?

`checkpoints/best.pt` và `last.pt` chứa:

| Thành phần | Ý nghĩa |
|---|---|
| `epoch` | epoch đã hoàn thành |
| `model_state_dict` | toàn bộ trọng số mạng |
| `optimizer_state_dict` | trạng thái Adam (để resume) |
| `best_val_loss` | val loss tốt nhất |
| `metrics` | loss/top1/top3/MAE của epoch |
| `config` | cấu hình đầy đủ để dựng lại kiến trúc |
| `history` | lịch sử mọi epoch |

Kèm file `best.pt.meta.json` nhẹ hơn (không chứa trọng số) để web UI liệt kê checkpoint nhanh.

---

## 9. BƯỚC 8 — ĐÁNH GIÁ MÔ HÌNH

### 9.1. Các metric và công thức

#### Top-1 accuracy

```text
top1 = (1/N) × Σ_{i=1..N} [ a_i ∈ Top1(z_i) ]
```

Nghĩa là: với mỗi thế cờ, lấy nước có điểm cao nhất; nếu đó đúng là nước con người đã đi thì tính là đúng.

#### Top-3 accuracy

```text
top3 = (1/N) × Σ_{i=1..N} [ a_i ∈ Top3(z_i) ]
```

Nước thật nằm trong 3 gợi ý đầu.

#### Value MAE

```text
MAE = (1/N) × Σ_{i=1..N} abs( value_pred_i − value_target_i )
```

Value nằm trong `[−1, 1]` nên MAE càng nhỏ càng tốt.

#### Loss

```text
loss = policy_loss + 0.5 × value_loss
```

### 9.2. Kết quả từng epoch

| Epoch | Train loss | Val loss | Val top-1 | Val top-3 | Val MAE |
|---:|---:|---:|---:|---:|---:|
| 1 | 5,7830 | 4,8253 | 16,68% | 31,37% | 0,9029 |
| 2 | 4,2609 | 4,1357 | 19,55% | 36,87% | 0,8778 |
| 3 | 3,7478 | 3,8755 | 21,58% | 40,44% | 0,8491 |
| 4 | 3,4614 | 3,7039 | 22,71% | 42,52% | 0,8562 |
| 5 | 3,2507 | 3,5920 | 24,02% | 44,29% | 0,8437 |
| 6 | 3,0752 | 3,5166 | 24,81% | 45,61% | 0,8230 |
| 7 | 2,9301 | 3,4471 | 25,80% | 46,85% | 0,8235 |
| 8 | 2,8350 | **3,4184** | **26,23%** | **47,18%** | **0,8101** |

- Val loss giảm đều qua 8 epoch → `best.pt` baseline là epoch 8 (`val_top1 = 26,23%`, `val_top3 = 47,18%`).

#### Kết quả bản nâng cấp chính thức hiện hành (`checkpoints/best.pt` — Colab T4 GPU · 30.000 ván Elo ≥ 1600 · ResNet `128×8` · `2.913.927` tham số · `λ = 1.0`)

| Epoch | Train loss | Val loss | Val policy | Val value | **Val top-1** | **Val top-3** | Val MAE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,2077 | 3,5581 | 2,7187 | 0,8394 | 30,61% | 53,18% | 0,8360 |
| 2 | 3,3636 | 3,3291 | 2,4822 | 0,8468 | 33,95% | 58,29% | 0,8349 |
| 3 | 3,1801 | 3,1682 | 2,3684 | 0,7999 | 36,06% | 61,09% | 0,8156 |
| **4** | **3,0626** | **3,1042** | **2,2845** | **0,8196** | **37,52%** | **62,92%** | **0,8135** |

- Với bản GPU 30.000 ván (`128×8`), **`Val Top-1`** tăng lên **37,52%** (cao hơn gấp **~1.540 lần** ngẫu nhiên trên 4.096 lớp), **`Val Top-3`** đạt **62,92%**, perplexity Policy giảm xuống chỉ còn $\exp(2{,}2845) \approx \mathbf{9{,}8}$ nước, và hầu như **không có overfitting** (Train top-1 `37,33%` vs Val top-1 `37,52%`).

### 9.3. So sánh với baseline

Để biết mô hình "giỏi hay không", cần so với các mốc đơn giản.

#### Baseline Policy: đoán đều 4096 lớp

Nếu mô hình đoán ngẫu nhiên đều trên 4096 nước:

```text
top-1 ngẫu nhiên = 1 / 4096 = 0,0244%
top-3 ngẫu nhiên = 3 / 4096 = 0,0732%
Cross-Entropy ngẫu nhiên = ln(4096) = 8,3178
```

So sánh:

| Metric | Baseline ngẫu nhiên | Mô hình | Cải thiện |
|---|---:|---:|---:|
| Top-1 | 0,0244% | **26,23%** | khoảng **1.074 lần** |
| Top-3 | 0,0732% | **47,18%** | khoảng **644 lần** |
| Policy loss | 8,3178 | **2,9990** | giảm **63,9%** |

#### Baseline Policy: luôn đoán nước phổ biến nhất

Nước `g1f3` (Nf3) xuất hiện nhiều nhất trong dữ liệu: **2.502 / 201.807 = 1,24%**.

Nếu luôn đoán `g1f3`, top-1 chỉ được khoảng **1,24%**. Mô hình đạt **26,23%**, cao hơn khoảng **21 lần** → mô hình thực sự dùng ngữ cảnh thế cờ, không chỉ học tần suất một nước.

#### Baseline Policy: chọn ngẫu nhiên một nước hợp lệ

Một thế cờ trung bình có khoảng 30 nước hợp lệ:

```text
top-1 ngẫu nhiên theo nước hợp lệ ≈ 1/30 ≈ 3,3%
```

Mô hình đạt 26,23% → cao hơn khoảng **8 lần**. (Con số này chỉ là ước lượng vì số nước hợp lệ thay đổi theo thế cờ.)

#### Baseline Value: luôn dự đoán 0

Trên tập validation:

```text
Tỉ lệ hoà = 3,40%
Trung bình abs(value_target) = 0,9660
```

Nếu luôn dự đoán `0`:

```text
MSE = 0,9660
MAE = 0,9660
```

Mô hình đạt:

```text
MSE = 0,8389   -> giảm 13,2%
MAE = 0,8101   -> giảm 16,1%
```

#### Tổng loss baseline

```text
Baseline = ln(4096) + 0.5 × 0,9660
         = 8,3178 + 0,4830
         = 8,8008

Mô hình  = 3,4184
Giảm     = 61,2%
```

### 9.4. Cách đọc kết quả

**Top-1 = 26,23%** nghĩa là:

- Trong khoảng 100 thế cờ, mô hình chọn đúng nước con người đã đi ở khoảng 26 thế cờ.
- Đây là con số khá tốt cho một mô hình nhỏ, train supervised 8 epoch trên CPU, chỉ 3.000 ván.
- Con số này **không** có nghĩa mô hình chơi giỏi bằng 26% người chơi; nó chỉ khớp nước đi của người chơi trong dữ liệu.

**Top-3 = 47,18%** nghĩa là:

- Gần một nửa số thế cờ, nước con người đi nằm trong 3 gợi ý đầu.
- Nếu dùng mô hình làm công cụ gợi ý, đây là chỉ số hữu ích hơn top-1.

**Value MAE = 0,810** nghĩa là:

- Sai số trung bình khoảng 0,81 trên thang `[−1, 1]`.
- Baseline đoán 0 có MAE 0,966, nên mô hình chỉ cải thiện khoảng 16%.
- Lý do: nhãn Value là **kết quả cuối ván**, không phải đánh giá của engine. Một thế cờ khai cuộc cân bằng vẫn có thể kết thúc thắng/thua, nên nhãn rất nhiễu. Đây là hạn chế cố hữu của supervised learning từ kết quả ván.

**Perplexity của Policy** (để hình dung độ "bối rối"):

```text
perplexity = exp(policy_loss) = exp(2,999) ≈ 20,1
```

Có thể hiểu: mô hình hành xử như đang phân vân giữa khoảng **20 nước đi** hợp lý — khá phù hợp với số nước hợp lệ trung bình của cờ vua.

### 9.5. Overfitting

| Metric | Train | Validation | Chênh lệch |
|---|---:|---:|---:|
| Loss | 2,8350 | 3,4184 | +0,5834 |
| Top-1 | 35,16% | 26,23% | −8,93 điểm % |
| Top-3 | 58,67% | 47,18% | −11,49 điểm % |
| MAE | 0,7387 | 0,8101 | +0,0714 |

Mô hình học train tốt hơn validation, nhưng mức chênh lệch chưa nghiêm trọng. Nếu train lâu hơn, cần theo dõi val loss và dùng early stopping.

---

## 10. BƯỚC 9 — SUY LUẬN VÀ CHƠI CỜ

### 10.1. Luồng suy luận & 3 chế độ tìm kiếm thuần Policy–Value

Hệ thống hiện hỗ trợ **3 chế độ suy luận thuần Deep Learning** (tuyệt đối **không dùng Minimax, không Alpha–Beta, không bảng điểm quân thủ công**):

1. **`Policy only` (`lookahead=0, mcts=0`)**: 1 lượt forward → `masked_softmax` → chọn nước trực tiếp.
2. **`Smart Lookahead 1-ply` (`lookahead=1`)**: bắt ngay chiếu hết 1 nước (`Rd8#`), né nước để đối thủ chiếu hết ngược, đánh giá batch top-10 ứng viên bằng **Value Head** rồi gộp điểm Policy + Value. Benchmark 10 ván vs Random đạt **10/10 thắng (100%)**.
3. **`MCTS (PUCT)` (`mcts_simulations > 0`, `src/chess_ai/evaluation/mcts.py`)**: Tìm kiếm cây Monte Carlo kiểu AlphaZero (Selection theo `Q + c_puct * P * sqrt(N) / (1 + N_child)`, Expansion & Evaluation bằng chính Policy/Value Head, Backpropagation đảo dấu từng tầng) suy luận sâu 2–4 ply, giải chuẩn chiếu hết 2 nước (`Rd8+ Rxd8 Rxd8#`). Benchmark vs Random đạt **5/5 thắng (100%)**.

```text
FEN / chess.Board (+ last_move cho kênh 13–14)
   │
   │ board_to_tensor(board, last_move)
   ▼
tensor (1, 15, 8, 8) -> model(state) -> policy_logits + value
   │
   │ legal_moves_mask(board) + masked_softmax
   ▼
   ├── Policy-only      -> argmax / temperature sampling
   ├── 1-ply Lookahead  -> Mate-in-1 + tránh blunder + batch Value top-10
   └── MCTS (PUCT)      -> N simulations (Selection -> Expand/Eval -> Backprop)
```

### 10.2. Công thức chọn nước theo temperature

- `temperature <= 0`: chọn nước có xác suất cao nhất (greedy/argmax).
- `temperature > 0`: lấy mẫu theo trọng số:

```text
adjusted_i = probs_i ^ (1 / temperature)
P(i)       = adjusted_i / Σ_j adjusted_j
```

Ví dụ minh hoạ với 3 nước có xác suất `[0,5; 0,3; 0,2]`:

| Temperature | Adjusted | Xác suất sau chuẩn hoá |
|---:|---|---|
| 0,5 | `[0,25; 0,09; 0,04]` | `[65,8%; 23,7%; 10,5%]` |
| 1,0 | `[0,5; 0,3; 0,2]` | `[50%; 30%; 20%]` |
| 2,0 | `[0,707; 0,548; 0,447]` | `[41,6%; 32,2%; 26,3%]` |

- Temperature nhỏ → gần greedy, ít ngẫu nhiên.
- Temperature lớn → khám phá nhiều nước ít xác suất hơn.
- Web mặc định dùng `temperature = 0.15`; CLI mặc định `0` (greedy).

### 10.3. Value trả về theo góc nhìn nào?

- `predict_top_moves()` trả `value` theo **bên đang đi**.
- `PolicyValueEngine.evaluate()` cũng trả theo **bên đang đi**.
- Khi hiển thị thanh đánh giá, frontend đổi sang góc nhìn Trắng:

```text
whiteValue = value            nếu lượt đi là Trắng
whiteValue = −value           nếu lượt đi là Đen
whiteShare = 50 + whiteValue × 50
```

### 10.4. Điểm trận đấu (nếu đấu với đối thủ)

```text
score = (wins + 0.5 × draws) / total_games
```

Ví dụ: 20 ván, 8 thắng, 10 hoà, 2 thua:

```text
score = (8 + 0.5 × 10) / 20 = 13 / 20 = 0,65 = 65%
```

Dự án có sẵn script đấu với đối thủ ngẫu nhiên hoặc Stockfish:

```bash
python scripts/play.py --checkpoint checkpoints/best.pt --vs random --games 20
python scripts/play.py --checkpoint checkpoints/best.pt --vs stockfish \
  --stockfish "C:/engines/stockfish/stockfish.exe" --games 10 --stockfish-elo 1320
```

---

## 11. BƯỚC 10 — BACKEND API VÀ GIAO DIỆN WEB

### 11.1. Kiến trúc

```text
┌──────────────────────┐        HTTP /api/*        ┌──────────────────────────┐
│  React frontend      │  ───────────────────────►  │  FastAPI backend (:8001) │
│  web/src/ (5 trang)  │                            │  src/chess_ai/api/       │
│                      │  ◄───────────────────────  │                          │
│  - PlayPage (MCTS)   │        JSON                │  - ModelService          │
│  - AnalyzePage       │                            │  - GameHistoryStore      │
│  - HistoryPage       │                            │  - TrainingManager       │
│  - TrainPage         │                            │  - PyTorch model (2.91M) │
│  - ModelPage         │                            └──────────────────────────┘
└──────────────────────┘
```

### 11.2. Các endpoint chính

| Method | Endpoint | Chức năng |
|---|---|---|
| GET | `/api/health` | kiểm tra server sống |
| GET | `/api/model` | thông tin model đang nạp |
| POST | `/api/model/load` | nạp checkpoint |
| POST | `/api/model/reload` | nạp nóng lại `best.pt` |
| GET | `/api/checkpoints` | liệt kê checkpoint |
| POST | `/api/analyze` | top-k nước + value cho FEN |
| POST | `/api/move` | AI chọn nước (`temperature`, `last_move`, `lookahead`, `mcts_simulations`) |
| GET / POST / DELETE | `/api/games` | lưu, liệt kê, xoá lịch sử các ván đấu (`outputs/games_history.json`) |
| GET | `/api/dataset` | thông tin file PGN |
| GET | `/api/history` | lịch sử train |
| POST | `/api/train` | bắt đầu train nền |
| GET | `/api/train/status` | poll tiến độ |
| POST | `/api/train/stop` | yêu cầu dừng |

### 11.3. Luồng chơi trên web

```text
Người chơi kéo quân
   │
   ▼
chess.js kiểm tra luật phía client
   │
   ▼
PlayPage gửi POST /api/move { fen, temperature, last_move, lookahead, mcts_simulations }
   │
   ▼
ModelService -> PolicyValueEngine (Policy / 1-ply / MCTS PUCT)
   │  board_to_tensor (đủ 15 kênh gồm last_move)
   │  model forward + mask nước hợp lệ
   ▼
trả { uci, san, value }
   │
   ▼
React áp nước đi, cập nhật bàn cờ + thanh đánh giá
(khi kết thúc hoặc bấm Save -> POST /api/games lưu sang tab History để phát lại)
```

### 11.4. Luồng train trên web

```text
TrainPage gửi POST /api/train { overrides }
   │
   ▼
TrainingManager tạo thread nền
   │  build_dataloaders()
   │  build_model()
   │  Trainer.fit()
   ▼
TrainPage poll GET /api/train/status mỗi 2,5 giây
   │
   ▼
Cập nhật thanh tiến độ + biểu đồ loss/top-1
```

---

## 12. BẢNG CÔNG THỨC TỔNG HỢP

| Thành phần | Công thức |
|---|---|
| Kết quả ván theo Trắng | `1-0 → +1`, `0-1 → −1`, `1/2-1/2 → 0`, `* → 0` |
| Value theo bên đi | `value = result_white` nếu Trắng đi; `−result_white` nếu Đen đi |
| Tensor bàn cờ | `(15, 8, 8)`; 12 kênh quân + 1 lượt + 2 nước trước |
| Move index | `from_square × 64 + to_square` |
| Policy loss | `−(1/N) Σ log(softmax(z_i)[a_i])` |
| Value loss | `(1/N) Σ (v_pred_i − v_target_i)²` |
| Tổng loss | `L_policy + λ × L_value`, với `λ = 0.5` |
| Top-1 | `(1/N) Σ [a_i ∈ Top1(z_i)]` |
| Top-3 | `(1/N) Σ [a_i ∈ Top3(z_i)]` |
| Value MAE | `(1/N) Σ abs(v_pred_i − v_target_i)` |
| Số batch mỗi epoch | `ceil(n_samples / batch_size)` |
| Conv params | `k_h × k_w × C_in × C_out` (không bias) |
| BatchNorm params | `2 × C` |
| Linear params | `in_features × out_features + out_features` |
| Adam | `θ_t = θ_{t−1} − η × m̂_t / (√v̂_t + ε)` |
| Cosine LR | `η_t = η_min + 0.5(η_max − η_min)(1 + cos(πt/T))` |
| Temperature sampling | `P(i) = p_i^(1/T) / Σ_j p_j^(1/T)` |
| Điểm trận | `(wins + 0.5 × draws) / total_games` |
| Thanh đánh giá Trắng | `whiteShare = 50 + whiteValue × 50` |

---

## 13. HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN

### 13.1. Hạn chế hiện tại

| Hạn chế | Giải thích |
|---|---|
| Value học từ kết quả cuối ván | Nhãn nhiễu (`Value MAE ≈ 0,81`), đặc biệt ở khai cuộc/trung cuộc |
| Chưa có test set riêng | Chỉ có train/validation; nên tách test set độc lập để đánh giá khách quan hơn |
| Phong cấp bị gộp | `e7e8q/r/b/n` dùng chung một index, mặc định giải mã thành Hậu |
| Đầu vào 15 kênh tối giản | Chưa mã hoá quyền nhập thành, *en passant* và lịch sử 8 bước |
| Học có giám sát thuần | Chưa có vòng tự đấu Reinforcement Learning (Self-Play) |

### 13.2. Hướng phát triển

1. **Self-play / Reinforcement Learning**: kết hợp với **MCTS (PUCT)** đã cài sẵn để tự đấu và vượt trần dữ liệu con người.
2. **Distillation từ Stockfish**: dùng đánh giá Stockfish (`[%eval]` / `Chess-Alpha-700K`) làm nhãn Value để nhánh Value sắc bén hơn cho MCTS.
3. **Mở rộng biểu diễn**: thêm kênh nhập thành, *en passant*, lịch sử nhiều nước và không gian 4.672 lớp chuẩn AlphaZero.
4. **Tách test set độc lập** và tối ưu batching MCTS trên GPU.

---

## 14. KỊCH BẢN THUYẾT TRÌNH 7 PHÚT

### Slide 1 — Mở đầu (30 giây)

> "Đồ án của em xây dựng một mạng nơ-ron học chơi cờ vua từ các ván cờ của con người. Mục tiêu không phải tạo ra engine mạnh nhất, mà trình bày đầy đủ pipeline: từ dữ liệu thô → tiền xử lý → mô hình → huấn luyện → đánh giá → ứng dụng web."

### Slide 2 — Dữ liệu (1 phút)

- Tải **150.000 ván cao thủ Elo ≥ 2000** từ **Lichess 2015-01** (`lichess_2015-01.pgn.zst`, ~200 MB nén).
- Dùng `python-chess` đọc PGN dạng streaming.
- Lọc Elo ≥ 2000, lấy kết quả ván.
- Kết quả: **~10.470.000 thế cờ**.

### Slide 3 — Tiền xử lý và biểu diễn (1,5 phút)

- Mỗi thế cờ → tensor **15×8×8**.
- Mỗi nước đi → số **0…4095** theo công thức `from×64 + to`.
- Nhãn Value: **+1/0/−1** theo bên đang đi.
- Chia **95% train / 5% validation theo ván** để tránh rò rỉ.

### Slide 4 — Mô hình (1,5 phút)

- **SE-ResNet (chuẩn Leela Chess Zero)**: stem + **12 SE-Residual blocks (192 kênh, `use_se=True`)**.
- Hai đầu ra: Policy 4096 logits, Value 1 giá trị `tanh`.
- Tổng **8.702.119 tham số**.
- Vẽ sơ đồ kiến trúc.

### Slide 5 — Huấn luyện (1 phút)

- Loss: `policy_loss + 1.0 × value_loss`.
- Adam, `lr = 0.001`, Cosine LR, `batch = 512`, AMP FP16, **10 epochs** trên Colab Pro L4 GPU → **`Val Top-1 = 47.97%`**, **`Val Top-3 = 75.99%`**, **`Val Loss = 2.467`**.
- Mở rộng **AlphaZero Self-Play RL (5 vòng, 120 ván, 11.003 thế cờ, Arena Gating)** + **Batched MCTS**.
- Train trên CPU khoảng 36 phút.
- Lưu `best.pt` theo val loss.

### Slide 6 — Kết quả và đánh giá (1,5 phút)

- Bảng 8 epoch.
- Kết quả cuối: **top-1 26,23%**, **top-3 47,18%**, **MAE 0,810**, **loss 3,418**.
- So sánh baseline: policy loss giảm 63,9% so với đoán đều 4096 lớp; top-1 gấp ~1.074 lần ngẫu nhiên.
- Giải thích vì sao Value chỉ cải thiện 16%: nhãn cuối ván rất nhiễu.

### Slide 7 — Demo và kết luận (1 phút)

- Demo web: Play / Analyze / Train / Model.
- Hạn chế: dữ liệu nhỏ, không MCTS, chưa có test set.
- Hướng phát triển: thêm dữ liệu, GPU, MCTS, distillation từ Stockfish.

---

## 15. CÂU HỎI THƯỜNG GẶP (Q&A)

### Q1. Vì sao dùng 15 kênh?

12 kênh cho 6 loại quân × 2 màu, 1 kênh lượt đi, 2 kênh cho nước đi trước. Nhờ vậy mạng biết được cả thế cờ lẫn "nước vừa đi", yếu tố quan trọng trong cờ vua.

### Q2. Vì sao mã hoá nước đi thành 4096 lớp?

Vì mỗi nước đi được xác định bởi cặp `(ô đi, ô đến)`: 64 × 64 = 4096. Cách này đơn giản, đủ biểu diễn mọi nước cờ, và mask nước hợp lệ rất dễ.

### Q3. Vì sao không mã hoá phong cấp?

Để giảm số lớp từ 20.480 xuống 4.096. Khi giải mã, mặc định phong Hậu — đây là đánh đổi có chủ ý, chấp nhận được cho đồ án.

### Q4. Vì sao chia train/val theo ván?

Vì các thế cờ trong cùng một ván rất giống nhau. Nếu chia theo từng thế cờ, dữ liệu validation sẽ bị rò rỉ từ train, khiến điểm số bị thổi phồng.

### Q5. Vì sao dùng cả Policy và Value?

Policy cho biết nên đi nước nào; Value cho biết thế cờ đang tốt hay xấu. Hai đầu ra bổ trợ nhau, giống AlphaZero. Value cũng hữu ích khi muốn đánh giá thế cờ mà không cần tìm kiếm.

### Q6. Vì sao λ = 0,5?

Policy là mục tiêu chính (4096 lớp, khó hơn), Value chỉ hỗ trợ. λ = 0,5 giúp hai nhánh cùng học mà không lấn át nhau. Có thể thử λ khác (0,25 / 1,0) để so sánh.

### Q7. Vì sao top-1 chỉ 26% mà vẫn coi là tốt?

Vì so với baseline: đoán đều 4096 lớp chỉ 0,0244%; luôn đoán nước phổ biến nhất chỉ 1,24%; chọn ngẫu nhiên nước hợp lệ khoảng 3,3%. 26,23% cao hơn các baseline này nhiều lần. Ngoài ra top-3 gần 47%, cho thấy mô hình đưa ra gợi ý hợp lý.

### Q8. Vì sao Value MAE chỉ cải thiện 16% so với đoán 0?

Vì nhãn Value là kết quả cuối ván, không phải đánh giá của engine. Một thế cờ cân bằng vẫn có thể kết thúc thắng/thua, nên nhãn rất nhiễu. Muốn Value tốt hơn cần dùng nhãn từ Stockfish hoặc self-play.

### Q9. Mô hình có đi nước phạm luật không?

Không, vì khi suy luận code dùng `legal_moves_mask()` để đặt xác suất các nước sai luật bằng 0 trước khi chọn.

### Q10. Hệ thống có dùng Minimax, Alpha–Beta hay bảng điểm quân thủ công không? MCTS hoạt động ra sao?

Không. Toàn bộ hệ thống **thuần Deep Learning (Policy–Value)**: không dùng Minimax, không Alpha–Beta, không bảng điểm quân thủ công. Khi suy luận, người dùng có thể chọn **Policy-only**, **Smart Lookahead 1-ply**, hoặc **MCTS (PUCT)** (`evaluation/mcts.py`) — trong đó MCTS dùng trực tiếp xác suất từ **Policy Head** để chọn nhánh đào sâu 2–4 ply và dùng **Value Head** để đánh giá nút lá.

---

## 16. ĐƯỜNG DẪN CODE TƯƠNG ỨNG VỚI TỪNG BƯỚC

| Bước | File / hàm |
|---|---|
| Tải dữ liệu | `scripts/download_data.py`, `data/download.py` |
| Đọc PGN | `data/dataset.py :: build_positions_from_pgn()` |
| Chia train/val | `data/dataset.py :: split_by_game()` |
| Mã hoá bàn cờ | `data/encoding.py :: board_to_tensor()` |
| Mã hoá nước đi | `data/encoding.py :: move_to_index()` |
| Mask nước hợp lệ | `data/encoding.py :: legal_moves_mask()` |
| Dataset/DataLoader | `data/dataset.py :: ChessDataset`, `build_dataloaders()` |
| Kiến trúc mạng | `models/policy_value_net.py` |
| Vòng train | `training/trainer.py :: Trainer.fit()` |
| Loss/metrics | `training/trainer.py`, `training/metrics.py` |
| Đánh giá | `training/trainer.py :: evaluate_model()` |
| Suy luận & 1-ply | `evaluation/predict.py :: PolicyValueEngine` |
| Tìm kiếm MCTS (PUCT) | `evaluation/mcts.py :: PolicyValueMCTS` |
| Đấu với đối thủ | `evaluation/play.py`, `scripts/play.py` |
| API & Lịch sử ván | `api/app.py`, `api/service.py`, `api/game_history.py`, `api/training_manager.py` |
| Giao diện (5 trang) | `web/src/pages/{Play,Analyze,History,Train,Model}Page.tsx` |
| Huấn luyện GPU | `train_colab.ipynb`, `train_kaggle.ipynb` |
| Cấu hình | `configs/default.yaml`, `configs/lichess.yaml` |

---

> **Kết luận ngắn gọn:** Dự án hoàn thiện trọn vẹn pipeline: dữ liệu Lichess 2015-01 PGN thật (**150.000 ván Elo ≥ 2000**) → biểu diễn tensor 15×8×8 → mô hình **SE-ResNet Policy–Value (`192×12`, `8.702.119` tham số)** train trên Colab Pro L4 GPU → đạt **`Val Top-1 = 47,97%`**, **`Val Top-3 = 75,99%`** → tích hợp **Batched MCTS (PUCT + Virtual Loss + FPU + Mate Solver + Tree Reuse)** & **AlphaZero Self-Play RL** (**40/40** tests passed) → triển khai thành ứng dụng Web 5 phân hệ (**Play, Analyze, History + Learn from Wins, Train, Model**) và **Lichess Bot** đấu online.
