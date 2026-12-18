# Hướng dẫn chi tiết — Deep Learning cho Cờ vua (Policy & Value Network)

Tài liệu này hướng dẫn **từ A→Z** cách chạy, hiểu và mở rộng dự án Deep Learning
cho cờ vua bằng **PyTorch** trên **Python 3.12**. Nội dung bám sát lộ trình 4 giai
đoạn trong `docs.txt` nhưng đã **sửa và hoàn thiện** các điểm còn thiếu (xem
[mục 13](#13-những-điểm-đã-sửa--cải-tiến-so-với-docstxt)).

> Mục tiêu: xây dựng mạng **Policy–Value** nhận thế cờ, cho ra (1) phân phối xác
> suất nước đi (**policy**) và (2) đánh giá thế cờ (**value**) học từ dữ liệu ván
> đấu của con người (supervised learning).

---

## 1. Yêu cầu & cài đặt

### 1.1. Yêu cầu
- **Python 3.12** (đã kiểm thử với 3.12.10).
- RAM ≥ 8 GB (khuyến nghị 16 GB khi dùng dataset lớn).
- GPU là *tuỳ chọn*: dự án tự phát hiện CUDA; không có GPU vẫn chạy trên CPU.

### 1.2. Tạo môi trường ảo (khuyến nghị)
```powershell
cd D:\ChuyenDe-KHDL\deep-learning
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 1.3. Cài phụ thuộc
```powershell
python -m pip install -r requirements.txt
```

Nếu muốn dùng GPU, cài bản PyTorch có CUDA theo hướng dẫn tại
<https://pytorch.org/get-started/locally/> **thay cho** `torch` mặc định (bản CPU).

Các gói chính: `torch`, `chess` (python-chess), `numpy`, `tqdm`, `PyYAML`,
`matplotlib`, `pytest`.

### 1.4. (Tuỳ chọn) cài đặt package ở chế độ dev
Để `import chess_ai` hoạt động ở mọi nơi (khi chạy notebook, IPython…):
```powershell
python -m pip install -e .
```
Các script trong `scripts/` đã tự thêm `src/` vào `sys.path`, nên bước này **không bắt buộc**.

### 1.5. (Tuỳ chọn) Stockfish để đo Elo
Tải Stockfish tại <https://stockfishchess.org/download/> và ghi nhớ đường dẫn tới
file thực thi (ví dụ `C:\engines\stockfish\stockfish.exe`). Không cần cài qua pip —
`python-chess` giao tiếp với engine qua giao thức UCI.

---

## 2. Chạy nhanh trong 5 phút

```powershell
# (1) Kiểm thử toàn bộ pipeline (43 test: core, SE-ResNet, ONNX, Pondering, Syzygy, AlphaZero, API)
python -m pytest -q

# (2) Huấn luyện nhanh trên 4 ván cờ mẫu (mô hình nhỏ, ~vài giây trên CPU)
python scripts/train.py --set train.epochs=5 model.channels=64 model.num_res_blocks=4

# (3) Xem top-5 nước đi cho thế cờ xuất phát
python scripts/predict.py --checkpoint checkpoints/best.pt --top-k 5

# (4) Đánh giá trên tập validation
python scripts/evaluate.py --checkpoint checkpoints/best.pt

# (5) Đấu 10 ván với đối thủ ngẫu nhiên (1-ply Lookahead hoặc MCTS PUCT)
python scripts/play.py --checkpoint checkpoints/best.pt --vs random --games 10 --lookahead 1
python scripts/play.py --checkpoint checkpoints/best.pt --vs random --games 10 --mcts 64
```

Sau bước (2) bạn sẽ có:
- `checkpoints/best.pt`, `checkpoints/last.pt` — trọng số mô hình.
- `outputs/history.json` — loss/accuracy theo epoch.
- `outputs/loss_curve.png` — biểu đồ loss & top-1 accuracy.

> ⚠️ Dữ liệu mẫu chỉ có **4 ván** nên mô hình gần như ngẫu nhiên. Để học thật, hãy
> dùng dữ liệu Lichess (mục 4).

---

## 3. Cấu trúc thư mục & luồng dữ liệu

```
PGN (.pgn/.gz/.bz2/.zst)
        │  build_positions_from_pgn()
        ▼
List[Position]  (fen, last_move, move, value)     ← data/dataset.py
        │  split_by_game()  (chia train/val THEO VÁN để tránh rò rỉ)
        ▼
ChessDataset ──► board_to_tensor() 15×8×8         ← data/encoding.py
        │         move_to_index() 0..4095
        ▼
DataLoader (batches)
        ▼
ChessPolicyValueNet ──► (policy_logits[4096], value[-1,1])   ← models/
        ▼
Trainer: loss = CE(policy) + w·MSE(value)         ← training/trainer.py
        ▼
checkpoints/best.pt ──► evaluate / predict / play  ← evaluation/
```

Chi tiết từng tầng:

| Thư mục / file | Trách nhiệm |
|----------------|-------------|
| `src/chess_ai/config.py` | Dataclass cấu hình, đọc YAML, override bằng CLI |
| `src/chess_ai/data/encoding.py` | Biểu diễn bàn cờ 15 kênh, mã hoá/giải mã nước đi, mask nước hợp lệ |
| `src/chess_ai/data/dataset.py` | Đọc PGN → `Position`, `ChessDataset`, chia tập, `DataLoader` |
| `src/chess_ai/data/download.py` | Tải PGN từ URL, sinh PGN mẫu ngẫu nhiên |
| `src/chess_ai/models/policy_value_net.py` | Mạng SE-ResNet 2 đầu ra (`use_se=True` chuẩn Lc0) |
| `src/chess_ai/training/metrics.py` | `AverageMeter`, top-k accuracy, value MAE |
| `src/chess_ai/training/trainer.py` | Vòng lặp huấn luyện, checkpoint, scheduler, AMP FP16, `--resume auto` |
| `src/chess_ai/training/alphazero.py` | Vòng lặp AlphaZero Self-Play RL & Replay Buffer |
| `src/chess_ai/evaluation/predict.py` | `predict_top_moves`, `PolicyValueEngine` (tích hợp **ONNX Runtime CPU 1,57×**) |
| `src/chess_ai/evaluation/mcts.py` | `PolicyValueMCTS`: Batched MCTS (PUCT, Virtual Loss, FPU, Fast `4×10`, Mate Solver, **Background Pondering**) |
| `src/chess_ai/evaluation/tablebase.py` | Tra cứu **Syzygy Endgame Tablebase** (offline ≤ 5 quân & online Lichess ≤ 7 quân) |
| `src/chess_ai/evaluation/play.py` | Đấu với random / Stockfish (hỗ trợ `--lookahead` & `--mcts`), tổng hợp kết quả |
| `src/chess_ai/evaluation/plots.py` | Vẽ biểu đồ lịch sử huấn luyện |
| `src/chess_ai/api/` | Backend FastAPI: `app.py` (routes), `service.py` (nạp model/suy luận), `game_history.py` (lịch sử ván đấu), `training_manager.py` (job nền) |
| `src/chess_ai/utils/` | `set_seed`, `resolve_device`, `get_logger` |
| `web/` | Frontend React + TypeScript + Tailwind — 5 trang (xem [mục 7](#7-web-ui-react--typescript--tailwind)) |

---

## 4. Chuẩn bị dữ liệu

### 4.1. Dữ liệu mẫu đi kèm
`data/sample_games.pgn` chứa 4 ván nổi tiếng (Opera Game, Immortal Game, Evergreen
Game, Réti–Tartakower) — dùng để chạy thử ngay, không cần mạng.

### 4.2. Sinh dữ liệu ngẫu nhiên (chỉ để smoke-test)
```powershell
python scripts/make_sample_data.py --games 50 --output data/raw/sample_games.pgn
```
Nước đi ngẫu nhiên ⇒ **không có tín hiệu học thật**; chỉ để kiểm tra pipeline.

### 4.3. Tải dữ liệu Lichess thật
```powershell
# Dump tháng mặc định (RẤT lớn — hàng trăm MB đến vài GB)
python scripts/download_data.py

# Hoặc chỉ định URL và nơi lưu
python scripts/download_data.py --url "https://database.lichess.org/standard/lichess_db_standard_rated_2015-01.pgn.zst" --dest data/raw/lichess_2015-01.pgn.zst
```
- File `.pgn.zst` cần gói phụ thuộc bổ sung: `python -m pip install zstandard`.
- File `.gz` và `.bz2` được hỗ trợ sẵn bằng thư viện chuẩn.
- Bạn **không cần giải nén**: bộ nạp dữ liệu tự đọc file nén.

Tải xong, trỏ cấu hình vào file đó:
```powershell
python scripts/train.py --set data.pgn_path=data/raw/lichess_2015-01.pgn.zst data.max_games=5000
```

### 4.4. (Nâng cao) Dataset đã gán nhãn Stockfish
`Chess-Alpha-700K` trên Hugging Face (700k thế cờ kèm đánh giá của Stockfish) là lựa
chọn tốt để học **value** chất lượng cao. Dự án này mặc định lấy value từ *kết quả
ván đấu* (win/draw/loss) nên chạy được với PGN thường; muốn dùng Chess-Alpha-700K,
hãy viết thêm một `Dataset` đọc parquet (cột FEN, nước đi, evaluation) theo mẫu trong
`data/dataset.py`.

### 4.5. Lọc dữ liệu theo Elo
```powershell
python scripts/train.py --set data.min_elo=1800
```
Chỉ giữ ván mà **ít nhất một** đấu thủ đạt mức Elo này.

---

## 5. Huấn luyện

### 5.1. Lệnh cơ bản
```powershell
python scripts/train.py --config configs/default.yaml
```

### 5.2. Ghi đè tham số bằng `--set`
Mọi khoá trong YAML đều override được (giá trị được phân tích kiểu tự động):
```powershell
python scripts/train.py `
  --set data.pgn_path=data/raw/lichess.pgn data.max_games=20000 data.augment=true `
        model.channels=192 model.num_res_blocks=12 `
        train.epochs=30 train.batch_size=256 train.lr=0.001
```

### 5.3. Bảng tham số cấu hình

**`data`**
| Khoá | Mặc định | Ý nghĩa |
|------|----------|---------|
| `pgn_path` | `data/sample_games.pgn` | Đường dẫn PGN (hỗ trợ `.gz/.bz2/.zst`) |
| `max_games` | `200` | Số ván tối đa đọc (`null` = tất cả) |
| `min_elo` | `0` | Bỏ ván yếu hơn mức Elo này |
| `val_split` | `0.1` | Tỉ lệ **ván** dành cho validation |
| `num_workers` | `0` | Số tiến trình nạp dữ liệu (Windows nên để 0) |
| `augment` | `false` | Lật bàn + đổi màu (nhân đôi dữ liệu) |
| `max_samples` | `null` | Giới hạn tổng số thế cờ giữ trong RAM |

**`model`**
| Khoá | Mặc định | Ý nghĩa |
|------|----------|---------|
| `in_channels` | `15` | Số kênh đầu vào (khớp biểu diễn bàn cờ) |
| `channels` | `128` | Độ rộng (width) của tháp residual |
| `num_res_blocks` | `10` | Số khối residual (độ sâu) |
| `policy_size` | `4096` | Số lớp của đầu policy |
| `dropout` | `0.0` | Dropout trong các khối residual |

**`train`**
| Khoá | Mặc định | Ý nghĩa |
|------|----------|---------|
| `seed` | `42` | Hạt giống ngẫu nhiên |
| `device` | `auto` | `auto`/`cpu`/`cuda` |
| `epochs` | `20` | Số epoch |
| `batch_size` | `128` | Kích thước batch |
| `lr` | `0.001` | Learning rate (Adam) |
| `weight_decay` | `0.0001` | Suy giảm trọng số |
| `value_loss_weight` | `0.5` | Trọng số của loss value |
| `grad_clip` | `1.0` | Cắt gradient (0 = tắt) |
| `lr_scheduler` | `cosine` | `none`/`cosine`/`plateau` |
| `amp` | `false` | Mixed precision (chỉ có tác dụng trên GPU) |
| `checkpoint_dir` | `checkpoints` | Nơi lưu `.pt` |
| `output_dir` | `outputs` | Nơi lưu history/biểu đồ |
| `log_every` | `50` | Log mỗi N batch |
| `patience` | `5` | Early stopping (0 = tắt) |

### 5.4. Cơ chế huấn luyện
- **Loss**: `policy_loss (CrossEntropy) + value_loss_weight × value_loss (MSE)`.
- **Policy target**: chỉ số `ô_đi*64 + ô_đến` của nước con người đã đi.
- **Value target**: kết quả ván (thắng `+1`, hoà `0`, thua `-1`) **theo góc nhìn bên
  đang đi**.
- **Checkpoint**: `best.pt` (val loss tốt nhất) và `last.pt` (epoch gần nhất).
- **Early stopping** sau `patience` epoch không cải thiện.

---

## 6. Đánh giá (Giai đoạn 4)

### 6.1. Độ chính xác dự đoán nước đi
```powershell
python scripts/evaluate.py --checkpoint checkpoints/best.pt --split val
```
In ra: loss, policy loss, value loss, **top-1**, **top-3** accuracy và value MAE.
Với dữ liệu Lichess thật, mạng CNN nhỏ có thể đạt ~40–50% top-1 sau vài epoch.

### 6.2. Vẽ biểu đồ
```powershell
python scripts/plot_history.py --history outputs/history.json
# -> outputs/loss_curve.png
```

### 6.3. Đấu với đối thủ ngẫu nhiên
```powershell
# Smart Lookahead 1-ply (mặc định)
python scripts/play.py --checkpoint checkpoints/best.pt --vs random --games 20 --lookahead 1 `
  --output outputs/play_random.json

# MCTS (PUCT) thuần Policy–Value (64 mô phỏng / nước)
python scripts/play.py --checkpoint checkpoints/best.pt --vs random --games 10 --mcts 64
```

### 6.4. Đấu với Stockfish (đo sức mạnh / Elo)
```powershell
python scripts/play.py --checkpoint checkpoints/best.pt --vs stockfish `
  --stockfish "C:\engines\stockfish\stockfish.exe" `
  --games 10 --stockfish-elo 1320 --output outputs/play_stockfish.json
```
- `--stockfish-elo` giới hạn sức mạnh engine (`UCI_LimitStrength`/`UCI_Elo`).
- `--depth` hoặc `--movetime` điều khiển thời gian/suy nghĩ của Stockfish.
- `score` kết quả tính theo chuẩn cờ vua: thắng = 1, hoà = 0.5.

### 6.5. Xem top-k nước đi cho một thế cờ bất kỳ
```powershell
python scripts/predict.py --checkpoint checkpoints/best.pt `
  --fen "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 0 3" --top-k 5
```
Kết quả gồm bàn cờ, value (theo góc nhìn bên đi) và danh sách nước đi kèm xác suất
(dùng **mask** để loại nước không hợp lệ). Thêm `--no-mask` để thấy đầu ra thô.

---

## 7. Web UI (React + TypeScript + Tailwind)

Giao diện web gồm **backend FastAPI** (`src/chess_ai/api/`) và **frontend React +
TypeScript + Tailwind** (`web/`). Frontend gọi API qua `/api/*`.

### 7.1. Cài đặt & chạy

```powershell
# Backend (Python)
python -m pip install fastapi "uvicorn[standard]"
python scripts/serve.py                 # http://127.0.0.1:8001  (tài liệu tại /docs)

# Frontend (Node 20+)
cd web
npm install
npm run dev                             # http://localhost:5173 (hot reload, proxy /api -> :8001)
```

Muốn chạy **một cổng duy nhất**: build tĩnh rồi chỉ chạy backend (backend tự phục
vụ `web/dist`):

```powershell
cd web; npm run build; cd ..
python scripts/serve.py                 # mở http://127.0.0.1:8001
```

### 7.2. Năm màn hình

| Màn hình | Chức năng |
|----------|-----------|
| **Play** | Đấu với model trên bàn cờ thật (kéo–thả), chọn Trắng/Đen, thanh đánh giá trực tiếp, slider "độ sáng tạo" (`temperature`), chọn chế độ suy luận (**Policy** / **1-ply** / **MCTS PUCT** + số simulations), tự lưu ván khi kết thúc hoặc bấm **Save** / **Resign**. |
| **Analyze** | Nhập FEN hoặc đi thử nước đi; hiển thị **top-k nước đi kèm xác suất**, value, mũi tên nước đi tốt nhất (mask nước không hợp lệ). |
| **History** | Xem danh sách các ván đã đấu (lưu bền vững tại `outputs/games_history.json`), thống kê Thắng/Hoà/Thua, lọc kết quả, phát lại từng nước đi trên bàn cờ (Auto-play, phím `←/→`), Copy PGN và gửi thế cờ bất kỳ sang **Analyze**. |
| **Train** | Cấu hình và chạy huấn luyện ngay trên web; theo dõi tiến độ theo epoch, các chỉ số top-1/top-3/loss, và biểu đồ loss/top-1 (recharts). |
| **Model** | Thông tin checkpoint đang nạp (kiến trúc, số tham số, device, epoch), danh sách checkpoint để **nạp**, và thông tin dataset. |

### 7.3. API endpoints

| Method | Path | Mô tả |
|--------|------|-------|
| GET | `/api/health` | Kiểm tra server. |
| GET | `/api/model` | Thông tin model đang nạp (loaded, checkpoint, params, device, metrics). |
| GET | `/api/checkpoints` | Danh sách `.pt` kèm epoch/val loss/top-1. |
| POST | `/api/model/load` | Nạp một checkpoint (`{"checkpoint": "checkpoints/best.pt"}`). |
| POST | `/api/model/reload` | Nạp lại checkpoint mặc định (`best.pt`). |
| POST | `/api/analyze` | `{"fen": "...", "top_k": 5}` → value + danh sách nước đi (san, uci, prob). |
| POST | `/api/move` | `{"fen": "...", "temperature": 0.0, "last_move": "e2e4", "lookahead": 1, "mcts_simulations": 64}` → một nước đi cho AI. |
| GET | `/api/games` | Lấy danh sách lịch sử các ván đấu (mới nhất lên đầu). |
| POST | `/api/games` | Lưu một ván đấu mới vào `outputs/games_history.json`. |
| DELETE | `/api/games/{id}` | Xoá một ván đấu theo id (hoặc `DELETE /api/games` để xoá toàn bộ). |
| GET | `/api/dataset` | Thông tin file PGN hiện có. |
| GET | `/api/history` | Lịch sử huấn luyện (`outputs/history.json`). |
| POST | `/api/train` | Bắt đầu huấn luyện nền với `overrides` (section `data`/`model`/`train`). |
| GET | `/api/train/status` | Tiến độ + metrics + history của job đang chạy. |
| POST | `/api/train/stop` | Dừng job huấn luyện. |

### 7.4. Kiến trúc frontend

```
web/src/
├── api.ts                 # Client typed cho các endpoint (kèm /api/games & MCTS)
├── App.tsx                # Layout, điều hướng 5 tab, theo dõi trạng thái model
├── lib/format.ts          # Định dạng value / eval bar / bytes
├── lib/chess.ts           # Bọc chess.js (move hợp lệ, trạng thái ván, ô vua bị chiếu)
├── components/
│   ├── Sidebar.tsx · BoardPanel.tsx (react-chessboard v5) · EvalBar.tsx
│   ├── MoveList.tsx · ui.tsx (Card/Button/Stat/Badge…)
└── pages/
    ├── PlayPage.tsx · AnalyzePage.tsx · HistoryPage.tsx · TrainPage.tsx · ModelPage.tsx
```

> Model dùng bởi UI chính là `checkpoints/best.pt`. Huấn luyện xong (qua CLI hoặc
> qua tab **Train**), backend tự nạp lại checkpoint mới.

### 7.5. Gợi ý quy trình hoàn chỉnh

```powershell
python scripts/download_data.py --url "https://database.lichess.org/standard/lichess_db_standard_rated_2015-01.pgn.zst" --dest data/raw/lichess_2015-01.pgn.zst
python scripts/train.py --config configs/lichess.yaml       # huấn luyện thật (~20-30 phút CPU)
cd web; npm install; npm run build; cd ..
python scripts/serve.py                                      # mở UI -> tab Play / Analyze
```

---

## 8. Giải thích module mã nguồn

### 7.1. `data/encoding.py` — trái tim của tính đúng đắn
- **Bàn cờ 15 kênh, kích thước `(15, 8, 8)`**:
  - kênh `0..5`: quân **Trắng** (P, N, B, R, Q, K);
  - kênh `6..11`: quân **Đen**;
  - kênh `12`: lượt đi (toàn 1 nếu Trắng đi);
  - kênh `13`: ô **xuất phát** của nước vừa rồi;
  - kênh `14`: ô **đích** của nước vừa rồi.
- **Hướng bàn cờ**: hàng `0` = hạng 8 (trên cùng), hàng `7` = hạng 1 — giống cách
  vẽ bàn cờ trên màn hình.
- **Nước đi**: `from_square * 64 + to_square ∈ [0, 4095]`. Phong cấp không mã hoá
  riêng (khi giải mã mặc định phong Hậu).
- **`legal_moves_mask(board)`**: trả mask `(4096,)`, dùng `masked_softmax` để ép xác
  suất các nước không hợp lệ về 0 ở lúc **suy luận**.
- **`mirror_square` / `mirror_move`**: phục vụ augment đổi màu.

Ví dụ dùng nhanh:
```python
import chess
from chess_ai.data.encoding import board_to_tensor, legal_moves_mask, masked_softmax, move_to_index

board = chess.Board()
state = board_to_tensor(board)                 # (15, 8, 8)
mask  = legal_moves_mask(board)                # (4096,) bool
# logits: (batch, 4096) từ mô hình
probs = masked_softmax(logits, mask.unsqueeze(0), dim=1)
```

### 7.2. `data/dataset.py`
- `build_positions_from_pgn(...)` → danh sách `Position(game_id, fen, last_move_uci,
  move_uci, value)`.
- `split_by_game(...)` chia tập **theo `game_id`** → tránh rò rỉ (hai thế cờ gần
  giống nhau trong cùng ván không nằm ở cả train lẫn val).
- `ChessDataset` dựng tensor tại chỗ; hỗ trợ `augment` (lật bàn + đổi màu).
- `build_dataloaders(data_cfg, batch_size, ...)` gói tất cả lại thành 2 `DataLoader`.

### 7.3. `models/policy_value_net.py`
- `ResidualBlock`: `Conv3×3-BN-ReLU → Conv3×3-BN → (+residual) → ReLU`.
- `ChessPolicyValueNet`: stem 3×3 → N khối residual → hai đầu:
  - **Policy head**: conv 1×1 (2 kênh) → Linear → 4096 logits.
  - **Value head**: conv 1×1 → Linear 64 → Linear 1 → `tanh` ⇒ `[-1, 1]`.

### 7.4. `training/trainer.py`
- `Trainer.fit()` chạy vòng lặp, tính loss, backward, cập nhật, đánh giá validation,
  lưu checkpoint tốt nhất, early stopping.
- `evaluate_model(...)` dùng cho script đánh giá độc lập.

### 8.5. `evaluation/`
- `predict_top_moves(...)`: trả `([(move, prob)…], value)`.
- `PolicyValueEngine`: `select_move_with_value(board, last_move=…, temperature=…, lookahead=…, mcts_simulations=…)` — hỗ trợ 3 chế độ thuần Policy–Value: **Policy-only**, **Smart Lookahead 1-ply**, và **MCTS (PUCT)**.
- `PolicyValueMCTS` (`evaluation/mcts.py`): tìm kiếm cây Monte Carlo thuần Policy–Value (không dùng Minimax, không Alpha–Beta, không bảng điểm quân thủ công).
- `play_single_game` / `run_match` / `play_vs_random` / `play_vs_stockfish`.
- `plot_history` / `plot_history_file`.

---

## 9. Kiểm thử

```powershell
python -m pytest -q          # chạy tất cả (29 test)
python -m pytest tests/test_encoding.py -v
```

Bộ test bao gồm:
- đúng `(15, 8, 8)`, đúng kênh lượt đi, đúng số quân;
- mã hoá/giải mã nước đi khứ hồi; giải mã phong cấp;
- mask hợp lệ khớp số nước đi hợp lệ; `masked_softmax` triệt tiêu nước sai luật;
- đối xứng `mirror`;
- forward đúng shape, value nằm trong `[-1, 1]`;
- **Smart Lookahead 1-ply** (giải Mate-in-1 `Rd8#`, tránh tự sát chiếu hết ngược) và **MCTS PUCT** (giải Mate-in-1 & Mate-in-2 `Rd8+ Rxd8 Rxd8#`);
- pipeline dataset, collate, chia tập không rò rỉ, augment;
- các endpoint API (bao gồm `/api/move` với `last_move` / `lookahead` / `mcts_simulations` và CRUD `/api/games`).

---

## 10. Mẹo huấn luyện & xử lý lỗi

**Mẹo**
- Bắt đầu nhỏ (`channels=64`, `num_res_blocks=4`) để kiểm tra hội tụ rồi mới scale.
- Bật `data.augment=true` khi ít dữ liệu.
- Theo dõi **top-1 accuracy** trên validation — chỉ số trực quan nhất.
- Dùng **mask** ở lúc suy luận để mô hình không bao giờ đi nước sai luật.
- Trên GPU: bật `train.amp=true` để tăng tốc và giảm bộ nhớ.

**Lỗi thường gặp**
| Triệu chứng | Nguyên nhân / cách xử lý |
|-------------|--------------------------|
| `FileNotFoundError: PGN file not found` | Chạy `scripts/make_sample_data.py` hoặc tải dữ liệu, hoặc sửa `data.pgn_path` |
| `ImportError: No module named 'chess'` | `python -m pip install -r requirements.txt` |
| `ImportError: Reading .zst requires zstandard` | `python -m pip install zstandard` |
| Loss giảm nhưng top-1 thấp | Dữ liệu quá ít/ngẫu nhiên; dùng PGN thật, tăng epoch/width |
| `CUDA out of memory` | Giảm `batch_size`, `channels`, `num_res_blocks` |
| DataLoader treo trên Windows | Đặt `data.num_workers=0` |
| `stockfish` không tìm thấy | Truyền `--stockfish <đường-dẫn-tuyệt-đối>` |

---

## 11. Mở rộng

1. **Masking lúc training**: hiện mask chỉ dùng khi suy luận. Có thể áp mask vào
   logits ngay trong loss (cần mask hợp lệ theo từng mẫu).
2. **Reinforcement learning (self-play)**: sau khi supervised + MCTS (PUCT) ổn định,
   chuyển sang tự chơi kiểu AlphaZero để vượt trần dữ liệu con người.
3. **Kiến trúc khác**: thay CNN bằng **GNN** (mỗi ô là một node) hoặc **Transformer**
   (64 ô là 64 token).
4. **Mã hoá bàn cờ & nước đi mở rộng**: bổ sung kênh nhập thành / *en passant* / lịch
   sử 8 nước và dùng 4672 lớp kiểu AlphaZero (gồm phong cấp dưới Hậu) thay cho 4096 lớp.
5. **Dataset giá trị chất lượng cao**: tích hợp `Chess-Alpha-700K` (đánh giá của
   Stockfish) để đầu value học chính xác hơn cho MCTS.

---

## 12. Nguồn tham khảo
- Dataset: `Chess-Alpha-700K` (Hugging Face).
- Mã nguồn tham khảo: `geochri/AlphaZero_Chess`, `Rocketknight1/minimal_lczero`.
- Lichess open database: <https://database.lichess.org>.
- python-chess: <https://python-chess.readthedocs.io>.

---

## 13. Những điểm đã sửa / cải tiến so với `docs.txt`

Khi triển khai, một số đoạn mã mẫu trong `docs.txt` chưa đúng hoặc còn thiếu. Dự án
đã sửa như sau:

1. **Kênh lượt đi & kênh nước trước**: mã mẫu chỉ điền kênh 12 mà bỏ trống kênh
   13–14 → đã cài đủ 15 kênh, có tham số `last_move` để điền hai mặt phẳng nước trước.
2. **Tách `game_id` để chia tập theo ván**: tránh rò rỉ dữ liệu giữa train/val.
3. **Nhãn Value thật**: thay vì bỏ qua đầu value, value target được suy ra từ kết quả
   ván (`1-0/0-1/1-2` ↔ `+1/-1/0`) **theo góc nhìn bên đang đi**, nên value head học
   được ngay từ PGN thường.
4. **Masking nước hợp lệ**: bổ sung `legal_moves_mask` + `masked_softmax` và dùng ở
   lúc suy luận (docs chỉ nêu là "mẹo").
5. **Phong cấp**: giải mã nước đi tự gắn quân phong cấp (mặc định Hậu) khi cần.
6. **Đọc file PGN nén** (`.gz/.bz2/.zst`) và **lọc theo Elo**.
7. **Augment đổi màu** đúng đối xứng cờ vua (dùng `Board.mirror()` + `mirror_move`).
8. **Hạ tầng huấn luyện hoàn chỉnh**: scheduler, early stopping, checkpoint tốt
   nhất, mixed precision, log top-1/top-3, biểu đồ.

Chúc bạn triển khai thành công! Nếu cần mở rộng thêm (MCTS, self-play, GNN…), hãy
bắt đầu từ các điểm ở [mục 11](#11-mở-rộng).
