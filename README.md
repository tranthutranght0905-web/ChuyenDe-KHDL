# ♞ DeepChess — Chess AI Thuần Policy–Value (SE-ResNet + AlphaZero Self-Play + Batched MCTS)

Dự án xây dựng hệ thống cờ vua trí tuệ nhân tạo **100% thuần Deep Learning & MCTS kiểu AlphaZero / Leela Chess Zero (Lc0)** bằng **PyTorch** (Python 3.12) — **không sử dụng Minimax, cắt tỉa Alpha–Beta hay bảng điểm giá trị quân thủ công**.

Mạng nơ-ron **SE-ResNet Policy–Value** (`ChessPolicyValueNet`) nhận thế cờ 15 kênh `(15, 8, 8)` và dự đoán đồng thời 2 đầu ra:
- **Policy Head** — phân phối xác suất trên `4096` nước đi (`ô_đi × 64 + ô_đến`, tự động mask bỏ nước sai luật).
- **Value Head** — đánh giá xác suất thắng/hoà/thua trong `[-1, 1]` theo góc nhìn bên đang đi.

> 📖 **Hướng dẫn chi tiết:** [`docs/HUONG_DAN.md`](docs/HUONG_DAN.md)  
> 🧠 **Mô tả hệ thống & thuật toán:** [`docs/MO_TA_HE_THONG_VA_THUAT_TOAN.md`](docs/MO_TA_HE_THONG_VA_THUAT_TOAN.md)  
> 📄 **Báo cáo đồ án 4 chương:** [`docs/BAO_CAO_DO_AN.md`](docs/BAO_CAO_DO_AN.md)  
> 🎤 **Luồng thuyết trình:** [`docs/THUYET_TRINH_FLOW.md`](docs/THUYET_TRINH_FLOW.md)

---

## 🏆 Kết quả huấn luyện thực tế (Colab Pro GPU)

| Phiên bản | Dữ liệu Lichess | Kiến trúc mạng | Số tham số | Val Top-1 | Val Top-3 | Val Loss |
|---|---|---|---|---:|---:|---:|
| `fast_strong` | 30.000 ván (Elo ≥ 1600, 4 ep) | ResNet `128 × 8` | `2.913.927` | 37,50% | 62,90% | 3,104 |
| `max_power` | 100.000 ván (Elo ≥ 1500, 6 ep) | ResNet `128 × 10` | `3.504.775` | 43,46% | 71,03% | 2,693 |
| **`grandmaster`** *(hiện tại)* | **150.000 ván (Elo ≥ 2000, 10 ep)** | **SE-ResNet `192 × 12` (Lc0)** | **`8.702.119`** | **47,97%** | **75,99%** | **2,467** |

- Trọng số tốt nhất lưu tại `checkpoints/best.pt` (99,8 MB) và `checkpoints/alphazero_best.pt` (33,3 MB, đều là kiến trúc **SE-ResNet `192 × 12` · `8.702.119` tham số**); lịch sử & biểu đồ tại `outputs/history.json`, `outputs/loss_curve.png`, `outputs/alphazero_history.json`, `outputs/alphazero_curve.png`.
- **AlphaZero Self-Play RL (5 vòng lặp trên Colab Pro):** 120 ván tự chơi (**98/120 ván chiếu hết**), tích luỹ **11.003 thế cờ** trong Replay Buffer, Soft-Target Policy Loss giảm từ `3,049 → 2,829`, Arena Gating bảo toàn trọn vẹn trọng số Grandmaster (`4W–1D–5L` tốt nhất ở vòng 3–4, `CumElo = +0.0`).

---

## 🚀 Các kỹ thuật cốt lõi trong dự án

1. **Kiến trúc SE-ResNet chuẩn Leela Chess Zero (`src/chess_ai/models/policy_value_net.py`):**
   - Tích hợp khối **Squeeze-and-Excitation (`use_se=True`)** trong mỗi Residual Block giúp mạng tập trung chú ý toàn cục trên bàn cờ 8×8; tương thích ngược 100% với các checkpoint ResNet cũ (`use_se=False`).
2. **Batched MCTS nâng cao (`src/chess_ai/evaluation/mcts.py`, `predict.py`, `tablebase.py`):**
   - **ONNX Runtime CPU Accelerator:** Tự động xuất & cache `.onnx` trên CPU (nhanh hơn **1,57×** so với PyTorch FP32, sai số `3.28e-7`), giữ PyTorch làm nền tảng & fallback trên GPU.
   - **Batched Neural Net Evaluation + Virtual Loss** (ở Fast mode `≤ 0.25s`: `batch_size = 4`, thu hẹp `max_children = 10` nước tinh hoa giúp đạt **8 ply trong ~136 ms**).
   - **First Play Urgency (FPU Reduction — chuẩn Lc0/KataGo)** & **Dynamic `c_puct` Scaling**.
   - **Exact Proven Win / Loss Mate Solver Backup** (lan truyền chứng minh chiếu bí bắt buộc & né nước tự sát).
   - **Cross-Move Tree Reuse + Persistent LRU Cache (8.192 thế cờ) + Background Pondering** (tính ngầm tới 6s / 1.200 mô phỏng lúc chờ người chơi) + **Dừng sớm toán học** + **Smart Opening Variety**.
   - **Syzygy Endgame Tablebase (≤ 7 quân):** Khóa tàn cuộc tuyệt đối (ưu tiên offline `data/syzygy/`, mặc định Lichess Tablebase API có keep-alive & LRU cache).
3. **AlphaZero Self-Play RL & Arena Gating (`src/chess_ai/training/alphazero.py`, `src/chess_ai/evaluation/arena.py`):**
   - Vòng lặp khép kín: Self-Play → Replay Buffer (có đối xứng bàn cờ) → Soft Cross-Entropy + MSE Loss → Arena đấu đối kháng đổi màu Trắng/Đen tính `ΔElo` (chỉ chấp nhận model mới khi vượt ngưỡng gating, chống suy giảm mô hình).
4. **Human-in-the-Loop — Learn from Wins (`POST /api/games/learn`):**
   - Cho phép AI fine-tune cực nhẹ (`lr = 1e-5`, `1 epoch` chống quên thảm họa) **chỉ từ các nước đi của người chơi thắng AI** trong lịch sử, lưu riêng ra `checkpoints/history_finetuned.pt` (không ghi đè model gốc).
5. **Lichess Bot Online (`scripts/lichess_bot.py`):**
   - Kết nối trực tiếp model lên sàn **Lichess Bot API**, hỗ trợ `--upgrade` thành tài khoản BOT, tự nhận thách đấu và chế độ **`--auto-match`** tự tìm bot online theo khoảng Elo để đo Elo thực chiến công khai.

---

## ⚡ Bắt đầu nhanh

```powershell
# 1. Cài phụ thuộc Python (Python 3.12)
python -m pip install -r requirements.txt
python -m pip install fastapi "uvicorn[standard]" httpx

# 2. Chạy toàn bộ kiểm thử tự động (43 tests: encoding, dataset, SE-ResNet, ONNX, Batched MCTS, Pondering, Syzygy, AlphaZero, API)
python -m pytest -q

# 3. Khởi động Web UI + Backend API (một cổng duy nhất http://127.0.0.1:8001)
python scripts/serve.py

# Hoặc mở cho người dùng chung mạng Wi-Fi truy cập (http://<IPv4_máy_bạn>:8001)
python scripts/serve.py --host 0.0.0.0 --port 8001
```

### Huấn luyện & đánh giá bằng CLI

```powershell
# Train Supervised Learning (hỗ trợ --resume auto nối tiếp từ last.pt)
python scripts/train.py --config configs/lichess.yaml --resume auto

# Train AlphaZero Self-Play RL (Warm-start từ best.pt)
python scripts/train_alphazero.py --checkpoint checkpoints/best.pt --iterations 5 --games-per-iter 24 --mcts-sims 64 --lr 1e-4

# Đấu kiểm thử với Random AI hoặc Stockfish giới hạn Elo
python scripts/play.py --checkpoint checkpoints/best.pt --vs random --games 20 --mcts 64
python scripts/play.py --checkpoint checkpoints/best.pt --vs stockfish --stockfish "engines/stockfish.exe" --stockfish-elo 1600 --games 10 --mcts 256

# Đưa AI lên Lichess Bot online (tự bắt kèo bot khác)
$env:LICHESS_TOKEN = "<TOKEN_LICHESS>"
python scripts/lichess_bot.py --checkpoint checkpoints/best.pt --mcts 256 --movetime 1.0 --auto-match --min-elo 1300 --max-elo 2200 --rated
```

> Để huấn luyện trên GPU đám mây (Google Colab Pro A100/L4/T4), mở trực tiếp [`train_colab.ipynb`](train_colab.ipynb) — hỗ trợ sẵn preset **`grandmaster`** (`lichess_2015_01`, 150k ván Elo ≥ 2000, SE-ResNet `192×12`), tự lưu Google Drive và tự động `RESUME = True`.

---

## 🖥️ Giao diện Web (React 19 + TypeScript + Tailwind CSS 4)

Build giao diện (chỉ cần chạy khi chỉnh sửa `web/src/`):
```powershell
cd web; npm install; npm run build; cd ..
```

Gồm **5 trang chức năng**:
- **Play:** Đấu trực tiếp với AI (cố định ở chế độ **Batched MCTS tối ưu mạnh nhất** + Smart Opening Variety). Bàn cờ hỗ trợ **kéo thả** và **bấm chọn quân hiện toàn bộ nước đi hợp lệ** (chấm tròn cho ô trống, vòng đỏ cho ô ăn quân), tự động lưu ván vào lịch sử.
- **Analyze:** Phân tích thế cờ bất kỳ (nhập FEN, nút Reset), hiển thị Top-K nước đi kèm xác suất, mũi tên trực quan và thanh Value Bar.
- **History:** Thống kê Thắng/Hoà/Thua, lọc kết quả, phát lại từng nước (Auto-play & phím `←/→`), sao chép PGN, gửi thế cờ sang Analyze, và nút **Learn from Wins** để AI học từ các ván người chơi thắng.
- **Train:** Cấu hình và chạy huấn luyện nền ngay trên web kèm biểu đồ loss/top-1 trực tiếp.
- **Model:** Xem thông tin checkpoint đang nạp (`channels`, `num_res_blocks`, `use_se`, số tham số, Val Top-1/Top-3/Loss), nạp chuyển đổi giữa các checkpoint (`best.pt`, `alphazero_best.pt`, `history_finetuned.pt`).

---

## 🗂️ Cấu trúc thư mục

```text
deep-learning/
├── configs/
│   ├── default.yaml                  # Cấu hình mặc định (dữ liệu mẫu)
│   └── lichess.yaml                  # Cấu hình cho dump Lichess
├── data/
│   ├── sample_games.pgn              # 4 ván cờ mẫu chạy thử nhanh
│   └── raw/                          # Dữ liệu Lichess (.pgn.zst)
├── src/chess_ai/
│   ├── config.py                     # Dataclass cấu hình (Data/Model/Train + use_se)
│   ├── data/                         # encoding.py (15 kênh, 4096 nước) / dataset.py / download.py
│   ├── models/                       # policy_value_net.py (ResNet & SE-ResNet chuẩn Lc0)
│   ├── training/                     # trainer.py (--resume) / alphazero.py (Self-Play RL) / metrics.py
│   ├── evaluation/                   # mcts.py (Batched MCTS + FPU + Solver + Tree Reuse) / arena.py / predict.py / play.py / plots.py
│   ├── api/                          # FastAPI: app.py, service.py, schemas.py, game_history.py, training_manager.py
│   └── utils/                        # seed.py, logging_utils.py
├── scripts/                          # train.py, train_alphazero.py, serve.py, play.py, predict.py, evaluate.py, lichess_bot.py, plot_history.py
├── web/                              # React 19 + TypeScript + Tailwind CSS 4 + Vite (5 trang)
├── tests/                            # pytest (43 tests: core, SE-ResNet, ONNX, Batched MCTS, Pondering, Syzygy, AlphaZero, API)
├── docs/                             # Tài liệu hướng dẫn, mô tả hệ thống, báo cáo & luồng thuyết trình
├── train_colab.ipynb                 # Notebook huấn luyện Colab GPU (preset grandmaster + AlphaZero 5B + Resume)
├── checkpoints/                      # best.pt, alphazero_best.pt, history_finetuned.pt (+ .meta.json)
└── outputs/                          # history.json, games_history.json, loss_curve.png, alphazero_curve.png
```
