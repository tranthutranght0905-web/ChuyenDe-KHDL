# Deep Learning cho Cờ vua — Policy & Value Network (PyTorch)

Dự án học có giám sát (**supervised learning**) xây dựng một mạng **Policy–Value**
bằng **PyTorch** cho cờ vua, chạy trên **Python 3.12**. Mạng nhận thế cờ và dự đoán:

- **Policy** – nước đi tốt nhất (phân phối xác suất trên 4096 nước đi `ô_đi → ô_đến`).
- **Value** – đánh giá thế cờ trong khoảng `[-1, 1]` theo góc nhìn bên đang đi.

Huấn luyện từ dữ liệu ván đấu con người (`.pgn`, có thể nén `.gz/.bz2/.zst`) như các
bản dump của **Lichess**. Khi suy luận hỗ trợ **3 chế độ thuần Policy–Value** (không
dùng Minimax, không Alpha–Beta, không bảng điểm quân thủ công): **Policy-only**,
**Smart Lookahead (1-ply)** và **MCTS (PUCT kiểu AlphaZero)**.

> 📖 **Hướng dẫn chi tiết từng bước (tiếng Việt): [`docs/HUONG_DAN.md`](docs/HUONG_DAN.md)**
>
> 📄 **Báo cáo đồ án 4 chương (tiếng Việt): [`docs/BAO_CAO_DO_AN.md`](docs/BAO_CAO_DO_AN.md)**
>
> 🎤 **Tài liệu luồng thuyết trình: [`docs/THUYET_TRINH_FLOW.md`](docs/THUYET_TRINH_FLOW.md)**

---

## ⚡ Bắt đầu nhanh

```powershell
# 1. Cài phụ thuộc (Python 3.12)
python -m pip install -r requirements.txt

# 2. Kiểm thử (29 test: biểu diễn bàn cờ, mô hình, Lookahead, MCTS, dataset, API)
python -m pytest -q

# 3. Huấn luyện nhanh trên dữ liệu mẫu đi kèm (chỉ vài giây)
python scripts/train.py --set train.epochs=5 model.channels=64 model.num_res_blocks=4

# 4. Xem mô hình dự đoán nước đi cho thế cờ xuất phát
python scripts/predict.py --checkpoint checkpoints/best.pt --top-k 5

# 5. Cho máy đấu với đối thủ ngẫu nhiên (1-ply Lookahead hoặc MCTS PUCT)
python scripts/play.py --checkpoint checkpoints/best.pt --vs random --games 10 --lookahead 1
python scripts/play.py --checkpoint checkpoints/best.pt --vs random --games 10 --mcts 64
```

---

## 🖥️ Web UI (React + TypeScript + Tailwind)

Giao diện web để chơi, phân tích, xem lại lịch sử ván đấu và huấn luyện, giao tiếp với backend FastAPI (mặc định cổng **`8001`**).

```powershell
# 1. Cài phụ thuộc Python cho API (một lần)
python -m pip install fastapi "uvicorn[standard]"

# 2. Cài phụ thuộc frontend
cd web; npm install; cd ..

# 3a. Chế độ phát triển: chạy backend + frontend riêng (hot reload)
python scripts/serve.py            # terminal 1 -> http://127.0.0.1:8001
cd web; npm run dev                # terminal 2 -> http://localhost:5173

# 3b. Hoặc build tĩnh rồi chỉ chạy backend (1 cổng duy nhất)
cd web; npm run build; cd ..
python scripts/serve.py            # mở http://127.0.0.1:8001
```

Năm màn hình:
- **Play**: đấu với AI, chọn màu Trắng/Đen, chỉnh độ "sáng tạo" (`temperature`), chọn chế độ tìm kiếm (**Policy** / **1-ply** / **MCTS PUCT** + số simulations), tự động lưu ván hoặc bấm **Save** / **Resign**.
- **Analyze**: top-k nước đi kèm xác suất + điểm Value + mũi tên trực quan + nạp FEN bất kỳ.
- **History**: thống kê Thắng/Hoà/Thua, lọc kết quả, phát lại từng nước đi trên bàn cờ (hỗ trợ Auto-play & phím `←/→`), sao chép PGN và gửi thế cờ bất kỳ sang **Analyze**.
- **Train**: cấu hình và chạy huấn luyện nền, xem biểu đồ loss/top-1 trực tiếp.
- **Model**: thông tin checkpoint đang nạp (`2.913.927` tham số, `128×8`, `Val Top-1 = 37,5%`, `Val Top-3 = 62,9%`), chuyển đổi checkpoint và thông tin dataset.

> Để huấn luyện nhanh trên GPU miễn phí (Google Colab / Kaggle), dùng sẵn notebook [`train_colab.ipynb`](train_colab.ipynb) hoặc [`train_kaggle.ipynb`](train_kaggle.ipynb).

---

## 🗂️ Cấu trúc thư mục

```
deep-learning/
├── configs/
│   ├── default.yaml            # Cấu hình mặc định (dữ liệu / mô hình / huấn luyện)
│   └── lichess.yaml            # Cấu hình cho dump Lichess
├── data/
│   ├── sample_games.pgn        # 4 ván cờ nổi tiếng (chạy được ngay, không cần tải)
│   ├── raw/                    # Dữ liệu thô tải về (Lichess .pgn.zst…)
│   └── processed/              # (tuỳ chọn) dữ liệu đã xử lý
├── src/chess_ai/               # Mã nguồn chính (package)
│   ├── config.py               # Dataclass cấu hình + đọc YAML + override CLI
│   ├── data/                   # encoding / dataset / download
│   ├── models/                 # policy_value_net.py (ResNet 2 đầu ra)
│   ├── training/               # metrics.py / trainer.py
│   ├── evaluation/             # predict.py / mcts.py (PUCT) / play.py / plots.py
│   ├── api/                    # FastAPI backend: app.py, service.py, game_history.py, training_manager.py
│   └── utils/                  # Seed, chọn device, logging
├── scripts/                    # train, evaluate, predict, play, serve, download…
├── web/                        # 🖥️ React + TypeScript + Tailwind UI (Vite, 5 trang)
├── tests/                      # pytest (29 tests)
├── train_colab.ipynb           # Notebook huấn luyện trên Google Colab T4 GPU
├── train_kaggle.ipynb          # Notebook huấn luyện trên Kaggle GPU
├── checkpoints/                # Model lưu lại (.pt + .meta.json)
└── outputs/                    # history.json, games_history.json, biểu đồ loss_curve.png
```

---

## 🧭 Bốn giai đoạn của dự án

| Giai đoạn | Nội dung | Vị trí code |
|-----------|----------|-------------|
| 1. Dữ liệu | Biểu diễn bàn cờ 15 kênh, mã hoá nước đi 4096 lớp, đọc PGN, chia theo ván | `src/chess_ai/data/` |
| 2. Mô hình | ResNet với Policy head (4096 logits) & Value head (tanh) | `src/chess_ai/models/` |
| 3. Huấn luyện | Loss = CrossEntropy(policy) + λ·MSE(value), Adam + Cosine LR + AMP | `src/chess_ai/training/` |
| 4. Suy luận & Đánh giá | Top-k accuracy, Smart Lookahead 1-ply, **MCTS (PUCT)**, đấu Random/Stockfish | `src/chess_ai/evaluation/` |

Kết quả mới nhất (Colab T4 GPU · 30.000 ván Elo ≥ 1600 · ResNet `128×8` · 4 epochs): **`Val Top-1 = 37,5%`**, **`Val Top-3 = 62,9%`**, **`Val Loss = 3,104`**, **`Value MAE = 0,813`**, lưu tại `checkpoints/best.pt`, `outputs/history.json` và `outputs/loss_curve.png`.

---

## 📥 Dữ liệu

```powershell
# Dump Lichess nhỏ (2013-01, ~18 MB) — đã tải sẵn trong data/raw/ nếu bạn vừa setup
python scripts/download_data.py --url "https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst" --dest data/raw/lichess_2013-01.pgn.zst

# Huấn luyện với dữ liệu vừa tải
python scripts/train.py --config configs/lichess.yaml
```

## 📦 Phụ thuộc

- **Python**: `torch`, `chess` (python-chess), `numpy`, `tqdm`, `PyYAML`, `matplotlib`, `pytest`.
- **Web API**: `fastapi`, `uvicorn[standard]`.
- **Frontend**: Node.js 20+ và `npm` (React 19, Vite, Tailwind CSS 4, react-chessboard, chess.js, recharts).
- **Tuỳ chọn**: `zstandard` để đọc `.pgn.zst`; **Stockfish** (binary riêng) để đo Elo.

Xem [`docs/HUONG_DAN.md`](docs/HUONG_DAN.md) để biết chi tiết cài đặt, ý nghĩa từng
tham số, cách tải dữ liệu Lichess, chạy web UI và cách mở rộng (MCTS, reinforcement learning).
