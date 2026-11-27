# Deep Learning cho Cờ vua — Policy & Value Network (PyTorch)

Dự án học có giám sát (**supervised learning**) xây dựng một mạng **Policy–Value**
bằng **PyTorch** cho cờ vua, chạy trên **Python 3.12**. Mạng nhận thế cờ và dự đoán:

- **Policy** – nước đi tốt nhất (phân phối xác suất trên 4096 nước đi `ô_đi → ô_đến`).
- **Value** – đánh giá thế cờ trong khoảng `[-1, 1]` theo góc nhìn bên đang đi.

Huấn luyện từ dữ liệu ván đấu con người (`.pgn`, có thể nén `.gz/.bz2/.zst`) như các
bản dump của **Lichess**. Sau khi huấn luyện có thể đo độ chính xác dự đoán nước đi
(top-1/top-3) và cho máy đấu với **random** hoặc **Stockfish**.

> 📖 **Hướng dẫn chi tiết từng bước (tiếng Việt): [`docs/HUONG_DAN.md`](docs/HUONG_DAN.md)**
>
> 📄 **Báo cáo đồ án 4 chương (tiếng Việt): [`docs/BAO_CAO_DO_AN.md`](docs/BAO_CAO_DO_AN.md)**

---

## ⚡ Bắt đầu nhanh

```powershell
# 1. Cài phụ thuộc (Python 3.12)
python -m pip install -r requirements.txt

# 2. Kiểm thử (18 test: biểu diễn bàn cờ, mô hình, dataset)
python -m pytest -q

# 3. Huấn luyện nhanh trên dữ liệu mẫu đi kèm (chỉ vài giây)
python scripts/train.py --set train.epochs=5 model.channels=64 model.num_res_blocks=4

# 4. Xem mô hình dự đoán nước đi cho thế cờ xuất phát
python scripts/predict.py --checkpoint checkpoints/best.pt --top-k 5

# 5. Cho máy đấu với đối thủ ngẫu nhiên
python scripts/play.py --checkpoint checkpoints/best.pt --vs random --games 10
```

---

## 🖥️ Web UI (React + TypeScript + Tailwind)

Giao diện web để chơi, phân tích và huấn luyện, giao tiếp với backend FastAPI.

```powershell
# 1. Cài phụ thuộc Python cho API (một lần)
python -m pip install fastapi "uvicorn[standard]"

# 2. Cài phụ thuộc frontend
cd web; npm install; cd ..

# 3a. Chế độ phát triển: chạy backend + frontend riêng (hot reload)
python scripts/serve.py            # terminal 1 -> http://127.0.0.1:8000
cd web; npm run dev                # terminal 2 -> http://127.0.0.1:5173

# 3b. Hoặc build tĩnh rồi chỉ chạy backend (1 cổng duy nhất)
cd web; npm run build; cd ..
python scripts/serve.py            # mở http://127.0.0.1:8000
```

Bốn màn hình: **Play** (đấu với model, chọn màu, độ "sáng tạo"), **Analyze**
(top-k nước đi + value, thanh đánh giá), **Train** (chạy huấn luyện và xem biểu
đồ loss/top-1 trực tiếp), **Model** (thông tin checkpoint, kiến trúc, dataset).

> Trước khi dùng UI, hãy huấn luyện một model (`python scripts/train.py`) hoặc dùng
> model đã huấn luyện sẵn từ dữ liệu Lichess (`configs/lichess.yaml`).

---

## 🗂️ Cấu trúc thư mục

```
deep-learning/
├── configs/
│   ├── default.yaml            # Cấu hình mặc định (dữ liệu / mô hình / huấn luyện)
│   └── lichess.yaml            # Cấu hình cho dump Lichess (CPU)
├── data/
│   ├── sample_games.pgn        # 4 ván cờ nổi tiếng (chạy được ngay, không cần tải)
│   ├── raw/                    # Dữ liệu thô tải về (Lichess .pgn.zst…)
│   └── processed/              # (tuỳ chọn) dữ liệu đã xử lý
├── src/chess_ai/               # Mã nguồn chính (package)
│   ├── config.py               # Dataclass cấu hình + đọc YAML + override CLI
│   ├── data/                   # encoding / dataset / download
│   ├── models/                 # policy_value_net.py (ResNet 2 đầu ra)
│   ├── training/               # metrics.py / trainer.py
│   ├── evaluation/             # predict.py / play.py / plots.py
│   ├── api/                    # FastAPI backend: app.py, service.py, training_manager.py
│   └── utils/                  # Seed, chọn device, logging
├── scripts/                    # train, evaluate, predict, play, serve, download…
├── web/                        # 🖥️ React + TypeScript + Tailwind UI (Vite)
├── tests/                      # pytest
├── checkpoints/                # Model lưu lại (.pt)
└── outputs/                    # history.json, biểu đồ, log ván đấu
```

---

## 🧭 Bốn giai đoạn của dự án

| Giai đoạn | Nội dung | Vị trí code |
|-----------|----------|-------------|
| 1. Dữ liệu | Biểu diễn bàn cờ 15 kênh, mã hoá nước đi 4096 lớp, đọc PGN | `src/chess_ai/data/` |
| 2. Mô hình | ResNet với Policy head (4096 logits) & Value head (tanh) | `src/chess_ai/models/` |
| 3. Huấn luyện | Loss = CrossEntropy(policy) + w·MSE(value), Adam + scheduler | `src/chess_ai/training/` |
| 4. Đánh giá | Top-k accuracy, Elo (đấu Stockfish), biểu đồ | `src/chess_ai/evaluation/` |

Kết quả huấn luyện được lưu vào `checkpoints/best.pt`, `outputs/history.json` và
`outputs/loss_curve.png`.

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
