# Mô Tả Chi Tiết Hệ Thống, Kiến Trúc Mô Hình & Thuật Toán — DeepChess

Tài liệu này mô tả toàn diện cách hệ thống cờ vua trí tuệ nhân tạo **DeepChess (Chess Analytics)** vận hành từ đầu đến cuối (end-to-end): kiến trúc phần mềm, luồng dữ liệu, biểu diễn bàn cờ, kiến trúc mạng nơ-ron **Policy–Value Network**, quy trình huấn luyện trên GPU và **ba thuật toán suy luận/tìm kiếm nước đi thuần Deep Learning** (không dùng Minimax, cắt tỉa Alpha–Beta hay bảng điểm giá trị quân thủ công).

---

## 1. Tổng quan hệ thống & Triết lý thiết kế

Hệ thống được xây dựng theo kiến trúc **Client–Server thống nhất trên một cổng (`http://127.0.0.1:8001`)**, tách bạch rõ ràng giữa tầng giao diện (React) và tầng xử lý AI/luật cờ (FastAPI + PyTorch):

```mermaid
flowchart LR
    subgraph FE["Frontend — React 19 + TypeScript + Tailwind CSS 4"]
        P1["Play<br/>(Batched MCTS cố định mạnh nhất<br/>+ Click hiện nước hợp lệ)"]
        P2["History<br/>(Replay + PGN + Learn from Wins)"]
        P3["Analyze<br/>(Top-K + Value Bar + Reset)"]
        P4["Train<br/>(Job nền + Biểu đồ + Resume)"]
        P5["Model<br/>(SE-ResNet + Checkpoint Switch)"]
    end

    subgraph BE["Backend — FastAPI + Uvicorn (:8001)"]
        API["REST API (/api/*)<br/>+ Static Web (web/dist)"]
        MS["ModelService<br/>(+ Learn from Wins)"]
        MCTS["Batched PolicyValueMCTS<br/>(PUCT + Virtual Loss + FPU<br/>+ Mate Solver + Tree Reuse)"]
        TM["TrainingManager & AlphaZero RL"]
        GHS["GameHistoryStore"]
        BOT["Lichess Bot API<br/>(scripts/lichess_bot.py)"]
        CH["python-chess<br/>(Luật cờ & Masking)"]
    end

    subgraph CORE["AI Model & Storage"]
        NET["ChessPolicyValueNet (SE-ResNet)<br/>(192 kênh × 12 SE-ResBlocks<br/>8.702.119 tham số)"]
        CKPT["checkpoints/best.pt (Val Top-1 47.97%)<br/>alphazero_best.pt / history_finetuned.pt"]
        DATA["data/raw/lichess_2015-01.pgn.zst<br/>(150.000 ván Elo >= 2000)"]
        OUT["outputs/history.json · loss_curve.png<br/>alphazero_history.json · games_history.json"]
    end

    FE <-->|"HTTP REST JSON"| API
    API --> MS
    API --> TM
    API --> GHS
    MS --> MCTS
    BOT --> MCTS
    MS --> CH
    MCTS --> NET
    NET <--> CKPT
    TM --> DATA
    TM --> OUT
    GHS <--> OUT
```

### Nguyên tắc học thuật cốt lõi
- **100% thuần Policy–Value Deep Learning:** Mọi quyết định chọn nước và đánh giá thế cờ chỉ dựa vào 2 đầu ra của mạng `ChessPolicyValueNet` (`Policy` và `Value`) kết hợp luật cờ hợp lệ của `python-chess`.
- **Không dùng kỹ thuật tìm kiếm/heuristic cổ điển:** Tuyệt đối không sử dụng thuật toán Minimax, cắt tỉa Alpha–Beta, hay bảng điểm giá trị quân viết tay (như Tốt = 1, Hậu = 9).

---

## 2. Luồng hoạt động của hệ thống

### 2.1. Luồng xử lý một nước đi trực tiếp trên Web (`PlayPage`)

```mermaid
sequenceDiagram
    actor U as Người chơi (Browser)
    participant UI as React PlayPage
    participant API as FastAPI (/api/move)
    participant MS as ModelService
    participant ENG as PolicyValueEngine / MCTS
    participant NET as ChessPolicyValueNet
    participant GHS as GameHistoryStore (/api/games)

    U->>UI: Kéo thả quân cờ (vd: e2 → e4)
    UI->>UI: Kiểm tra nước hợp lệ & cập nhật FEN
    UI->>API: POST /api/move {fen, last_move, temperature, lookahead, mcts_simulations}
    API->>MS: best_move(...)
    MS->>MS: Dựng chess.Board(fen), kiểm tra trạng thái hợp lệ
    MS->>ENG: select_move_with_value(board, last_move, ...)
    alt mcts_simulations > 0 (Mặc định: 64)
        ENG->>NET: Chạy cây MCTS PUCT (Selection → Expand/Eval → Backprop)
    else lookahead >= 1
        ENG->>NET: Smart Lookahead 1-ply (Mate-in-1, tránh tự sát, batch Value)
    else Policy-only
        ENG->>NET: 1 lượt forward (Masked Softmax trên Policy logits)
    end
    NET-->>ENG: (policy_probs, value)
    ENG-->>MS: (best_move, estimated_value)
    MS-->>API: {move_uci, move_san, value, fen_after, game_over, result}
    API-->>UI: JSON Response
    UI->>U: Di chuyển quân AI & cập nhật thanh Value
    opt Khi ván đấu kết thúc hoặc đầu hàng
        UI->>GHS: POST /api/games (lưu tự động vào outputs/games_history.json)
    end
```

### 2.2. Năm màn hình chức năng của Website (`web/src/pages/`)

| Màn hình | Tệp nguồn | Chức năng chính |
|---|---|---|
| **Play** | `PlayPage.tsx` | Đấu trực tiếp với AI; chọn phe (Trắng/Đen), chỉnh `Creativity (temperature)`, chọn **Search mode** (`Policy` · `1-ply` · `MCTS`, mặc định `MCTS`), chỉnh thanh trượt `MCTS simulations` (`16–160`, mặc định `64`), tự động lưu ván vào lịch sử khi hết trận hoặc đầu hàng (`Saved to history`) kèm nút `Save` thủ công. |
| **History** | `HistoryPage.tsx` | Thống kê tổng số ván & tỷ lệ Thắng/Hòa/Thua, lọc kết quả, bàn cờ **Replay tương tác** (nút tua, phím mũi tên, tự động phát Auto-play, nhấn vào nước đi), sao chép PGN (`Copy PGN`) và nút **Analyze position** chuyển thẳng FEN thế cờ bất kỳ sang trang `Analyze`. |
| **Analyze** | `AnalyzePage.tsx` | Nhận chuỗi FEN nhập tay hoặc từ `History`, gọi `POST /api/analyze` để hiển thị danh sách Top-K nước đi kèm xác suất Policy, vẽ mũi tên gợi ý và thanh đánh giá Value. |
| **Train** | `TrainPage.tsx` | Khởi chạy huấn luyện nền trên server (`POST /api/train`), theo dõi tiến độ từng epoch (`GET /api/train/status`), dừng an toàn (`POST /api/train/stop`) và vẽ biểu đồ Loss/Accuracy (`GET /api/history`). |
| **Model** | `ModelPage.tsx` | Hiển thị kiến trúc mô hình đang nạp (**SE-ResNet `192 × 12`**, `8.702.119` tham số, `use_se=True`, Epoch 10, `Val Top-1 = 47.97%`, `Val Top-3 = 75.99%`), liệt kê danh sách checkpoint và chuyển đổi/nạp nóng tức thì. |

### 2.3. Hệ thống REST API Backend (`src/chess_ai/api/app.py`)

| Nhóm | Endpoint | Vai trò |
|---|---|---|
| **Hệ thống & Model** | `GET /api/health` | Kiểm tra server đang hoạt động. |
| | `GET /api/model` | Thông tin mô hình đang nạp (kiến trúc, số tham số, device, metrics). |
| | `GET /api/checkpoints` | Liệt kê tất cả tệp `.pt` trong `checkpoints/` kèm `.meta.json`. |
| | `POST /api/model/load` | Nạp một checkpoint chỉ định không cần restart server. |
| | `POST /api/model/reload` | Nạp nóng (hot-reload) lại checkpoint mặc định `best.pt`. |
| **Suy luận AI** | `POST /api/analyze` | Trả về `value` và Top-K nước đi hợp lệ cho một FEN. |
| | `POST /api/move` | AI chọn 1 nước đi theo `Policy-only`, `1-ply Lookahead` hoặc `MCTS PUCT`. |
| **Lịch sử ván đấu** | `GET /api/games` | Lấy danh sách các ván đấu đã lưu (mới nhất lên đầu). |
| | `POST /api/games` | Lưu ván đấu mới vào `outputs/games_history.json`. |
| | `DELETE /api/games/{game_id}` | Xóa một ván đấu cụ thể. |
| | `DELETE /api/games` | Xóa toàn bộ lịch sử ván đấu. |
| **Dữ liệu & Huấn luyện** | `GET /api/dataset`, `GET /api/configs` | Thông tin file PGN và cấu hình YAML sẵn có. |
| | `GET /api/history` | Đọc lịch sử huấn luyện `outputs/history.json`. |
| | `POST /api/train`, `GET /api/train/status`, `POST /api/train/stop` | Khởi chạy, giám sát và dừng tiến trình huấn luyện nền qua `TrainingManager`. |

---

## 3. Pipeline dữ liệu & Mã hoá bàn cờ

Mã nguồn: `src/chess_ai/data/dataset.py`, `src/chess_ai/data/encoding.py`.

### 3.1. Thu thập, lọc và tối ưu bộ nhớ
- **Nguồn dữ liệu:** `data/raw/lichess_2015-01.pgn.zst` (~200 MB nén Zstandard, >1,4 triệu ván xếp hạng Lichess — dùng cho bản **`grandmaster`** hiện hành; các mốc thử nghiệm nhẹ trước dùng `lichess_2013-01.pgn.zst`).
- **Giải nén luồng (Streaming):** `_open_text()` tự động đọc trực tiếp `.pgn`, `.gz`, `.bz2`, `.zst` mà không cần giải nén toàn bộ ra ổ đĩa.
- **Điều kiện lọc Elo:** Chỉ bỏ ván khi **cả hai kỳ thủ đều dưới ngưỡng** (`max(Elo_white, Elo_black) >= min_elo`). Ở phiên bản chính thức **`grandmaster`** (`min_elo = 2000`, `max_games = 150000`), hệ thống lọc đúng **150.000 ván cao thủ ≈ `10,4 triệu` thế cờ**.
- **Tối ưu RAM cho hàng triệu mẫu:** Thay vì lưu sẵn tensor `15×8×8` float32 (tốn ~3,84 KB/mẫu), mỗi `Position(game_id, fen, last_move_uci, move_uci, value)` chỉ lưu chuỗi FEN gọn nhẹ + `sys.intern()` cho chuỗi UCI và dựng tensor động trong `ChessDataset.__getitem__()`.

### 3.2. Biểu diễn trạng thái bàn cờ — Tensor `15 × 8 × 8` (`board_to_tensor`)

Mỗi thế cờ được biến đổi thành một tensor `float32` kích thước `(15, 8, 8)`:

| Kênh | Số mặt phẳng | Nội dung biểu diễn |
|---|---|---|
| `0 – 5` | 6 | Vị trí 6 loại quân **Trắng**: Tốt (`P`), Mã (`N`), Tượng (`B`), Xe (`R`), Hậu (`Q`), Vua (`K`). |
| `6 – 11` | 6 | Vị trí 6 loại quân **Đen**: Tốt (`p`), Mã (`n`), Tượng (`b`), Xe (`r`), Hậu (`q`), Vua (`k`). |
| `12` | 1 | **Lượt đi (`Turn`)**: toàn bộ ma trận `8×8` bằng `1.0` nếu đến lượt Trắng, bằng `0.0` nếu đến lượt Đen. |
| `13` | 1 | **Ô xuất phát (`From`)** của nước đi ngay trước đó (`last_move`). |
| `14` | 1 | **Ô đích (`To`)** của nước đi ngay trước đó (`last_move`). |

> Lưu ý: Hai kênh `13–14` cung cấp ngữ cảnh ngắn hạn (nhận diện quân vừa di chuyển hoặc mối đe dọa tức thời). Trên giao diện Web, `PlayPage` luôn gửi `last_move` kèm mỗi request `/api/move` để kích hoạt thực sự 2 kênh này.

### 3.3. Mã hoá nước đi (4.096 lớp) & Legal Move Masking
- **Ánh xạ chỉ số nước đi:**

$$\text{index}(\text{move}) = \text{from\_square} \times 64 + \text{to\_square} \in [0, 4095]$$

- **Che mặt nạ hợp lệ (`legal_moves_mask` + `masked_softmax`):** Vì mạng xuất logits trên cả 4.096 ô cặp, trước khi tính xác suất Softmax ở pha suy luận, mọi vị trí không phải nước đi hợp lệ của thế cờ hiện tại được gán về $-\infty$. Nhờ vậy xác suất nước sai luật luôn bằng `0` tuyệt đối.
- **Nhãn Value theo góc nhìn bên đang đi:** Quy đổi kết quả PGN (`1-0`, `0-1`, `1/2-1/2`) về `+1.0` (bên đang đi thắng), `0.0` (hòa), `-1.0` (bên đang đi thua).

### 3.4. Chống rò rỉ dữ liệu & Tăng cường dữ liệu (Augmentation)
- **Chia theo ván (`split_by_game`, `val_split = 0.05`, `seed = 42`):** Gom toàn bộ thế cờ cùng `game_id` về chung một phía:
  - Tập Train: `28.500` ván → **`1.969.483` thế cờ (`95,02%`)**.
  - Tập Validation: `1.500` ván → **`103.244` thế cờ (`4,98%`)**.
- **Color-Flip Augmentation (`augment = true`):** Trong lúc huấn luyện, với xác suất 50% mỗi mẫu được lật bàn cờ theo trục ngang (hàng `1 ↔ 8`), hoán đổi màu quân Trắng ↔ Đen và ánh xạ lại nước đi tương ứng (`mirror_move`), giúp nhân đôi hiệu dụng dữ liệu và học tính bất biến màu sắc.

---

## 4. Kiến trúc mô hình học sâu — `ChessPolicyValueNet`

Mã nguồn: `src/chess_ai/models/policy_value_net.py`.

Mô hình là một **Mạng nơ-ron tích chập dư đa nhiệm (Multi-Task Residual Network)** lấy cảm hứng trực tiếp từ AlphaZero.

### 4.1. Sơ đồ kiến trúc

```mermaid
flowchart TD
    IN["Input Tensor<br/>(B, 15, 8, 8)"] --> STEM["Stem<br/>Conv2d(15 → 128, 3×3, pad=1, bias=False)<br/>+ BatchNorm2d(128) + ReLU"]
    STEM --> RES["Residual Tower (8 × ResidualBlock)<br/>Mỗi khối: Conv3×3(128) → BN → ReLU<br/>→ Conv3×3(128) → BN → (+ Skip) → ReLU"]

    RES --> PH1["Policy Conv<br/>Conv2d(128 → 2, 1×1) + BN(2) + ReLU<br/>Output: (B, 2, 8, 8)"]
    PH1 --> PH2["Flatten → (B, 128)<br/>Linear(128 → 4096)"]
    PH2 --> POUT["Policy Logits<br/>(B, 4096)"]

    RES --> VH1["Value Conv<br/>Conv2d(128 → 1, 1×1) + BN(1) + ReLU<br/>Output: (B, 1, 8, 8)"]
    VH1 --> VH2["Flatten → (B, 64)<br/>Linear(64 → 64) + ReLU<br/>Linear(64 → 1) + Tanh"]
    VH2 --> VOUT["Value Scalar<br/>(B, 1) ∈ [-1, 1]"]
```

### 4.2. Chi tiết từng tầng & Phân bổ tham số (Cấu hình chính thức `128 × 8`)

| Thành phần | Các lớp bên trong | Kích thước đầu ra | Số tham số |
|---|---|---|---:|
| **Stem** | `Conv2d(15→128, 3×3, bias=False)` + `BN(128)` + `ReLU` | `(B, 128, 8, 8)` | `17.536` |
| **8 × ResidualBlock** | Mỗi khối gồm 2 × (`Conv2d(128→128, 3×3, bias=False)` + `BN(128)`) + Skip Connection (`out = ReLU(F(x) + x)`) | `(B, 128, 8, 8)` | `2.363.392` |
| **Policy Head** | `Conv2d(128→2, 1×1, bias=False)` + `BN(2)` + `ReLU` → `Flatten(128)` → `Linear(128→4096)` | `(B, 4096)` | `528.644` |
| **Value Head** | `Conv2d(128→1, 1×1, bias=False)` + `BN(1)` + `ReLU` → `Flatten(64)` → `Linear(64→64)` + `ReLU` → `Linear(64→1)` + `tanh` | `(B, 1)` | `4.355` |
| **Tổng cộng** | **`ChessPolicyValueNet(channels=192, num_res_blocks=12, use_se=True)`** | **2 đầu ra song song** | **`8.702.119`** |

### 4.3. Tại sao chọn ResNet đa nhiệm?
1. **Cấu trúc không gian 2D tự nhiên:** Bàn cờ `8×8` là ma trận không gian; chồng 8 khối Residual (16 tầng `Conv 3×3`) cho trường tiếp nhận (receptive field) phủ trọn toàn bàn cờ, nắm bắt được quan hệ xa như đường chéo tượng, cột mở xe và cấu trúc an toàn vua.
2. **Kết nối tắt (Skip Connection):** Công thức $y = \text{ReLU}(F(x) + x)$ giúp gradient truyền thẳng qua 16 tầng tích chập mà không bị triệt tiêu (vanishing gradient).
3. **Chia sẻ biểu diễn (Multi-Task Learning):** Nhánh Policy học "nước đi hay" còn nhánh Value học "thế cờ thắng/thua"; việc cùng cập nhật thân mạng ResNet giúp biểu diễn đặc trưng vừa giàu tính chiến thuật ngắn hạn vừa phản ánh lợi thế chiến lược dài hạn.

---

## 5. Thuật toán huấn luyện & Tối ưu hoá

Mã nguồn: `src/chess_ai/training/trainer.py`, `train_colab.ipynb`.

### 5.1. Hàm mất mát đa nhiệm
Với mỗi batch gồm $N = 512$ thế cờ, mạng tối ưu đồng thời hai hàm mất mát:

$$L_{\text{policy}} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{\exp(z_{i, y_i})}{\sum_{c=0}^{4095} \exp(z_{i, c})} \quad (\text{Cross-Entropy Loss})$$

$$L_{\text{value}} = \frac{1}{N}\sum_{i=1}^{N} (\hat{v}_i - v_i)^2 \quad (\text{Mean Squared Error})$$

$$L_{\text{total}} = L_{\text{policy}} + \lambda \cdot L_{\text{value}}, \quad \text{với } \lambda = 1.0$$

> Việc nâng $\lambda$ từ `0.5` (bản CPU cũ) lên **`1.0`** (bản Colab GPU chính thức) giúp nhánh Value Head nhận lực kéo gradient mạnh hơn, đánh giá lợi thế thế cờ chính xác hơn để phục vụ trực tiếp cho tìm kiếm 1-ply Lookahead và MCTS.

### 5.2. Các kỹ thuật tối ưu hóa khi huấn luyện
- **Optimizer:** `Adam(lr=1e-3, weight_decay=1e-4)` (L2 regularization giảm overfitting).
- **LR Scheduler:** `CosineAnnealingLR` giảm mịn learning rate theo đường cong cosin qua các epoch.
- **AMP (Automatic Mixed Precision — FP16/FP32):** Dùng `torch.amp.autocast("cuda")` + `GradScaler` trên Google Colab **NVIDIA Tesla T4 GPU**, tăng tốc ~2× và cho phép `batch_size = 512`.
- **Gradient Clipping:** Giới hạn chuẩn $\ell_2$ của gradient tại `1.0` (`clip_grad_norm_`) tránh bùng nổ gradient.
- **Early Stopping & Checkpointing:** Lưu `best.pt` + `best.pt.meta.json` mỗi khi `Val Loss` đạt mức thấp mới (`patience = 4`).

### 5.3. Kết quả huấn luyện thực tế (So sánh Baseline CPU vs Bản chính thức Colab GPU)

| Phiên bản | Dữ liệu | Kiến trúc | Val Loss | Val Top-1 | Val Top-3 | Val MAE | Chênh Train–Val Top-1 |
|---|---|---|---:|---:|---:|---:|---:|
| Cơ sở (CPU, 8 Epochs, $\lambda=0.5$) | 3.000 ván (`201.807` thế cờ) | `64 × 6` (`985.479` params) | `3.418` | `26.20%` | `47.20%` | `0.810` | `9.0%` *(overfit nhẹ)* |
| `fast_strong` (Colab T4 GPU, 4 Epochs, $\lambda=1.0$) | 30.000 ván (`2.072.727` thế cờ) | `128 × 8` (`2.913.927` params) | `3.104` | `37.52%` | `62.92%` | `0.813` | `0.19%` |
| `max_power` (Colab Pro, 6 Epochs, $\lambda=1.0$) | 100.000 ván Elo ≥ 1500 | `128 × 10` (`3.504.775` params) | `2.693` | `43.46%` | `71.03%` | `0.789` | `< 0.5%` |
| **`grandmaster` (Hiện hành · L4 GPU, 10 Epochs, $\lambda=1.0$)** | **150.000 ván Elo ≥ 2000 (~10,4M thế cờ)** | **SE-ResNet `192 × 12` (`8.702.119` params)** | **`2.467`** | **`47.97%`** | **`75.99%`** | **`0.793`** | **`0.55%` *(không overfit)*** |

- **Khai cuộc thế cờ ban đầu:** `e4 (58.6%)`, `d4 (19.2%)`, `e3 (6.3%)`, `g3 (3.2%)`, `c4 (2.7%)`.
- **Kiểm chứng đơn điệu Value Head:** Hơn 1 Hậu (`+0.116`) > Thế khởi đầu (`+0.050`) > Kém 1 Hậu (`-0.007`).

---

## 6. Ba thuật toán suy luận & tìm kiếm nước đi (Thuần Policy–Value)

Mã nguồn: `src/chess_ai/evaluation/predict.py`, `src/chess_ai/evaluation/mcts.py`.

### 6.1. Chế độ 1 — `Policy-only` (`lookahead = 0, mcts_simulations = 0`)
- Chạy **1 lượt forward** duy nhất qua `ChessPolicyValueNet` và áp dụng `masked_softmax` lên 4.096 logits.
- Nếu `temperature <= 0`: chọn nước đi tham lam $a^* = \arg\max_a P(a \mid s)$.
- Nếu `temperature > 0`: lấy mẫu ngẫu nhiên có kiểm soát theo phân phối điều chỉnh nhiệt độ:

$$P_T(a \mid s) = \frac{P(a \mid s)^{1/T}}{\sum_{a'} P(a' \mid s)^{1/T}}$$

- **Đặc điểm:** Cực nhanh (`~4.7 ms`/nước trên CPU), chơi khai cuộc tự nhiên nhưng không nhìn trước biến số nên dễ bỏ lỡ chiếu hết 1 nước hoặc mắc bẫy chiến thuật.

### 6.2. Chế độ 2 — `Smart Lookahead (1-ply)` (`lookahead = 1, mcts_simulations = 0`)
Thực hiện 4 bước trong `PolicyValueEngine.select_move_with_value()`:
1. **Phát hiện Mate-in-1:** Duyệt nhanh mọi nước hợp lệ (`_find_mate_in_one`); nếu có nước chiếu hết ngay lập tức → chọn ngay và trả `value = +1.0`.
2. **Lọc Top-K ứng viên:** Chọn tối đa `top_k = 10` nước đi hợp lệ có xác suất Policy cao nhất.
3. **Đánh giá 1 nước tiếp theo theo batch (1 lần gọi mạng duy nhất):** Với từng ứng viên $a_i$, đẩy thử lên bàn cờ sang trạng thái $s'_i$:
   - Nếu $s'_i$ hòa cờ → $v_{\text{ta}}(a_i) = 0.0$.
   - Nếu ở $s'_i$ đối thủ có nước chiếu hết ngay (`_find_mate_in_one(s'_i)`) → đánh dấu `is_blunder = True`, $v_{\text{ta}}(a_i) = -1.0$ (tự động loại khỏi tập chọn nếu còn nước an toàn).
   - Ngược lại, gom tensor `board_to_tensor(s'_i, last_move=a_i)` thành 1 batch, đưa qua `model(batch)` lấy $v_{\text{đối thủ}}$ rồi đảo dấu $v_{\text{ta}}(a_i) = -v_{\text{đối thủ}}$.
4. **Hợp nhất điểm Policy + Value:**

$$\text{score}(a_i) = 0.55 \cdot \frac{v_{\text{ta}}(a_i) + 1}{2} + 0.45 \cdot \tilde{p}(a_i)$$

   (với $\tilde{p}(a_i)$ là xác suất Policy chuẩn hóa lại trên nhóm ứng viên an toàn). Chọn `argmax` khi $T=0$ hoặc lấy mẫu Softmax khi $T>0$.

### 6.3. Chế độ 3 — `MCTS (PUCT kiểu AlphaZero)` (`mcts_simulations > 0`, mặc định `64` trên Web)

Cài đặt trong lớp `PolicyValueMCTS` (`src/chess_ai/evaluation/mcts.py`). Mỗi nút `_MCTSNode` lưu: xác suất tiên nghiệm `prior` $P(s,a)$, số lượt thăm `visit_count` $N(s,a)$, tổng giá trị `value_sum` $W(s,a)$ (theo góc nhìn nút cha, nên $Q(s,a) = W(s,a) / N(s,a)$ dùng trực tiếp không cần đảo dấu lại).

Trước khi chạy cây, hệ thống kiểm tra nhanh Mate-in-1 để kết thúc tức thì nếu có. Sau đó lặp lại `num_simulations` vòng (tùy chỉnh `16–160` trên giao diện Web), mỗi vòng gồm **4 pha**:

1. **Pha 1 — Selection (Chọn nhánh từ gốc xuống lá):**
   Đi xuống cây theo công thức **PUCT** (cân bằng giữa khai thác nhánh mạnh $Q$ và khám phá nhánh tiềm năng $P$ ít thăm):

$$a^* = \arg\max_{a} \left[ Q(s, a) + c_{\text{puct}} \cdot P(s, a) \cdot \frac{\sqrt{N(s)}}{1 + N(s, a)} \right], \quad c_{\text{puct}} = 1.5$$

2. **Pha 2 & 3 — Expansion & Evaluation (Mở rộng & Đánh giá nút lá):**
   - Nếu nút lá là trạng thái kết thúc thực tế: trả `-1.0` nếu bị chiếu bí, `0.0` nếu hòa.
   - Nếu là nút bên trong cây (`not is_root`) và bên đang đi có nước chiếu hết ngay (`_find_mate_in_one_fast`): trả `+1.0` (nhờ đó MCTS nhìn xuyên nhiều ply để phát hiện **Mate-in-2** bắt buộc như `Rd8+ Rxd8 Rxd8#`!).
   - Tra **Transposition Eval Cache** theo khóa `(board.epd(), last_move_uci)` để tránh chạy mạng lặp lại trên cùng một thế cờ. Nếu chưa có trong cache, gọi `engine.evaluate(board, last_move)` lấy `(probs, value)`.
   - Tạo nút con cho tối đa `max_children = 24` nước hợp lệ có xác suất Policy cao nhất (khi phong cấp ưu tiên phong Hậu), chuẩn hóa lại tổng `prior = 1.0`.

3. **Pha 4 — Backpropagation (Lan truyền ngược):**
   Cập nhật ngược từ nút lá lên gốc dọc theo `path`, **đảo dấu giá trị ở mỗi tầng** vì lượt đi luân phiên giữa hai bên:
   `node.visit_count += 1`, `node.value_sum += value`, `value = -value`.

4. **Chọn nước cuối cùng tại nút gốc:**
   - Khi `temperature <= 0`: chọn nước có `(visit_count, q_value, prior)` lớn nhất.
   - Khi `temperature > 0`: lấy mẫu theo phân phối lượt thăm $\pi(a) \propto N(s, a)^{1/T}$ (tính trong log-space để ổn định số học khi $T$ nhỏ).

### 6.4. So sánh thực nghiệm 3 chế độ suy luận (trên checkpoint `best.pt` mới nhất)

| Chế độ suy luận | 10 ván vs Random Bot | Điểm (Score) | Độ trễ TB (CPU) | Năng lực chiến thuật |
|---|---|---:|---:|---|
| **Policy-only** (`lookahead=0`) | `W=6, D=4, L=0` | `80.0%` | `~4.7 ms` | Phản xạ tức thì theo trực giác Policy, có thể hòa lặp nước |
| **Smart Lookahead** (`1-ply`) | `W=10, D=0, L=0` | **`100.0%`** | `~27.3 ms` | Giải 100% Mate-in-1, tránh tự sát Mate-in-1 |
| **MCTS PUCT** (`48–64 sims`) | `W=10, D=0, L=0` | **`100.0%`** | `~404 ms` *(64 sims)* | Tìm kiếm sâu 2–4+ ply thuần Policy–Value, giải được **Mate-in-2** |

---

## 7. Độ tin cậy & Kiểm thử tự động

Toàn bộ các thành phần cốt lõi đều được bao phủ bởi **29 kiểm thử tự động (`pytest -q` → 29/29 passed)** cùng kiểm tra tĩnh Frontend (`tsc --noEmit`, `npm run build`):

- `tests/test_encoding.py`: Kiểm thử `board_to_tensor` (`15×8×8`), mã hóa/giải mã 4.096 lớp, `legal_moves_mask`, phép đối xứng màu.
- `tests/test_dataset.py`: Kiểm thử đọc PGN, gán nhãn Value theo bên đi và xác minh `split_by_game` không rò rỉ dữ liệu.
- `tests/test_model.py`: Kiểm thử forward/output shape của `ChessPolicyValueNet`, `Smart Lookahead` tìm Mate-in-1 & tránh tự sát Mate-in-1, và `MCTS PUCT` giải Mate-in-1 lẫn **Mate-in-2 bắt buộc (`Rd8+ Rxd8 Rxd8#`)**.
- `tests/test_api.py`: Kiểm thử toàn bộ REST API FastAPI, gồm `/api/move` với `last_move`, `lookahead`, `mcts_simulations` và vòng đời CRUD `/api/games` của `GameHistoryStore`.
