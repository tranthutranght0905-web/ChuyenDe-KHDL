// Client gọi API FastAPI, có kiểu dữ liệu (typed).
//
// ============================================================================
// LUỒNG DỮ LIỆU FRONTEND -> BACKEND
// ============================================================================
//   React (file này)  --HTTP /api/...-->  FastAPI (src/chess_ai/api/app.py)
//                                               │
//                                               ├── ModelService     (suy luận: analyze / move)
//                                               └── TrainingManager  (huấn luyện nền: train)
//
// Chế độ dev: Vite proxy "/api" sang http://127.0.0.1:8001
//             (cấu hình trong web/vite.config.ts), nên fetch chỉ cần dùng
//             đường dẫn tương đối "/api/..." là đủ.
// Chế độ build: FastAPI phục vụ luôn thư mục web/dist trên cùng cổng
//             -> frontend và API cùng origin, không cần proxy.
//
// Mọi type dưới đây phản chiếu đúng các Pydantic model trong
// src/chess_ai/api/schemas.py. Nếu backend đổi field, phải sửa cả hai nơi.

// Một nước đi trong kết quả phân tích của /api/analyze.
export type MoveInfo = {
  uci: string // nước đi dạng UCI, ví dụ "e2e4"
  san: string // ký hiệu SAN, ví dụ "e4"
  prob: number // xác suất model gán cho nước này (0..1)
  from_square: string // ô xuất phát, ví dụ "e2"
  to_square: string // ô đích, ví dụ "e4"
  promotion: string | null // "q"/"r"/"b"/"n" nếu là nước phong cấp
}

// Kết quả POST /api/analyze:
//   value  = đánh giá thế cờ trong [-1, 1] THEO GÓC NHÌN BÊN ĐANG ĐI
//            (+1 thắng, 0 cân bằng, -1 thua)
//   moves  = top-k nước đi, sắp giảm dần theo xác suất
export type AnalyzeResponse = {
  fen: string
  turn: 'white' | 'black'
  value: number
  moves: MoveInfo[]
}

// Kết quả POST /api/move (AI chọn MỘT nước để đi).
// value là đánh giá thế cờ TRƯỚC khi đi, theo bên đang đi.
export type MoveResponse = { uci: string; san: string; value: number }

// Các chỉ số của một epoch (train hoặc val), khớp EpochMetrics bên Python:
//   loss        = policy_loss + 0.5 * value_loss
//   top1/top3   = tỉ lệ nước đi thật nằm trong 1 / 3 gợi ý đầu (0..1)
//   value_mae   = sai số tuyệt đối trung bình của Value
export type Metrics = {
  loss: number
  policy_loss: number
  value_loss: number
  top1: number
  top3: number
  value_mae: number
}

// Một dòng trong history.json: {"epoch": 1, "train": {...}, "val": {...}}
export type EpochEntry = { epoch: number; train: Metrics; val: Metrics }

// Thông tin model đang nạp trong bộ nhớ backend (GET /api/model).
export type ModelInfo = {
  loaded: boolean
  checkpoint: string | null // tên file, ví dụ "best.pt"
  parameters: number | null // số tham số huấn luyện được
  device: string // "cpu" hoặc "cuda"
  architecture: Record<string, unknown> | null // channels, num_res_blocks, ...
  epoch: number | null // epoch đã train
  metrics: Metrics | null // metrics của epoch đó
}

// Một file checkpoint trong thư mục checkpoints/ (GET /api/checkpoints).
export type CheckpointInfo = {
  name: string
  path: string // đường dẫn tương đối từ gốc dự án
  epoch: number | null
  best_val_loss: number | null
  metrics: Metrics | null
  size_bytes: number
  mtime: number // thời điểm sửa file (unix timestamp)
}

// Trạng thái job huấn luyện (GET /api/train/status).
//   message: idle | starting | training | stopping | finished | error
export type TrainStatus = {
  running: boolean
  message: string
  epoch: number // số epoch đã hoàn thành
  total_epochs: number
  error: string | null
  config: unknown
  latest: Metrics | null // metrics val của epoch gần nhất
  history: EpochEntry[] // toàn bộ lịch sử của job hiện tại
}

// Thông tin dữ liệu PGN đang có (GET /api/dataset).
export type DatasetInfo = {
  pgn_path: string
  exists: boolean
  size_bytes: number
  default_checkpoints: string[]
}

export type GameResult = 'win' | 'loss' | 'draw' | 'unfinished'

export type GameRecordCreate = {
  player_color: 'white' | 'black'
  result: GameResult
  termination: string
  moves: string[]
  pgn: string
  final_fen: string
  checkpoint: string | null
  temperature: number
}

export type GameRecord = GameRecordCreate & {
  id: string
  created_at: string
  plies: number
}

export type LearnHistoryResponse = {
  games_used: number
  winning_moves: number
  epochs: number
  initial_loss: number
  final_loss: number
  checkpoint: string
  elapsed_sec: number
}

// Hàm fetch dùng chung cho mọi endpoint.
// - Luôn gửi header JSON.
// - Nếu HTTP status không OK: cố đọc {"detail": "..."} do FastAPI trả về
//   (ví dụ "No model loaded...") rồi ném Error với thông điệp dễ hiểu.
// - Nếu OK: parse JSON và trả về đúng kiểu T.
async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  })
  if (!res.ok) {
    // Mặc định hiển thị mã lỗi HTTP.
    let detail = `${res.status} ${res.statusText}`
    try {
      // FastAPI đặt thông điệp lỗi trong field "detail".
      const body = (await res.json()) as { detail?: string }
      if (body?.detail) detail = body.detail
    } catch {
      /* body không phải JSON -> giữ nguyên mã lỗi mặc định */
    }
    throw new Error(detail)
  }
  return (await res.json()) as T
}

// Danh sách endpoint mà UI dùng. Mỗi hàm trả Promise<T> tương ứng.
export const api = {
  // --- Health & model ------------------------------------------------------
  health: () => request<{ status: string }>('/api/health'),

  // Thông tin model đang nạp (được App.tsx poll mỗi 6 giây).
  model: () => request<ModelInfo>('/api/model'),

  // Liệt kê các checkpoint kèm metadata (epoch, val loss, metrics).
  checkpoints: () => request<CheckpointInfo[]>('/api/checkpoints'),

  // Nạp một checkpoint cụ thể vào bộ nhớ backend.
  loadModel: (checkpoint: string) =>
    request<ModelInfo>('/api/model/load', {
      method: 'POST',
      body: JSON.stringify({ checkpoint }),
    }),

  // Nạp lại checkpoint mặc định (best.pt).
  reloadModel: () => request<ModelInfo>('/api/model/reload', { method: 'POST' }),

  // --- Suy luận ------------------------------------------------------------
  // Phân tích thế cờ: trả top-k nước + value.
  // top_k mặc định 5, backend giới hạn trong 1..20.
  analyze: (fen: string, topK = 5) =>
    request<AnalyzeResponse>('/api/analyze', {
      method: 'POST',
      body: JSON.stringify({ fen, top_k: topK }),
    }),

  // Nhờ AI chọn một nước đi.
  // temperature = 0 -> greedy (chắc chắn); > 0 -> lấy mẫu ngẫu nhiên có kiểm soát.
  // lastMove -> nước vừa đi (UCI) cho kênh 13-14.
  // mctsSimulations > 0 -> MCTS PUCT thuần Policy-Value (ưu tiên hơn lookahead).
  move: (
    fen: string,
    temperature = 0,
    options?: {
      lastMove?: string | null
      lookahead?: number
      mctsSimulations?: number
      maxTimeSec?: number | null
    },
  ) =>
    request<MoveResponse>('/api/move', {
      method: 'POST',
      body: JSON.stringify({
        fen,
        temperature,
        last_move: options?.lastMove ?? null,
        lookahead: options?.lookahead ?? 1,
        mcts_simulations: options?.mctsSimulations ?? 0,
        max_time_sec: options?.maxTimeSec ?? 0.12,
      }),
    }),

  // --- Dữ liệu & lịch sử ---------------------------------------------------
  dataset: () => request<DatasetInfo>('/api/dataset'),

  // Đọc outputs/history.json (lịch sử của lần train gần nhất trên đĩa).
  history: () => request<EpochEntry[]>('/api/history'),

  // --- Huấn luyện ----------------------------------------------------------
  // Bắt đầu job nền. overrides có cấu trúc giống file YAML, ví dụ:
  //   { data: { pgn_path: "...", max_games: 100000 },
  //     model: { channels: 64 },
  //     train: { epochs: 3 } }
  // Backend trộn overrides lên config (mặc định configs/default.yaml).
  train: (overrides: Record<string, unknown>, config?: string) =>
    request<TrainStatus>('/api/train', {
      method: 'POST',
      body: JSON.stringify({ config: config ?? null, overrides }),
    }),

  // Poll tiến độ job (TrainPage gọi mỗi 2,5 giây).
  trainStatus: () => request<TrainStatus>('/api/train/status'),

  // Yêu cầu dừng; Trainer sẽ dừng ở đầu epoch kế tiếp.
  stopTrain: () => request<TrainStatus>('/api/train/stop', { method: 'POST' }),

  // --- Lịch sử các ván đấu -------------------------------------------------
  games: () => request<GameRecord[]>('/api/games'),

  saveGame: (payload: GameRecordCreate) =>
    request<GameRecord>('/api/games', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  deleteGame: (id: string) =>
    request<{ deleted: boolean; id: string }>(`/api/games/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),

  clearGames: () =>
    request<{ deleted_count: number }>('/api/games', {
      method: 'DELETE',
    }),

  learnFromHistory: (epochs = 2, lr = 5e-5) =>
    request<LearnHistoryResponse>('/api/games/learn', {
      method: 'POST',
      body: JSON.stringify({ epochs, lr }),
    }),
}
