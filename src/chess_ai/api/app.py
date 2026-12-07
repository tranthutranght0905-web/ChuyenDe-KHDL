"""FastAPI application factory cho backend của Chess AI.

================================================================================
DANH SÁCH ENDPOINT
================================================================================
Nhóm health / model:
    GET  /api/health              kiểm tra server sống
    GET  /api/model               thông tin model đang nạp
    POST /api/model/load          nạp một checkpoint cụ thể
    POST /api/model/reload        nạp lại checkpoint mặc định (best.pt)
    GET  /api/checkpoints         liệt kê checkpoint + metadata

Nhóm suy luận:
    POST /api/analyze             top-k nước đi + value cho một FEN
    POST /api/move                AI chọn một nước để đi

Nhóm dữ liệu / lịch sử:
    GET  /api/dataset             thông tin file PGN hiện có
    GET  /api/history             lịch sử huấn luyện (outputs/history.json)
    GET  /api/configs             danh sách file cấu hình

Nhóm huấn luyện:
    POST /api/train               bắt đầu job nền
    GET  /api/train/status        tiến độ job
    POST /api/train/stop          yêu cầu dừng

Nếu đã build frontend (``web/dist`` tồn tại), backend phục vụ luôn file tĩnh tại
``/`` — nhờ vậy chỉ cần chạy một cổng duy nhất.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .game_history import GameHistoryStore
from .schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    CheckpointInfo,
    DatasetInfo,
    GameRecord,
    GameRecordCreate,
    LearnHistoryRequest,
    LearnHistoryResponse,
    ModelInfo,
    MoveRequest,
    MoveResponse,
    TrainRequest,
    TrainStatus,
)
from .service import (
    CHECKPOINT_DIR,
    LICHESS_CONFIG,
    OUTPUT_DIR,
    PROJECT_ROOT,
    ModelService,
    NoModelError,
)
from .training_manager import TrainingManager

# Thư mục chứa frontend đã build (npm run build).
WEB_DIST = PROJECT_ROOT / "web" / "dist"


def create_app(games_history_path: Optional[Path] = None) -> FastAPI:
    """Tạo ứng dụng FastAPI với đầy đủ route (và frontend tĩnh nếu có)."""

    app = FastAPI(title="Chess AI API", version="0.1.0")

    # Cho phép Vite dev server (và mọi origin nội bộ) gọi API trong lúc phát triển.
    # Khi chạy production qua cùng một cổng thì CORS không còn cần thiết,
    # nhưng bật vẫn vô hại.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Một ModelService dùng chung cho cả app; tự nạp best.pt nếu có.
    service = ModelService()
    service.try_load_default()

    # Một TrainingManager dùng chung (chỉ 1 job tại một thời điểm).
    manager = TrainingManager(service)

    # Kho lưu lịch sử các ván đấu (outputs/games_history.json).
    games_store = GameHistoryStore(games_history_path or (OUTPUT_DIR / "games_history.json"))

    # ==================================================================
    # HEALTH & MODEL
    # ==================================================================
    @app.get("/api/health")
    def health() -> dict:
        """Endpoint đơn giản để UI kiểm tra backend còn sống."""
        return {"status": "ok"}

    @app.get("/api/model", response_model=ModelInfo)
    def model_info() -> dict:
        """Thông tin model đang nạp: checkpoint, số tham số, device, metrics."""
        return service.info()

    @app.post("/api/model/load", response_model=ModelInfo)
    def model_load(payload: dict) -> dict:
        """Nạp checkpoint theo đường dẫn trong body ``{"checkpoint": "..."}``."""
        checkpoint = payload.get("checkpoint")
        if not checkpoint:
            raise HTTPException(status_code=400, detail="'checkpoint' is required")
        try:
            return service.load(checkpoint)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/model/reload", response_model=ModelInfo)
    def model_reload() -> dict:
        """Nạp lại checkpoint mặc định (thường là best.pt)."""
        service.try_load_default()
        return service.info()

    @app.get("/api/checkpoints", response_model=list[CheckpointInfo])
    def checkpoints() -> list:
        """Liệt kê mọi file .pt trong checkpoints/ kèm epoch/val loss."""
        return service.list_checkpoints()

    # ==================================================================
    # SUY LUẬN
    # ==================================================================
    @app.post("/api/analyze", response_model=AnalyzeResponse)
    def analyze(payload: AnalyzeRequest) -> dict:
        """Phân tích một thế cờ: top-k nước đi + value.

        Mã lỗi:
            409 -> chưa nạp model
            400 -> FEN không hợp lệ
        """
        try:
            return service.analyze(payload.fen, top_k=payload.top_k)
        except NoModelError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid FEN: {exc}") from exc

    @app.post("/api/move", response_model=MoveResponse)
    def move(payload: MoveRequest) -> dict:
        """AI chọn một nước đi cho thế cờ hiện tại."""
        try:
            return service.best_move(
                payload.fen,
                temperature=payload.temperature,
                last_move=payload.last_move,
                lookahead=payload.lookahead,
                mcts_simulations=payload.mcts_simulations,
                max_time_sec=payload.max_time_sec,
            )
        except NoModelError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid FEN: {exc}") from exc

    # ==================================================================
    # DATASET & HISTORY
    # ==================================================================
    @app.get("/api/dataset", response_model=DatasetInfo)
    def dataset_info() -> dict:
        """Báo cho UI biết file dữ liệu nào đang có sẵn.

        Ưu tiên dữ liệu mẫu; nếu không có thì chỉ tới dump Lichess.
        """

        candidates = [
            PROJECT_ROOT / "data" / "sample_games.pgn",
            PROJECT_ROOT / "data" / "raw" / "lichess_2013-01.pgn.zst",
        ]
        present = [p for p in candidates if p.exists()]
        primary = present[0] if present else candidates[0]

        return {
            "pgn_path": str(primary.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "exists": primary.exists(),
            "size_bytes": primary.stat().st_size if primary.exists() else 0,
            "default_checkpoints": [p.name for p in sorted(CHECKPOINT_DIR.glob("*.pt"))]
            if CHECKPOINT_DIR.exists()
            else [],
        }

    @app.get("/api/history")
    def history() -> list:
        """Đọc ``outputs/history.json``; trả [] nếu chưa có hoặc file hỏng."""

        path = OUTPUT_DIR / "history.json"
        if not path.exists():
            return []
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []

    # ==================================================================
    # HUẤN LUYỆN
    # ==================================================================
    @app.post("/api/train", response_model=TrainStatus)
    def train(payload: TrainRequest) -> dict:
        """Bắt đầu huấn luyện nền với cấu hình/overrides từ UI.

        Trả về ngay trạng thái "starting"; UI poll ``/api/train/status``.
        """
        try:
            manager.start(payload.config, payload.overrides)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return manager.status()

    @app.get("/api/train/status", response_model=TrainStatus)
    def train_status() -> dict:
        """Tiến độ hiện tại: epoch, metrics, history, lỗi (nếu có)."""
        return manager.status()

    @app.post("/api/train/stop", response_model=TrainStatus)
    def train_stop() -> dict:
        """Yêu cầu dừng job; Trainer sẽ dừng ở đầu epoch kế tiếp."""
        manager.stop()
        return manager.status()

    @app.get("/api/configs")
    def configs() -> dict:
        """Cho UI biết các file cấu hình có sẵn."""
        return {
            "default": "configs/default.yaml",
            "lichess": "configs/lichess.yaml" if LICHESS_CONFIG.exists() else None,
        }

    # ==================================================================
    # LỊCH SỬ CÁC VÁN ĐẤU
    # ==================================================================
    @app.get("/api/games", response_model=list[GameRecord])
    def list_games() -> list:
        """Trả về danh sách các ván đấu đã lưu (mới nhất lên đầu)."""
        return games_store.list_games()

    @app.post("/api/games", response_model=GameRecord, status_code=201)
    def save_game(payload: GameRecordCreate) -> dict:
        """Lưu một ván đấu mới vào lịch sử."""
        return games_store.add_game(payload.model_dump())

    @app.post("/api/games/learn", response_model=LearnHistoryResponse)
    def learn_from_games(payload: LearnHistoryRequest = LearnHistoryRequest()) -> dict:
        """Fine-tune nhẹ model hiện tại CHỈ từ các nước đi của bên thắng trong lịch sử."""
        try:
            return service.learn_from_winning_games(
                games_store.list_games(),
                epochs=payload.epochs,
                lr=payload.lr,
            )
        except NoModelError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/games/{game_id}")
    def delete_game(game_id: str) -> dict:
        """Xoá một ván đấu khỏi lịch sử theo id."""
        if not games_store.delete_game(game_id):
            raise HTTPException(status_code=404, detail=f"Game not found: {game_id}")
        return {"deleted": True, "id": game_id}

    @app.delete("/api/games")
    def clear_games() -> dict:
        """Xoá toàn bộ lịch sử các ván đấu."""
        return {"deleted_count": games_store.clear()}

    # ==================================================================
    # FRONTEND TĨNH (chỉ mount khi đã build web/dist)
    # ==================================================================
    # Mount ở "/" nên mọi đường dẫn không phải /api sẽ trả index.html hoặc asset.
    if WEB_DIST.exists():
        app.mount("/", StaticFiles(directory=str(WEB_DIST), html=True), name="web")

    return app


# Điểm vào cho uvicorn:  uvicorn chess_ai.api.app:app --reload
app = create_app()
