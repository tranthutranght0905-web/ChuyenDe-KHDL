"""Các model Pydantic cho request/response của API.

Pydantic tự động:
    - kiểm tra kiểu dữ liệu đầu vào (ví dụ ``top_k`` phải là int 1..20),
    - sinh tài liệu Swagger tại ``/docs``,
    - serialize kết quả trả về thành JSON.

Mỗi class dưới đây tương ứng một "hợp đồng" dữ liệu giữa React UI và backend.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class MoveInfo(BaseModel):
    """Một nước đi trong kết quả phân tích."""

    uci: str                                  # ví dụ "e2e4"
    san: str                                  # ví dụ "e4"
    prob: float                               # xác suất mô hình gán cho nước này
    from_square: str                          # ví dụ "e2"
    to_square: str                            # ví dụ "e4"
    promotion: Optional[str] = None           # "q"/"r"/"b"/"n" nếu là phong cấp


class AnalyzeRequest(BaseModel):
    """Body của ``POST /api/analyze``."""

    fen: str = Field(..., description="FEN of the position to analyse")
    top_k: int = Field(5, ge=1, le=20)        # giới hạn 1..20 để tránh trả quá nhiều


class AnalyzeResponse(BaseModel):
    """Kết quả ``POST /api/analyze``."""

    fen: str                                  # FEN đã chuẩn hoá
    turn: str                                 # "white" hoặc "black"
    value: float                              # đánh giá [-1,1] theo bên đang đi
    moves: List[MoveInfo]                     # top-k nước đi, giảm dần theo xác suất


class MoveRequest(BaseModel):
    """Body của ``POST /api/move`` (AI chọn một nước để đi)."""

    fen: str
    temperature: float = Field(0.0, ge=0.0, le=2.0)        # 0 = greedy
    last_move: Optional[str] = None                       # nước vừa đi (UCI) cho kênh 13-14
    lookahead: int = Field(1, ge=0, le=1)                 # 0 = policy-only, 1 = smart lookahead 1-ply
    mcts_simulations: int = Field(0, ge=0, le=2000)       # >0 = Batched MCTS PUCT thuần Policy-Value
    max_time_sec: Optional[float] = Field(0.12, ge=0.0, le=30.0)  # mặc định 0.12s (nhanh tức thì + đào sâu MCTS)


class MoveResponse(BaseModel):
    """Kết quả ``POST /api/move``."""

    uci: str
    san: str
    value: float


class CheckpointInfo(BaseModel):
    """Thông tin một file checkpoint (đọc từ ``*.meta.json`` nếu có)."""

    name: str
    path: str
    epoch: Optional[int] = None
    best_val_loss: Optional[float] = None
    metrics: Optional[Dict[str, Any]] = None
    size_bytes: int
    mtime: float


class ModelInfo(BaseModel):
    """Thông tin model đang nạp trong bộ nhớ."""

    loaded: bool
    checkpoint: Optional[str] = None
    parameters: Optional[int] = None
    device: str
    architecture: Optional[Dict[str, Any]] = None
    epoch: Optional[int] = None
    metrics: Optional[Dict[str, Any]] = None


class TrainRequest(BaseModel):
    """Body của ``POST /api/train``.

    ``overrides`` có cùng cấu trúc với file YAML, ví dụ::

        {
          "data": {"pgn_path": "data/raw/lichess_2013-01.pgn.zst", "max_games": 100000},
          "train": {"epochs": 3, "batch_size": 256}
        }
    """

    config: Optional[str] = None
    overrides: Dict[str, Any] = Field(default_factory=dict)


class TrainStatus(BaseModel):
    """Trạng thái job huấn luyện, trả về cho tab Train."""

    running: bool
    message: str                              # idle | starting | training | stopping | finished | error
    epoch: int                                # số epoch đã hoàn thành
    total_epochs: int
    error: Optional[str] = None
    config: Optional[Dict[str, Any]] = None
    latest: Optional[Dict[str, float]] = None # metrics val của epoch gần nhất
    history: List[Dict[str, Any]] = []        # toàn bộ history


class DatasetInfo(BaseModel):
    """Thông tin file dữ liệu hiện có (tab Model)."""

    pgn_path: str
    exists: bool
    size_bytes: int
    default_checkpoints: List[str]


class GameRecordCreate(BaseModel):
    """Body của ``POST /api/games`` để lưu một ván đấu vào lịch sử."""

    player_color: Literal["white", "black"]
    result: Literal["win", "loss", "draw", "unfinished"]
    termination: str = Field(..., min_length=1, max_length=120)
    moves: List[str] = Field(default_factory=list)
    pgn: str = ""
    final_fen: str
    checkpoint: Optional[str] = None
    temperature: float = Field(0.0, ge=0.0, le=2.0)


class GameRecord(GameRecordCreate):
    """Một ván đấu đã lưu trong lịch sử (trả về bởi ``/api/games``)."""

    id: str
    created_at: str
    plies: int


class LearnHistoryRequest(BaseModel):
    """Body của ``POST /api/games/learn`` — fine-tune nhẹ chỉ từ nước đi của bên thắng."""

    epochs: int = Field(2, ge=1, le=5)
    lr: float = Field(5e-5, ge=1e-6, le=1e-3)


class LearnHistoryResponse(BaseModel):
    """Kết quả sau khi AI học từ các ván thắng trong lịch sử."""

    games_used: int
    winning_moves: int
    epochs: int
    initial_loss: float
    final_loss: float
    checkpoint: str
    elapsed_sec: float
