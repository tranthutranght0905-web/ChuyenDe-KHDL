"""Model registry + các hàm suy luận dùng bởi route API.

================================================================================
MODELSERVICE LÀ GÌ?
================================================================================
Toàn bộ ứng dụng chia sẻ MỘT instance :class:`ModelService`. Nó giữ:
    - model PyTorch đang nạp (hoặc None),
    - cấu hình và checkpoint hiện tại,
    - một PolicyValueEngine để chọn nước đi.

Nhờ giữ model trong bộ nhớ, mỗi request ``/api/analyze`` không phải nạp lại
file .pt (nạp lại rất chậm).

--------------------------------------------------------------------------------
LUỒNG NẠP MODEL
--------------------------------------------------------------------------------
    POST /api/model/load  {"checkpoint": "checkpoints/best.pt"}
            │
            ▼
    ModelService.load(path)
            │  load_model_from_checkpoint()
            │      - torch.load
            │      - dựng lại kiến trúc từ config trong checkpoint
            │      - nạp trọng số
            ▼
    self.model / self.engine được cập nhật (có lock bảo vệ)

--------------------------------------------------------------------------------
LUỒNG SUY LUẬN
--------------------------------------------------------------------------------
    POST /api/analyze {fen, top_k}
            │
            ▼
    chess.Board(fen)
            │  predict_top_moves(model, board, top_k, use_mask=True)
            ▼
    [(move, prob), ...] + value  ->  JSON cho React UI
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import chess
import torch

from ..evaluation.predict import PolicyValueEngine, load_model_from_checkpoint, predict_top_moves
from ..utils.logging_utils import get_logger
from ..utils.seed import resolve_device

# Đường dẫn gốc dự án: src/chess_ai/api/service.py -> parents[3] = thư mục dự án.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"
LICHESS_CONFIG = PROJECT_ROOT / "configs" / "lichess.yaml"


class NoModelError(RuntimeError):
    """Ném ra khi có request suy luận nhưng chưa nạp checkpoint nào."""


class ModelService:
    """Giữ model Policy–Value hiện tại, an toàn khi nhiều thread cùng truy cập."""

    def __init__(self) -> None:
        # Lock bảo vệ lúc nạp model (tránh 2 request nạp cùng lúc).
        self._lock = threading.Lock()
        self.logger = get_logger("chess_ai.api")

        # Tự chọn GPU nếu có, ngược lại CPU.
        self.device = resolve_device("auto")

        # Trạng thái model — ban đầu chưa nạp gì.
        self.model = None
        self.cfg = None
        self.checkpoint_path: Optional[Path] = None
        self.epoch: Optional[int] = None
        self.metrics: Optional[Dict[str, float]] = None
        self.engine: Optional[PolicyValueEngine] = None

    # ==================================================================
    # NẠP MODEL
    # ==================================================================
    def list_checkpoints(self) -> List[Dict[str, Any]]:
        """Liệt kê mọi file ``.pt`` trong ``checkpoints/`` kèm metadata.

        Metadata đọc từ file ``<tên>.pt.meta.json`` (nhẹ) nếu có; nếu không
        sẽ đọc trực tiếp file .pt (chậm hơn).
        """

        if not CHECKPOINT_DIR.exists():
            return []

        items: List[Dict[str, Any]] = []
        for path in sorted(CHECKPOINT_DIR.glob("*.pt")):
            meta = self._read_meta(path)
            stat = path.stat()
            items.append(
                {
                    "name": path.name,
                    "path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "epoch": meta.get("epoch"),
                    "best_val_loss": meta.get("best_val_loss"),
                    "metrics": meta.get("metrics"),
                    "size_bytes": stat.st_size,
                    "mtime": stat.st_mtime,
                }
            )
        return items

    @staticmethod
    def _read_meta(path: Path) -> Dict[str, Any]:
        """Đọc metadata từ sidecar JSON; nếu thiếu thì mở file .pt để lấy.

        Hỗ trợ checkpoint do code cũ tạo (chưa có file .meta.json).
        """

        meta_path = path.with_suffix(path.suffix + ".meta.json")

        if meta_path.exists():
            try:
                return json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass  # file hỏng -> thử đọc từ .pt

        try:
            raw = torch.load(path, map_location="cpu", weights_only=False)
            return {
                "epoch": raw.get("epoch"),
                "best_val_loss": raw.get("best_val_loss"),
                "metrics": raw.get("metrics"),
            }
        except Exception:  # pragma: no cover - file hỏng
            return {}

    def _default_checkpoint(self) -> Optional[Path]:
        """Chọn checkpoint mặc định: ưu tiên ``alphazero_best.pt``, sau đó ``best.pt``."""

        for name in ("alphazero_best.pt", "best.pt"):
            candidate = CHECKPOINT_DIR / name
            if candidate.exists():
                return candidate
        candidates = sorted(CHECKPOINT_DIR.glob("*.pt"))
        return candidates[0] if candidates else None

    def try_load_default(self) -> bool:
        """Thử nạp checkpoint mặc định; trả True nếu thành công.

        Được gọi lúc khởi động server và sau khi huấn luyện xong.
        """

        path = self._default_checkpoint()
        if path is None:
            return False
        try:
            self.load(path)
            return True
        except Exception as exc:  # pragma: no cover - phòng thủ
            self.logger.warning("Could not auto-load checkpoint %s: %s", path, exc)
            return False

    def load(self, checkpoint: str | Path) -> Dict[str, Any]:
        """Nạp một checkpoint vào bộ nhớ (thread-safe).

        Đường dẫn tương đối được hiểu theo thư mục gốc dự án.
        Trả về thông tin model sau khi nạp (cùng định dạng ``/api/model``).
        """

        path = Path(checkpoint)
        if not path.is_absolute():
            path = (PROJECT_ROOT / path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        # Nạp ngoài lock (phần tốn thời gian nhất), sau đó mới cập nhật state.
        model, cfg, raw = load_model_from_checkpoint(path, device=self.device)

        with self._lock:
            self.model = model
            self.cfg = cfg
            self.checkpoint_path = path
            self.epoch = raw.get("epoch")
            self.metrics = raw.get("metrics")
            self.engine = PolicyValueEngine(model, device=self.device)

        self.logger.info("Loaded checkpoint %s", path.name)
        return self.info()

    # ==================================================================
    # THÔNG TIN MODEL
    # ==================================================================
    def info(self) -> Dict[str, Any]:
        """Trả về thông tin model đang nạp cho UI."""

        if self.model is None:
            return {"loaded": False, "device": str(self.device)}

        return {
            "loaded": True,
            "checkpoint": self.checkpoint_path.name if self.checkpoint_path else None,
            "parameters": self.model.count_parameters(),
            "device": str(self.device),
            "architecture": {
                "in_channels": self.model.in_channels,
                "channels": self.model.channels,
                "num_res_blocks": self.model.num_res_blocks,
                "policy_size": self.model.policy_size,
                "use_se": getattr(self.model, "use_se", False),
            },
            "epoch": self.epoch,
            "metrics": self.metrics,
        }

    # ==================================================================
    # SUY LUẬN
    # ==================================================================
    def analyze(self, fen: str, top_k: int = 5) -> Dict[str, Any]:
        """Trả về top-k nước đi + value cho thế cờ ``fen``.

        Ném :class:`NoModelError` nếu chưa nạp model; ``ValueError`` nếu FEN sai.
        """

        if self.model is None:
            raise NoModelError("No model loaded. Train one or load a checkpoint first.")

        board = chess.Board(fen)  # ValueError nếu FEN không hợp lệ

        # Dùng mask để loại nước sai luật.
        moves, value = predict_top_moves(
            self.model, board, top_k=top_k, device=self.device, use_mask=True
        )

        # Chuyển kết quả sang cấu trúc JSON thân thiện với frontend.
        payload = []
        for move, prob in moves:
            payload.append(
                {
                    "uci": move.uci(),
                    "san": _safe_san(board, move),
                    "prob": prob,
                    "from_square": chess.square_name(move.from_square),
                    "to_square": chess.square_name(move.to_square),
                    "promotion": chess.piece_symbol(move.promotion) if move.promotion else None,
                }
            )

        return {
            "fen": board.fen(),
            "turn": "white" if board.turn == chess.WHITE else "black",
            "value": value,
            "moves": payload,
        }

    def best_move(
        self,
        fen: str,
        temperature: float = 0.0,
        last_move: Optional[str] = None,
        lookahead: int = 1,
        mcts_simulations: int = 0,
        max_time_sec: Optional[float] = 0.04,
    ) -> Dict[str, Any]:
        """Chọn một nước đi cho AI (dùng khi chơi trên web).

        ``temperature = 0`` -> greedy; > 0 -> lấy mẫu ngẫu nhiên có kiểm soát.
        ``last_move`` -> nước đi liền trước (UCI) để tô kênh 13/14.
        ``mcts_simulations > 0`` -> MCTS (PUCT) thuần Policy–Value.
        ``max_time_sec`` -> giới hạn thời gian suy nghĩ (0 hoặc None = Full MCTS).
        ``lookahead`` -> 0 = Policy-only; 1 = Smart Lookahead 1-ply (khi tắt MCTS).
        """

        if self.engine is None:
            raise NoModelError("No model loaded. Train one or load a checkpoint first.")

        board = chess.Board(fen)
        parsed_last_move: Optional[chess.Move] = None
        if last_move:
            try:
                parsed_last_move = chess.Move.from_uci(last_move.strip())
            except ValueError:
                parsed_last_move = None

        effective_time = (
            max_time_sec
            if (mcts_simulations > 0 and max_time_sec is not None and max_time_sec > 0)
            else None
        )
        move, value = self.engine.select_move_with_value(
            board,
            last_move=parsed_last_move,
            temperature=temperature,
            lookahead=lookahead,
            mcts_simulations=mcts_simulations,
            max_time_sec=effective_time,
        )

        return {
            "uci": move.uci(),
            "san": _safe_san(board, move),
            "value": value,
        }


def _safe_san(board: chess.Board, move: chess.Move) -> str:
    """Đổi nước đi sang ký hiệu SAN (e4, Nf3…); nếu lỗi thì trả UCI."""

    try:
        return board.san(move)
    except Exception:  # pragma: no cover - phòng thủ
        return move.uci()
