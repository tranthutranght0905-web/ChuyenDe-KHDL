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

import copy
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import chess
import torch
import torch.nn as nn

from ..config import to_dict
from ..data.encoding import board_to_tensor, move_to_index
from ..evaluation.predict import PolicyValueEngine, load_model_from_checkpoint, predict_top_moves
from ..evaluation.tablebase import probe_endgame_tablebase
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
        """Chọn checkpoint mặc định: lấy bản mới nhất giữa ``alphazero_best.pt`` và ``best.pt``."""

        preferred = [
            CHECKPOINT_DIR / name
            for name in ("alphazero_best.pt", "best.pt")
            if (CHECKPOINT_DIR / name).exists()
        ]
        if preferred:
            return max(preferred, key=lambda p: p.stat().st_mtime)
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
        new_engine = PolicyValueEngine(model, device=self.device, checkpoint_path=path)

        with self._lock:
            if self.engine is not None:
                self.engine.stop_pondering()
            self.model = model
            self.cfg = cfg
            self.checkpoint_path = path
            self.epoch = raw.get("epoch")
            self.metrics = raw.get("metrics")
            self.engine = new_engine

        self.logger.info(
            "Loaded checkpoint %s (backend=%s)", path.name, new_engine.backend_name
        )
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
        max_time_sec: Optional[float] = 0.12,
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

        # Dừng ngay luồng tính ngầm (nếu đang chạy) trước khi xử lý nước đi mới.
        self.engine.stop_pondering()

        board = chess.Board(fen)
        parsed_last_move: Optional[chess.Move] = None
        if last_move:
            try:
                parsed_last_move = chess.Move.from_uci(last_move.strip())
            except ValueError:
                parsed_last_move = None

        # Khóa tàn cuộc tuyệt đối bằng Syzygy Tablebase (<= 7 quân, không nhập thành).
        if mcts_simulations > 0 and temperature <= 0:
            tb_hit = probe_endgame_tablebase(board)
            if tb_hit is not None:
                tb_move, tb_val = tb_hit
                return {
                    "uci": tb_move.uci(),
                    "san": _safe_san(board, tb_move),
                    "value": tb_val,
                }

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

        # Background Pondering: mở rộng sẵn cây MCTS trong lúc chờ người chơi suy nghĩ.
        if mcts_simulations > 0 and effective_time is not None:
            next_board = board.copy(stack=True)
            next_board.push(move)
            if not next_board.is_game_over(claim_draw=True):
                self.engine.start_pondering(
                    next_board,
                    last_move=move,
                    max_time_sec=6.0,
                    max_simulations=1200,
                )

        return {
            "uci": move.uci(),
            "san": _safe_san(board, move),
            "value": value,
        }

    def learn_from_winning_games(
        self,
        games: List[Dict[str, Any]],
        epochs: int = 1,
        lr: float = 1e-5,
        batch_size: int = 64,
        output_name: str = "history_finetuned.pt",
    ) -> Dict[str, Any]:
        """Fine-tune nhẹ bản sao của model hiện tại CHỈ từ các nước đi của bên thắng.

        Lưu ra file riêng ``checkpoints/history_finetuned.pt`` (không bao giờ ghi đè
        ``best.pt`` hay ``alphazero_best.pt``) rồi nạp vào bộ nhớ để dùng thử ngay.
        """

        if self.model is None or self.cfg is None:
            raise NoModelError("No model loaded. Train one or load a checkpoint first.")

        t0 = time.perf_counter()
        states: List[torch.Tensor] = []
        targets: List[int] = []
        values: List[float] = []
        games_used = 0

        for rec in games:
            # CHỈ học các ván NGƯỜI CHƠI THẮNG AI (bỏ qua ván AI thắng, hoà, chưa xong).
            if rec.get("result") != "win":
                continue
            player_color = rec.get("player_color", "white")
            winner_color = chess.WHITE if player_color == "white" else chess.BLACK

            moves_san = rec.get("moves") or []
            if not moves_san:
                continue

            board = chess.Board()
            last_move: Optional[chess.Move] = None
            added_from_game = 0
            for san in moves_san:
                try:
                    mv = board.parse_san(san)
                except ValueError:
                    break
                if board.turn == winner_color:
                    states.append(board_to_tensor(board, last_move=last_move))
                    targets.append(move_to_index(mv))
                    values.append(1.0)
                    added_from_game += 1
                board.push(mv)
                last_move = mv

            if added_from_game > 0:
                games_used += 1

        if not states:
            raise ValueError("Chưa có ván nào người chơi thắng AI trong lịch sử để học.")

        # Copy model để fine-tune an toàn (không làm hỏng model đang phục vụ nếu lỗi).
        with self._lock:
            ft_model = copy.deepcopy(self.model).to(self.device)
            cfg_copy = copy.deepcopy(self.cfg)

        x_all = torch.stack(states, dim=0)
        y_all = torch.tensor(targets, dtype=torch.long)
        v_all = torch.tensor(values, dtype=torch.float32)

        ft_model.train()
        optimizer = torch.optim.AdamW(ft_model.parameters(), lr=lr, weight_decay=1e-4)
        ce_loss_fn = nn.CrossEntropyLoss()
        mse_loss_fn = nn.MSELoss()

        n = x_all.size(0)
        initial_loss: Optional[float] = None
        final_loss = 0.0

        for _ in range(max(1, epochs)):
            perm = torch.randperm(n)
            epoch_loss_sum = 0.0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                bx = x_all[idx].to(self.device)
                by = y_all[idx].to(self.device)
                bv = v_all[idx].to(self.device)

                optimizer.zero_grad(set_to_none=True)
                logits, v_pred = ft_model(bx)
                loss = ce_loss_fn(logits, by) + 0.5 * mse_loss_fn(v_pred.view(-1), bv)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ft_model.parameters(), 1.0)
                optimizer.step()

                epoch_loss_sum += float(loss.item()) * bx.size(0)

            avg_loss = epoch_loss_sum / n
            if initial_loss is None:
                initial_loss = avg_loss
            final_loss = avg_loss

        ft_model.eval()

        # Lưu ra file checkpoint riêng (không đè best.pt / alphazero_best.pt).
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = CHECKPOINT_DIR / output_name
        metrics_payload = {
            "loss": final_loss,
            "initial_loss": initial_loss if initial_loss is not None else final_loss,
            "games_used": games_used,
            "winning_moves": n,
            "source_checkpoint": self.checkpoint_path.name if self.checkpoint_path else None,
        }
        torch.save(
            {
                "epoch": epochs,
                "training_mode": "history_wins_finetune",
                "model_state_dict": ft_model.state_dict(),
                "best_val_loss": final_loss,
                "metrics": metrics_payload,
                "config": to_dict(cfg_copy),
            },
            out_path,
        )
        out_path.with_suffix(out_path.suffix + ".meta.json").write_text(
            json.dumps(
                {
                    "checkpoint": out_path.name,
                    "epoch": epochs,
                    "best_val_loss": final_loss,
                    "metrics": metrics_payload,
                    "config": to_dict(cfg_copy),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Nạp ngay model vừa học vào bộ nhớ để dùng thử.
        with self._lock:
            self.model = ft_model
            self.cfg = cfg_copy
            self.checkpoint_path = out_path
            self.epoch = epochs
            self.metrics = metrics_payload
            self.engine = PolicyValueEngine(ft_model, device=self.device)

        elapsed = time.perf_counter() - t0
        self.logger.info(
            "Learned from %d winning games (%d moves) -> saved %s in %.2fs",
            games_used,
            n,
            out_path.name,
            elapsed,
        )
        return {
            "games_used": games_used,
            "winning_moves": n,
            "epochs": epochs,
            "initial_loss": float(initial_loss if initial_loss is not None else final_loss),
            "final_loss": float(final_loss),
            "checkpoint": out_path.name,
            "elapsed_sec": round(elapsed, 2),
        }


def _safe_san(board: chess.Board, move: chess.Move) -> str:
    """Đổi nước đi sang ký hiệu SAN (e4, Nf3…); nếu lỗi thì trả UCI."""

    try:
        return board.san(move)
    except Exception:  # pragma: no cover - phòng thủ
        return move.uci()
