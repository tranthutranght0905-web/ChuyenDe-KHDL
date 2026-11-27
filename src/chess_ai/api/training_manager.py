"""Chạy huấn luyện trong THREAD NỀN và cho UI theo dõi tiến độ.

================================================================================
VÌ SAO CẦN THREAD NỀN?
================================================================================
Huấn luyện có thể mất hàng chục phút. Nếu chạy ngay trong request HTTP, request
sẽ treo và UI không nhận được phản hồi. Vì vậy:

    POST /api/train
        -> tạo thread nền, trả về NGAY trạng thái "starting"
        -> thread tự chạy build_dataloaders + Trainer.fit()

    GET /api/train/status   (UI gọi mỗi 2.5 giây)
        -> đọc self._trainer.history -> trả epoch, metrics, history

    POST /api/train/stop
        -> bật cờ self._stop; Trainer kiểm tra ở đầu mỗi epoch và dừng êm

Chỉ cho phép MỘT job chạy tại một thời điểm.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, Optional

from ..config import load_config, to_dict
from ..data import build_dataloaders
from ..models import build_model
from ..training import Trainer
from ..utils.logging_utils import get_logger
from ..utils.seed import resolve_device
from .service import DEFAULT_CONFIG, ModelService


class TrainingManager:
    """Quản lý tối đa một job huấn luyện nền."""

    def __init__(self, service: ModelService) -> None:
        self.service = service
        self.logger = get_logger("chess_ai.api.train")

        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

        # Event dùng làm cờ "yêu cầu dừng": set() = dừng.
        self._stop = threading.Event()

        # Trainer hiện tại (None nếu chưa chạy).
        self._trainer: Optional[Trainer] = None

        # Trạng thái chia sẻ với route status.
        self._state: Dict[str, Any] = {
            "running": False,
            "message": "idle",
            "error": None,
            "config": None,
            "total_epochs": 0,
        }

    # ==================================================================
    def start(self, config_path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> None:
        """Bắt đầu job mới. Ném ``RuntimeError`` nếu đang có job chạy."""

        with self._lock:
            if self._state["running"]:
                raise RuntimeError("A training job is already running.")

            # Reset cờ dừng và trainer cũ.
            self._stop.clear()
            self._trainer = None

            self._state.update(
                running=True, message="starting", error=None, config=None, total_epochs=0
            )

            # Thread daemon: tự kết thúc khi tiến trình chính thoát.
            self._thread = threading.Thread(
                target=self._run,
                args=(config_path, overrides or {}),
                daemon=True,
                name="chess-ai-training",
            )
            self._thread.start()

    def stop(self) -> None:
        """Yêu cầu dừng job hiện tại (dừng ở đầu epoch kế tiếp)."""

        if self._state["running"]:
            self._stop.set()
            self._state["message"] = "stopping"

    # ==================================================================
    def _run(self, config_path: Optional[str], overrides: Dict[str, Any]) -> None:
        """Thân của thread nền: nạp cấu hình, dữ liệu, model rồi train."""

        try:
            # 1) Cấu hình: file YAML (mặc định default.yaml) + overrides từ UI.
            cfg = load_config(config_path or DEFAULT_CONFIG, overrides)
            self._state["config"] = to_dict(cfg)
            self._state["total_epochs"] = cfg.train.epochs

            # 2) Dữ liệu: PGN -> DataLoader (train + val).
            train_loader, val_loader, info = build_dataloaders(
                cfg.data,
                batch_size=cfg.train.batch_size,
                seed=cfg.train.seed,
                logger=self.logger,
            )
            self.logger.info(
                "Training on %d train / %d val positions",
                info["train_positions"],
                info["val_positions"],
            )

            # 3) Model + Trainer.
            device = resolve_device(cfg.train.device)
            model = build_model(cfg.model).to(device)
            trainer = Trainer(model, train_loader, val_loader, cfg, device, self.logger)
            self._trainer = trainer

            # 4) Chạy vòng huấn luyện; truyền hàm kiểm tra cờ dừng.
            self._state["message"] = "training"
            trainer.fit(stop_check=self._stop.is_set)

            self._state["message"] = "finished"

            # 5) Nạp lại best.pt vừa train xong để UI dùng ngay.
            self.service.try_load_default()
        except Exception as exc:  # pragma: no cover - phòng thủ
            self.logger.exception("Training failed")
            self._state["error"] = str(exc)
            self._state["message"] = "error"
        finally:
            self._state["running"] = False

    # ==================================================================
    def status(self) -> Dict[str, Any]:
        """Trả về trạng thái hiện tại cho ``GET /api/train/status``.

        ``epoch`` = số epoch đã hoàn thành (độ dài history).
        ``latest`` = metrics validation của epoch gần nhất.
        """

        trainer = self._trainer
        history = list(trainer.history) if trainer is not None else []
        latest = history[-1]["val"] if history else None

        return {
            "running": self._state["running"],
            "message": self._state["message"],
            "epoch": len(history),
            "total_epochs": self._state["total_epochs"],
            "error": self._state["error"],
            "config": self._state["config"],
            "latest": latest,
            "history": history,
        }
