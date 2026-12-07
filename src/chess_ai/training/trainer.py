"""Vòng lặp huấn luyện cho mạng Policy–Value.

================================================================================
TOÀN BỘ QUÁ TRÌNH HUẤN LUYỆN DIỄN RA Ở ĐÂY
================================================================================

    for epoch in 1..epochs:
        ┌──────────────────────────────────────────────────────────────┐
        │ 1) TRAIN: duyệt train_loader theo từng batch                 │
        │      states  (B,15,8,8)                                      │
        │      targets (B,)  — nước đi đúng                            │
        │      values  (B,)  — kết quả ván (+1/0/-1)                   │
        │                                                              │
        │      forward  : policy_logits, value_pred = model(states)    │
        │      policy_loss = CrossEntropy(policy_logits, targets)      │
        │      value_loss  = MSE(value_pred, values)                   │
        │      loss = policy_loss + λ * value_loss     (λ=0.5)         │
        │      backward + optimizer.step()                             │
        └──────────────────────────────────────────────────────────────┘
        ┌──────────────────────────────────────────────────────────────┐
        │ 2) VALIDATE: duyệt val_loader, KHÔNG cập nhật trọng số       │
        │      tính loss, top-1, top-3, value MAE                      │
        └──────────────────────────────────────────────────────────────┘
        ┌──────────────────────────────────────────────────────────────┐
        │ 3) SAU MỖI EPOCH                                             │
        │      - lưu history.json (để vẽ biểu đồ / web UI đọc)         │
        │      - cập nhật learning rate (cosine / plateau)             │
        │      - nếu val loss tốt hơn -> lưu best.pt                   │
        │      - luôn lưu last.pt (để resume)                          │
        │      - early stopping nếu không cải thiện đủ lâu             │
        └──────────────────────────────────────────────────────────────┘

--------------------------------------------------------------------------------
CÔNG THỨC LOSS CHI TIẾT
--------------------------------------------------------------------------------
Với N mẫu trong một batch:

    Policy loss (Cross-Entropy):
        L_policy = -(1/N) * Σ_i log( softmax(logits_i)[target_i] )

    Value loss (Mean Squared Error):
        L_value  = (1/N) * Σ_i (value_pred_i - value_target_i)^2

    Tổng:
        L = L_policy + value_loss_weight * L_value

Vì sao λ = 0.5? Policy là bài toán khó hơn (4096 lớp) và là mục tiêu chính;
Value chỉ hỗ trợ. λ = 0.5 giúp hai nhánh cùng học mà không lấn át nhau.

--------------------------------------------------------------------------------
CHECKPOINT LƯU GÌ?
--------------------------------------------------------------------------------
    epoch                : epoch đã hoàn thành
    model_state_dict     : toàn bộ trọng số mạng
    optimizer_state_dict : trạng thái Adam (để resume chính xác)
    best_val_loss        : val loss tốt nhất từ trước đến nay
    metrics              : loss/top1/top3/MAE của epoch này
    config               : cấu hình đầy đủ (để dựng lại đúng kiến trúc)
    history              : lịch sử mọi epoch

Kèm file ``*.meta.json`` nhẹ hơn (không chứa trọng số) để web UI liệt kê
checkpoint mà không phải nạp cả file .pt.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from ..config import Config, to_dict
from ..utils.logging_utils import get_logger
from .metrics import AverageMeter, compute_policy_accuracy, value_mae


@dataclass
class EpochMetrics:
    """Các chỉ số gom được trong MỘT epoch (train hoặc validation).

    loss        : tổng loss = policy_loss + λ * value_loss
    policy_loss : Cross-Entropy của nhánh Policy
    value_loss  : MSE của nhánh Value
    top1        : % nước đi đúng nằm trong dự đoán số 1
    top3        : % nước đi đúng nằm trong 3 dự đoán đầu
    value_mae   : sai số tuyệt đối trung bình của Value
    """

    loss: float
    policy_loss: float
    value_loss: float
    top1: float
    top3: float
    value_mae: float

    def as_dict(self) -> Dict[str, float]:
        """Chuyển sang dict để ghi JSON / trả về API."""
        return {
            "loss": self.loss,
            "policy_loss": self.policy_loss,
            "value_loss": self.value_loss,
            "top1": self.top1,
            "top3": self.top3,
            "value_mae": self.value_mae,
        }


@dataclass
class Trainer:
    """Đóng gói toàn bộ việc tối ưu, đánh giá và lưu checkpoint.

    Trường dữ liệu:
        model        : mạng Policy–Value.
        train_loader : DataLoader tập train (shuffle, có augment).
        val_loader   : DataLoader tập validation (không shuffle/augment).
        cfg          : cấu hình đầy đủ (data/model/train).
        device       : "cpu" hoặc "cuda".
        logger       : logger tuỳ chọn.
        history      : list các dict {"epoch", "train", "val"}.
        start_epoch  : epoch bắt đầu (0 nếu train mới).
        best_val_loss: val loss tốt nhất đã thấy.
    """

    model: nn.Module
    train_loader: DataLoader
    val_loader: DataLoader
    cfg: Config
    device: torch.device
    logger: Optional[logging.Logger] = None
    history: List[Dict[str, float]] = field(default_factory=list)
    start_epoch: int = 0
    best_val_loss: float = float("inf")

    def __post_init__(self) -> None:
        """Khởi tạo optimizer, scheduler, loss function sau khi dataclass tạo xong."""

        if self.logger is None:
            self.logger = get_logger("chess_ai.trainer")

        tcfg = self.cfg.train

        # Lấy các siêu tham số hay dùng ra biến thành viên cho gọn.
        self.value_loss_weight = tcfg.value_loss_weight
        self.grad_clip = tcfg.grad_clip
        self.log_every = tcfg.log_every

        # --- Hàm loss --------------------------------------------------------
        # CrossEntropyLoss = softmax + negative log-likelihood (dùng cho Policy).
        self.policy_criterion = nn.CrossEntropyLoss()
        # MSELoss = trung bình bình phương sai khác (dùng cho Value).
        self.value_criterion = nn.MSELoss()

        # --- Optimizer Adam ---------------------------------------------------
        # Adam cập nhật từng tham số với learning rate riêng dựa trên moment.
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=tcfg.lr,
            weight_decay=tcfg.weight_decay,
        )

        # --- Scheduler --------------------------------------------------------
        self.scheduler = self._build_scheduler(tcfg.lr_scheduler, tcfg.epochs)

        # --- Mixed precision (AMP) -------------------------------------------
        # Chỉ có ý nghĩa trên CUDA; trên CPU luôn tắt.
        self.use_amp = bool(tcfg.amp) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        # --- Thư mục lưu kết quả ---------------------------------------------
        self.checkpoint_dir = Path(tcfg.checkpoint_dir)
        self.output_dir = Path(tcfg.output_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ==================================================================
    # THIẾT LẬP SCHEDULER
    # ==================================================================
    def _build_scheduler(self, name: str, epochs: int):
        """Tạo bộ điều chỉnh learning rate theo tên cấu hình.

        "cosine"  : LR giảm theo đường cosin từ lr -> ~0 qua ``epochs`` epoch.
        "plateau" : giảm LR một nửa khi val loss không cải thiện 2 epoch.
        "none"    : giữ nguyên LR.
        """

        name = (name or "none").lower()
        if name == "cosine":
            return optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max(1, epochs))
        if name == "plateau":
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="min", factor=0.5, patience=2
            )
        return None

    # ==================================================================
    # MỘT LƯỢT DUYỆT DỮ LIỆU (TRAIN HOẶC VALIDATE)
    # ==================================================================
    def _run_epoch(self, loader: DataLoader, train: bool) -> EpochMetrics:
        """Duyệt hết ``loader`` một lần và trả về chỉ số trung bình.

        ``train=True``  : bật gradient, cập nhật trọng số.
        ``train=False`` : tắt gradient, chỉ đo lường (model.eval()).
        """

        # model.train(True) bật BatchNorm/Dropout ở chế độ huấn luyện;
        # model.train(False) = model.eval() tắt chúng.
        self.model.train(train)

        # Mỗi chỉ số có một AverageMeter riêng.
        loss_meter = AverageMeter("loss")
        policy_meter = AverageMeter("policy")
        value_meter = AverageMeter("value")
        top1_meter = AverageMeter("top1")
        top3_meter = AverageMeter("top3")
        vmae_meter = AverageMeter("vmae")

        # Chỉ bật autograd khi train.
        grad_context = torch.enable_grad() if train else torch.no_grad()

        with grad_context:
            # Mỗi vòng lặp nhận một batch từ DataLoader:
            #   states  (B, 15, 8, 8)
            #   targets (B,)
            #   values  (B,)
            for step, (states, targets, values) in enumerate(loader):
                # Chuyển dữ liệu lên GPU/CPU tương ứng.
                states = states.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)
                values = values.to(self.device, non_blocking=True)

                # Xoá gradient của batch trước.
                if train:
                    self.optimizer.zero_grad(set_to_none=True)

                # AMP tự động dùng float16 ở những phép an toàn (chỉ CUDA).
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    # 1) Forward: mạng trả về logits Policy và Value dự đoán.
                    policy_logits, value_pred = self.model(states)

                    # 2) Policy loss: so phân phối dự đoán với nước đi thật.
                    policy_loss = self.policy_criterion(policy_logits, targets)

                    # 3) Value loss: value_pred (B,1) -> (B,) để khớp values.
                    value_loss = self.value_criterion(value_pred.view(-1), values)

                    # 4) Tổng loss có trọng số.
                    loss = policy_loss + self.value_loss_weight * value_loss

                # --- Lan truyền ngược + cập nhật trọng số (chỉ khi train) -----
                if train:
                    # scale(loss).backward() thay cho loss.backward() khi dùng AMP.
                    self.scaler.scale(loss).backward()

                    # Cắt gradient theo norm để tránh nổ gradient.
                    if self.grad_clip:
                        self.scaler.unscale_(self.optimizer)
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

                    # Bước cập nhật của Adam + cập nhật scaler của AMP.
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                # --- Ghi nhận chỉ số của batch --------------------------------
                batch_size = states.size(0)
                loss_meter.update(loss.item(), batch_size)
                policy_meter.update(policy_loss.item(), batch_size)
                value_meter.update(value_loss.item(), batch_size)
                vmae_meter.update(value_mae(value_pred, values), batch_size)

                # Top-1 / top-3: ép logits về float32 để topk chính xác.
                acc = compute_policy_accuracy(policy_logits.float(), targets)
                top1_meter.update(acc["top1"], batch_size)
                top3_meter.update(acc["top3"], batch_size)

                # Log tiến độ định kỳ (chỉ khi train).
                if train and self.log_every and step % self.log_every == 0:
                    self.logger.info(
                        "  step %4d | loss %.4f | policy %.4f | value %.4f | top1 %.3f",
                        step,
                        loss_meter.avg,
                        policy_meter.avg,
                        value_meter.avg,
                        top1_meter.avg,
                    )

        # Trả về chỉ số trung bình có trọng số của cả epoch.
        return EpochMetrics(
            loss=loss_meter.avg,
            policy_loss=policy_meter.avg,
            value_loss=value_meter.avg,
            top1=top1_meter.avg,
            top3=top3_meter.avg,
            value_mae=vmae_meter.avg,
        )

    # ==================================================================
    # API CÔNG KHAI: CHẠY TOÀN BỘ QUÁ TRÌNH
    # ==================================================================
    def fit(self, stop_check=None) -> List[Dict[str, float]]:
        """Chạy toàn bộ vòng huấn luyện và trả về history theo epoch.

        Tham số:
            stop_check: hàm tuỳ chọn trả về ``True`` khi cần dừng sớm; được kiểm
                        tra ở đầu mỗi epoch. Web API dùng nó cho nút "Stop".
        """

        tcfg = self.cfg.train
        epochs_without_improvement = 0  # đếm cho early stopping

        # Vòng lặp epoch. start_epoch > 0 nếu muốn resume.
        for epoch in range(self.start_epoch, tcfg.epochs):
            # Người dùng bấm Stop trên web -> dừng trước khi bắt đầu epoch mới.
            if stop_check is not None and stop_check():
                self.logger.info("Stop requested; ending training at epoch %d.", epoch)
                break

            self.logger.info("Epoch %d/%d", epoch + 1, tcfg.epochs)

            # --- 1) Train ----------------------------------------------------
            train_metrics = self._run_epoch(self.train_loader, train=True)
            # --- 2) Validate -------------------------------------------------
            val_metrics = self._run_epoch(self.val_loader, train=False)

            # --- 3) In báo cáo epoch -----------------------------------------
            self.logger.info(
                "  train | loss %.4f | policy %.4f | value %.4f | top1 %.3f | top3 %.3f | vmae %.3f",
                train_metrics.loss,
                train_metrics.policy_loss,
                train_metrics.value_loss,
                train_metrics.top1,
                train_metrics.top3,
                train_metrics.value_mae,
            )
            self.logger.info(
                "  val   | loss %.4f | policy %.4f | value %.4f | top1 %.3f | top3 %.3f | vmae %.3f",
                val_metrics.loss,
                val_metrics.policy_loss,
                val_metrics.value_loss,
                val_metrics.top1,
                val_metrics.top3,
                val_metrics.value_mae,
            )

            # --- 4) Lưu history ----------------------------------------------
            self.history.append(
                {"epoch": epoch + 1, "train": train_metrics.as_dict(), "val": val_metrics.as_dict()}
            )
            # Ghi ngay sau mỗi epoch để web UI đọc được tiến độ trực tiếp
            # mà không phải chờ cả lần train kết thúc.
            self.save_history()

            # --- 5) Cập nhật learning rate -----------------------------------
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    # Plateau cần giá trị val loss để quyết định giảm LR.
                    self.scheduler.step(val_metrics.loss)
                else:
                    self.scheduler.step()

            # --- 6) Lưu checkpoint tốt nhất ----------------------------------
            improved = val_metrics.loss < self.best_val_loss
            if improved:
                self.best_val_loss = val_metrics.loss
                epochs_without_improvement = 0
                self.save_checkpoint(self.checkpoint_dir / "best.pt", epoch + 1, val_metrics)
                self.logger.info("  new best val loss %.4f -> saved best.pt", self.best_val_loss)
            else:
                epochs_without_improvement += 1

            # Luôn lưu last.pt (dùng để resume hoặc xem epoch cuối).
            self.save_checkpoint(self.checkpoint_dir / "last.pt", epoch + 1, val_metrics)

            # --- 7) Early stopping -------------------------------------------
            if tcfg.patience and epochs_without_improvement >= tcfg.patience:
                self.logger.info(
                    "Early stopping: no improvement for %d epochs.", epochs_without_improvement
                )
                break

        self.save_history()
        return self.history

    def save_history(self) -> None:
        """Ghi lịch sử huấn luyện ra ``outputs/history.json``.

        Định dạng: list các phần tử
            {"epoch": 1, "train": {...}, "val": {...}}
        Web UI và script vẽ biểu đồ đọc file này.
        """

        path = self.output_dir / "history.json"
        with path.open("w", encoding="utf-8") as handle:
            json.dump(self.history, handle, indent=2)
        self.logger.info("Saved training history to %s", path)

    def save_checkpoint(self, path: str | Path, epoch: int, metrics: EpochMetrics) -> None:
        """Lưu checkpoint đầy đủ (trọng số + optimizer + config + history).

        Ngoài file ``.pt``, ghi thêm ``<tên>.meta.json`` chứa thông tin nhẹ
        (epoch, val loss, metrics) để web UI liệt kê nhanh mà không cần nạp
        toàn bộ trọng số.
        """

        path = Path(path)

        # torch.save dùng pickle: lưu được dict chứa tensor và cấu hình.
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
                "best_val_loss": self.best_val_loss,
                "metrics": metrics.as_dict(),
                "config": to_dict(self.cfg),
                "history": self.history,
            },
            path,
        )

        # File metadata nhẹ, ví dụ checkpoints/best.pt.meta.json.
        meta = {
            "checkpoint": path.name,
            "epoch": epoch,
            "best_val_loss": self.best_val_loss,
            "metrics": metrics.as_dict(),
            "config": to_dict(self.cfg),
        }
        with path.with_suffix(path.suffix + ".meta.json").open("w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2)

    @classmethod
    def load_checkpoint(
        cls, path: str | Path, model: nn.Module, device: torch.device
    ) -> Dict:
        """Nạp trọng số từ checkpoint vào ``model`` và trả về toàn bộ payload.

        Chỉ nạp phần trọng số (``model_state_dict``); optimizer/history vẫn nằm
        trong dict trả về nếu nơi gọi cần dùng.
        """

        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        return checkpoint

    def resume_from_checkpoint(self, path: str | Path) -> bool:
        """Khôi phục đầy đủ trạng thái (model + optimizer + scheduler + epoch + history) để train tiếp.

        Trả về ``True`` nếu nạp thành công, ``False`` nếu file không tồn tại hoặc kiến trúc khác.
        """

        ckpt_path = Path(path)
        if not ckpt_path.exists():
            return False

        checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        try:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        except RuntimeError as exc:
            self.logger.warning("Cannot resume from %s (architecture mismatch): %s", ckpt_path, exc)
            return False

        if "optimizer_state_dict" in checkpoint and checkpoint["optimizer_state_dict"] is not None:
            try:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            except Exception as exc:
                self.logger.warning("Could not restore optimizer state: %s", exc)

        self.start_epoch = int(checkpoint.get("epoch", 0))
        self.best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
        saved_history = checkpoint.get("history")
        if isinstance(saved_history, list):
            self.history = list(saved_history)

        if self.scheduler is not None:
            sched_state = checkpoint.get("scheduler_state_dict")
            if sched_state is not None:
                try:
                    self.scheduler.load_state_dict(sched_state)
                except Exception:
                    pass
            elif not isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                # Checkpoint cũ chưa lưu scheduler_state_dict -> đẩy scheduler tới đúng epoch hiện tại.
                for _ in range(self.start_epoch):
                    self.scheduler.step()

        self.logger.info(
            "Resumed from %s -> continuing at Epoch %d/%d (best_val_loss=%.4f)",
            ckpt_path,
            self.start_epoch + 1,
            self.cfg.train.epochs,
            self.best_val_loss,
        )
        return True


# =============================================================================
# HÀM ĐÁNH GIÁ ĐỘC LẬP (dùng cho scripts/evaluate.py)
# =============================================================================
@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    value_loss_weight: float = 0.5,
) -> EpochMetrics:
    """Đánh giá ``model`` trên ``loader`` mà không cập nhật trọng số.

    Công thức giống hệt lúc validate trong Trainer:
        loss = CrossEntropy(policy) + value_loss_weight * MSE(value)

    ``model`` được chuyển sang eval mode; nơi gọi tự khôi phục train mode nếu cần.
    """

    model.eval()

    policy_criterion = nn.CrossEntropyLoss()
    value_criterion = nn.MSELoss()

    # Cùng bộ meter như trong Trainer._run_epoch.
    loss_meter = AverageMeter("loss")
    policy_meter = AverageMeter("policy")
    value_meter = AverageMeter("value")
    top1_meter = AverageMeter("top1")
    top3_meter = AverageMeter("top3")
    vmae_meter = AverageMeter("vmae")

    for states, targets, values in loader:
        states = states.to(device)
        targets = targets.to(device)
        values = values.to(device)

        # Forward + loss (không backward).
        policy_logits, value_pred = model(states)
        policy_loss = policy_criterion(policy_logits, targets)
        value_loss = value_criterion(value_pred.view(-1), values)
        loss = policy_loss + value_loss_weight * value_loss

        batch_size = states.size(0)
        loss_meter.update(loss.item(), batch_size)
        policy_meter.update(policy_loss.item(), batch_size)
        value_meter.update(value_loss.item(), batch_size)
        vmae_meter.update(value_mae(value_pred, values), batch_size)

        acc = compute_policy_accuracy(policy_logits, targets)
        top1_meter.update(acc["top1"], batch_size)
        top3_meter.update(acc["top3"], batch_size)

    return EpochMetrics(
        loss=loss_meter.avg,
        policy_loss=policy_meter.avg,
        value_loss=value_meter.avg,
        top1=top1_meter.avg,
        top3=top3_meter.avg,
        value_mae=vmae_meter.avg,
    )
