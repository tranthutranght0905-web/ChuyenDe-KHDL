"""Vẽ biểu đồ lịch sử huấn luyện (dùng backend không cần màn hình).

File này đọc ``outputs/history.json`` do Trainer ghi ra và tạo ảnh
``outputs/loss_curve.png`` gồm 2 đồ thị cạnh nhau:

    1. Total loss theo epoch  (train và val)
    2. Policy top-1 accuracy  (train và val)

Dùng ``matplotlib.use("Agg")`` để chạy được trên server/CI không có GUI.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import matplotlib

matplotlib.use("Agg")  # headless-safe: chỉ ghi ảnh ra file, không mở cửa sổ
import matplotlib.pyplot as plt  # noqa: E402


def plot_history(history: List[dict], output_path: str | Path) -> Path:
    """Vẽ đường loss và top-1 từ danh sách history.

    ``history`` có dạng do Trainer tạo::

        [
          {"epoch": 1, "train": {"loss": ..., "top1": ...}, "val": {...}},
          ...
        ]

    Trả về đường dẫn file ảnh đã ghi.
    """

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Tách từng chuỗi số liệu theo epoch.
    epochs = [entry["epoch"] for entry in history]
    train_loss = [entry["train"]["loss"] for entry in history]
    val_loss = [entry["val"]["loss"] for entry in history]
    train_top1 = [entry["train"]["top1"] for entry in history]
    val_top1 = [entry["val"]["top1"] for entry in history]

    # 1 hàng, 2 đồ thị.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # --- Đồ thị 1: loss ------------------------------------------------------
    axes[0].plot(epochs, train_loss, marker="o", label="train")
    axes[0].plot(epochs, val_loss, marker="o", label="val")
    axes[0].set_title("Total loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # --- Đồ thị 2: top-1 accuracy -------------------------------------------
    axes[1].plot(epochs, train_top1, marker="o", label="train")
    axes[1].plot(epochs, val_top1, marker="o", label="val")
    axes[1].set_title("Policy top-1 accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_ylim(0, 1)  # accuracy luôn trong [0,1]
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)  # giải phóng bộ nhớ
    return output_path


def plot_history_file(history_json: str | Path, output_path: Optional[str | Path] = None) -> Path:
    """Đọc ``history.json`` rồi vẽ; mặc định lưu cạnh file JSON."""

    history_json = Path(history_json)
    with history_json.open("r", encoding="utf-8") as handle:
        history = json.load(handle)
    output_path = Path(output_path) if output_path else history_json.with_name("loss_curve.png")
    return plot_history(history, output_path)
