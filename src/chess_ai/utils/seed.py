"""Tiện ích tái lập kết quả (seed) và chọn thiết bị chạy.

Vì sao cần seed? Nhiều bước trong dự án dùng số ngẫu nhiên:
    - xáo trộn thứ tự dữ liệu mỗi epoch (DataLoader shuffle)
    - augmentation lật bàn 50% (ChessDataset)
    - khởi tạo trọng số mạng
    - chia train/val theo ván (split_by_game)
Nếu không cố định seed, mỗi lần chạy cho kết quả khác nhau và rất khó so sánh.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Cố định seed cho mọi thư viện sinh số ngẫu nhiên.

    Tham số:
        seed:          giá trị seed áp cho random, NumPy và PyTorch.
        deterministic: True -> yêu cầu cuDNN dùng kernel tất định. Chậm hơn
                       nhưng tái lập chính xác từng bit trên GPU.
    """

    # Python chuẩn.
    random.seed(seed)
    # Ảnh hưởng đến thứ tự hash (một số cấu trúc dữ liệu).
    os.environ["PYTHONHASHSEED"] = str(seed)
    # NumPy.
    np.random.seed(seed)
    # PyTorch trên CPU và mọi GPU.
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        # Tắt các thuật toán không tất định của cuDNN.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested: str = "auto") -> torch.device:
    """Đổi ``"auto"`` / ``"cpu"`` / ``"cuda"`` thành :class:`torch.device`.

    Quy tắc:
        "auto"            -> dùng CUDA nếu máy có GPU, ngược lại CPU.
        "cuda..." nhưng không có GPU -> tự lùi về CPU (tránh crash).
        giá trị khác       -> dùng đúng như yêu cầu.
    """

    requested = (requested or "auto").lower()

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Người dùng yêu cầu CUDA nhưng máy không có -> lùi về CPU.
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")

    return torch.device(requested)
