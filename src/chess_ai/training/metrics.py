"""Các chỉ số (metrics) và tiện ích theo dõi trong quá trình huấn luyện.

================================================================================
CÁC CÔNG THỨC ĐƯỢC DÙNG
================================================================================
Gọi B = số mẫu trong batch, C = 4096 lớp Policy.

1) Top-k accuracy (độ chính xác dự đoán nước đi):
       acc_k = (1/B) * Σ_i [ target_i ∈ TopK(logits_i, k) ]

   Nghĩa là: với mỗi thế cờ, lấy k nước có điểm cao nhất; nếu nước đi thật nằm
   trong đó thì tính là đúng. Top-1 = đoán trúng ngay nước đầu; top-3 = nước
   thật nằm trong 3 gợi ý đầu.

2) Value MAE (sai số tuyệt đối trung bình của Value):
       MAE = (1/B) * Σ_i | value_pred_i - value_target_i |

   Value nằm trong [-1, 1] nên MAE càng nhỏ càng tốt (0 = hoàn hảo).

3) AverageMeter: cộng dồn giá trị theo trọng số là số mẫu, nhờ vậy trung bình
   cuối epoch đúng kể cả khi batch cuối nhỏ hơn các batch khác.
"""

from __future__ import annotations

from typing import Dict

import torch


class AverageMeter:
    """Theo dõi trung bình cộng dồn của một số vô hướng (ví dụ loss).

    Cách dùng::

        meter = AverageMeter("loss")
        meter.update(loss_value, n=batch_size)   # mỗi batch
        print(meter.avg)                          # trung bình có trọng số
    """

    def __init__(self, name: str = ""):
        self.name = name
        self.reset()

    def reset(self) -> None:
        """Xoá bộ đếm để bắt đầu epoch mới."""
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        """Cộng thêm ``value`` cho ``n`` mẫu.

        ``value`` thường là loss trung bình của batch; nhân với ``n`` để quy về
        tổng, sau đó chia cho tổng số mẫu ở cuối.
        """
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        """Trung bình hiện tại; trả 0 nếu chưa có mẫu nào."""
        return self.sum / self.count if self.count else 0.0

    def __str__(self) -> str:  # pragma: no cover - chỉ để in cho đẹp
        return f"{self.name}={self.avg:.4f}"


@torch.no_grad()
def topk_accuracy(logits: torch.Tensor, targets: torch.Tensor, k: int = 1) -> float:
    """Tỉ lệ dòng mà target nằm trong top-``k`` logits.

    Tham số:
        logits:  ``(B, num_classes)`` — điểm thô của mô hình.
        targets: ``(B,)``             — chỉ số lớp đúng.
        k:       số dự đoán được tính là đúng.

    Trả về:
        float trong [0, 1].

    Ví dụ: logits top-3 của một dòng là [10, 4, 7], target = 7 -> đúng.
    """

    if logits.numel() == 0:
        return 0.0

    # Không lấy nhiều hơn số lớp hiện có.
    k = min(k, logits.size(1))

    # indices: (B, k) — vị trí của k điểm cao nhất trên mỗi dòng.
    topk = logits.topk(k, dim=1).indices

    # So sánh target (B,1) với từng cột của topk (B,k) -> (B,k) bool.
    # .any(dim=1) -> (B,) True nếu target xuất hiện ở bất kỳ cột nào.
    correct = topk.eq(targets.view(-1, 1)).any(dim=1)

    # Trung bình của vector bool (ép float) = tỉ lệ đúng.
    return correct.float().mean().item()


@torch.no_grad()
def value_mae(value_pred: torch.Tensor, value_target: torch.Tensor) -> float:
    """Sai số tuyệt đối trung bình giữa Value dự đoán và Value thật.

    Công thức: ``mean(|value_pred - value_target|)``.
    """

    if value_pred.numel() == 0:
        return 0.0
    # .view(-1) để đưa cả hai về vector 1 chiều trước khi trừ.
    return (value_pred.view(-1) - value_target.view(-1)).abs().mean().item()


def compute_policy_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    """Tính top-1 và top-3 trong một lần gọi (dùng trong vòng train/val)."""

    return {
        "top1": topk_accuracy(logits, targets, k=1),
        "top3": topk_accuracy(logits, targets, k=3),
    }
