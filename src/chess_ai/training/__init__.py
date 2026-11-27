"""Gói con ``training`` — vòng lặp huấn luyện, loss và metrics.

File chính:
    metrics.py : AverageMeter, top-k accuracy, value MAE.
    trainer.py : Trainer (train/validate/checkpoint) và evaluate_model.

Công thức loss tổng:
    loss = CrossEntropy(policy) + value_loss_weight * MSE(value)
"""

from __future__ import annotations

from .metrics import AverageMeter, compute_policy_accuracy, topk_accuracy, value_mae
from .trainer import EpochMetrics, Trainer, evaluate_model

__all__ = [
    "AverageMeter",
    "EpochMetrics",
    "Trainer",
    "compute_policy_accuracy",
    "evaluate_model",
    "topk_accuracy",
    "value_mae",
]
