"""Gói con ``training`` — vòng lặp huấn luyện, loss và metrics.

File chính:
    metrics.py : AverageMeter, top-k accuracy, value MAE.
    trainer.py : Trainer (train/validate/checkpoint) và evaluate_model.

Công thức loss tổng:
    loss = CrossEntropy(policy) + value_loss_weight * MSE(value)
"""

from __future__ import annotations

from .alphazero import (
    AlphaZeroTrainMetrics,
    ReplayBuffer,
    SelfPlayDataset,
    SelfPlaySample,
    SelfPlayStats,
    alphazero_loss,
    clone_model,
    generate_self_play_game,
    generate_self_play_games,
    mirror_move_index,
    train_on_replay_buffer,
)
from .metrics import AverageMeter, compute_policy_accuracy, topk_accuracy, value_mae
from .trainer import EpochMetrics, Trainer, evaluate_model

__all__ = [
    "AlphaZeroTrainMetrics",
    "AverageMeter",
    "EpochMetrics",
    "ReplayBuffer",
    "SelfPlayDataset",
    "SelfPlaySample",
    "SelfPlayStats",
    "Trainer",
    "alphazero_loss",
    "clone_model",
    "compute_policy_accuracy",
    "evaluate_model",
    "generate_self_play_game",
    "generate_self_play_games",
    "mirror_move_index",
    "topk_accuracy",
    "train_on_replay_buffer",
    "value_mae",
]
