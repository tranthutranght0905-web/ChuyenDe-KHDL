"""Đánh giá một checkpoint trên tập validation (hoặc train).

Script này KHÔNG huấn luyện; nó nạp trọng số đã có rồi đo:
    - loss tổng / policy / value
    - top-1, top-3 accuracy dự đoán nước đi
    - value MAE

Ví dụ::

    python scripts/evaluate.py --checkpoint checkpoints/best.pt \\
        --set data.pgn_path=data/raw/lichess_2013-01.pgn.zst data.max_games=100000
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from chess_ai.config import DEFAULT_CONFIG_PATH, load_config, parse_overrides
from chess_ai.data import build_dataloaders
from chess_ai.evaluation import load_model_from_checkpoint
from chess_ai.training import evaluate_model
from chess_ai.utils import get_logger, resolve_device


def build_arg_parser() -> argparse.ArgumentParser:
    """Khai báo tham số: checkpoint, config, split cần đánh giá."""

    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on the validation set.")
    parser.add_argument("--checkpoint", required=True, help="Path to a .pt checkpoint.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--split", choices=["val", "train"], default="val")
    parser.add_argument("--set", nargs="*", default=[], metavar="section.key=value")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    # Cấu hình + logger + device.
    cfg = load_config(args.config, parse_overrides(args.set))
    logger = get_logger("chess_ai.evaluate")
    device = resolve_device(cfg.train.device)

    # Dựng lại đúng cách chia dữ liệu như lúc train (cùng seed -> cùng split).
    train_loader, val_loader, info = build_dataloaders(
        cfg.data, batch_size=cfg.train.batch_size, seed=cfg.train.seed, logger=logger
    )
    loader = val_loader if args.split == "val" else train_loader
    logger.info("Evaluating on '%s' split (%d positions)", args.split, len(loader.dataset))

    # Nạp model từ checkpoint (kiến trúc lấy từ config đã lưu trong file .pt).
    model, _, _ = load_model_from_checkpoint(args.checkpoint, device=device)

    # Đo metrics, không cập nhật trọng số.
    metrics = evaluate_model(model, loader, device, value_loss_weight=cfg.train.value_loss_weight)

    logger.info("Loss %.4f | policy %.4f | value %.4f", metrics.loss, metrics.policy_loss, metrics.value_loss)
    logger.info(
        "Move prediction: top-1 %.2f%% | top-3 %.2f%% | value MAE %.4f",
        metrics.top1 * 100,
        metrics.top3 * 100,
        metrics.value_mae,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
