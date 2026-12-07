"""Huấn luyện mạng Policy–Value.

================================================================================
SCRIPT NÀY LÀM GÌ? (theo đúng thứ tự)
================================================================================
    1. Đọc cấu hình YAML + ghi đè từ --set.
    2. Cố định seed, chọn device (CPU/GPU).
    3. build_dataloaders(): PGN -> train_loader + val_loader.
    4. build_model(): tạo mạng theo ModelConfig.
    5. Trainer.fit(): chạy epochs, lưu best.pt/last.pt/history.json.
    6. plot_history(): vẽ loss_curve.png.

Ví dụ
-----
Chạy thử nhanh với dữ liệu mẫu::

    python scripts/train.py --config configs/default.yaml --set train.epochs=3

Chạy thật với dữ liệu Lichess đã tải::

    python scripts/train.py --config configs/lichess.yaml

Ghi đè tham số trực tiếp::

    python scripts/train.py --set data.pgn_path=data/raw/lichess_2013-01.pgn.zst \\
        data.max_games=5000 train.epochs=20
"""

from __future__ import annotations

import argparse

# Import đầu tiên: thêm src/ vào sys.path + chdir về gốc dự án.
import _bootstrap  # noqa: F401  (side effects: sys.path + cwd)

from chess_ai.config import DEFAULT_CONFIG_PATH, load_config, parse_overrides
from chess_ai.data import build_dataloaders
from chess_ai.evaluation.plots import plot_history
from chess_ai.models import build_model
from chess_ai.training import Trainer
from chess_ai.utils import get_logger, resolve_device, set_seed


def build_arg_parser() -> argparse.ArgumentParser:
    """Khai báo tham số dòng lệnh."""

    parser = argparse.ArgumentParser(description="Train the chess Policy-Value network.")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to a YAML config (defaults to configs/default.yaml).",
    )
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="section.key=value",
        help="Override config values, e.g. --set train.epochs=5 model.channels=64",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Resume training from a checkpoint path, or 'auto' to resume from <checkpoint_dir>/last.pt if present.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Điểm vào chính; trả mã thoát 0 nếu thành công."""

    # --- 1) Cấu hình ---------------------------------------------------------
    args = build_arg_parser().parse_args(argv)
    overrides = parse_overrides(args.set)      # "train.lr=1e-4" -> dict
    cfg = load_config(args.config, overrides)  # YAML + overrides -> Config

    # --- 2) Logger, seed, device --------------------------------------------
    logger = get_logger("chess_ai.train")
    set_seed(cfg.train.seed)
    device = resolve_device(cfg.train.device)

    logger.info("Device: %s", device)
    logger.info("Config: %s", cfg)

    # --- 3) Dữ liệu ----------------------------------------------------------
    train_loader, val_loader, info = build_dataloaders(
        cfg.data, batch_size=cfg.train.batch_size, seed=cfg.train.seed, logger=logger
    )
    logger.info(
        "Dataset: %d train positions, %d val positions", info["train_positions"], info["val_positions"]
    )

    # --- 4) Model ------------------------------------------------------------
    model = build_model(cfg.model).to(device)
    logger.info("Model parameters: %s", f"{model.count_parameters():,}")

    # --- 5) Huấn luyện -------------------------------------------------------
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        device=device,
        logger=logger,
    )
    if args.resume:
        resume_target = (
            trainer.checkpoint_dir / "last.pt"
            if args.resume.lower() == "auto"
            else args.resume
        )
        trainer.resume_from_checkpoint(resume_target)
    history = trainer.fit()

    # --- 6) Vẽ biểu đồ -------------------------------------------------------
    curve_path = plot_history(history, f"{cfg.train.output_dir}/loss_curve.png")
    logger.info("Saved loss curve to %s", curve_path)
    logger.info("Done. Best validation loss: %.4f", trainer.best_val_loss)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
