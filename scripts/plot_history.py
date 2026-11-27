"""Vẽ biểu đồ loss/accuracy từ file ``history.json``.

    python scripts/plot_history.py --history outputs/history.json

Kết quả mặc định: ``outputs/loss_curve.png`` (2 đồ thị cạnh nhau).
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from chess_ai.evaluation.plots import plot_history_file
from chess_ai.utils import get_logger


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot training history.")
    parser.add_argument("--history", default="outputs/history.json")
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    logger = get_logger("chess_ai.plot")
    path = plot_history_file(args.history, args.output)
    logger.info("Saved plot to %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
