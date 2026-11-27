"""Sinh file PGN đi ngẫu nhiên để smoke-test (không cần tải dữ liệu).

    python scripts/make_sample_data.py --games 30 --output data/raw/sample_games.pgn

Lưu ý: ván đi ngẫu nhiên chỉ là "nhiễu"; nó chứng minh pipeline chạy được,
không giúp model học cờ. Muốn học thật, dùng ``data/sample_games.pgn`` (4 ván
nổi tiếng) hoặc tải dữ liệu Lichess.
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from chess_ai.data.download import generate_sample_pgn
from chess_ai.utils import get_logger


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a random-play sample PGN.")
    parser.add_argument("--games", type=int, default=30)
    parser.add_argument("--output", default="data/raw/sample_games.pgn")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-plies", type=int, default=60)
    args = parser.parse_args(argv)

    logger = get_logger("chess_ai.sample")
    path = generate_sample_pgn(
        args.output, num_games=args.games, seed=args.seed, max_plies=args.max_plies
    )
    logger.info("Wrote %d random games to %s", args.games, path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
