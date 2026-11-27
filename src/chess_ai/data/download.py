"""Tải dữ liệu PGN tham khảo hoặc sinh file mẫu để chạy offline.

Có 2 cách lấy dữ liệu:

1. :func:`download_file` — tải file PGN (có thể nén .gz/.bz2/.zst) từ URL,
   ví dụ dump hàng tháng của Lichess tại https://database.lichess.org.

2. :func:`generate_sample_pgn` — sinh file PGN nhỏ bằng nước đi ngẫu nhiên,
   để kiểm tra pipeline mà không cần mạng.

Lưu ý: dữ liệu sinh ngẫu nhiên chỉ là "nhiễu", KHÔNG dùng để huấn luyện thật.
"""

from __future__ import annotations

import random
import shutil
import urllib.request
from pathlib import Path
from typing import Optional

import chess
import chess.pgn

# URL dump Lichess chuẩn tháng 2013-01 (file nhỏ, ~18 MB — phù hợp chạy thử).
# Các tháng khác có thể rất lớn (hàng trăm MB đến vài GB).
LICHESS_STANDARD_URL = (
    "https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst"
)


def download_file(
    url: str,
    dest: str | Path,
    timeout: int = 120,
    logger=None,
) -> Path:
    """Tải ``url`` về ``dest`` theo từng khối 1 MiB và trả về đường dẫn đích.

    Dùng streaming (đọc/ghi từng khối) thay vì tải cả file vào RAM, nên tải
    được file vài GB mà không tốn bộ nhớ.
    """

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if logger is not None:
        logger.info("Downloading %s -> %s", url, dest)

    with urllib.request.urlopen(url, timeout=timeout) as response, dest.open("wb") as out:
        # response.length có thể là None nếu server không gửi Content-Length.
        total = response.length or -1
        downloaded = 0
        chunk = 1 << 20  # 1 MiB

        while True:
            block = response.read(chunk)
            if not block:
                break  # hết dữ liệu
            out.write(block)
            downloaded += len(block)

            # Cứ khoảng 20 MiB in tiến độ một lần (nếu biết tổng dung lượng).
            if logger is not None and total > 0 and downloaded % (20 * chunk) < chunk:
                pct = 100 * downloaded / total
                logger.info("  %.1f%% (%.1f MB / %.1f MB)", pct, downloaded / 1e6, total / 1e6)

    if logger is not None:
        logger.info("Saved %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
    return dest


def generate_sample_pgn(
    dest: str | Path,
    num_games: int = 20,
    seed: int = 0,
    max_plies: int = 60,
) -> Path:
    """Ghi ``num_games`` ván đi ngẫu nhiên vào ``dest``.

    Chỉ dùng để smoke-test: nước đi ngẫu nhiên không có tín hiệu cờ vua nên
    model huấn luyện trên đó không thể chơi giỏi. Dùng PGN thật để học.
    """

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    with dest.open("w", encoding="utf-8") as handle:
        for game_index in range(num_games):
            # Tạo đối tượng Game rỗng và đặt header.
            game = chess.pgn.Game()
            game.headers["Event"] = "Random sample (pipeline smoke test)"
            game.headers["Site"] = "Local"
            game.headers["White"] = f"Random-{game_index}"
            game.headers["Black"] = f"Random-{game_index}"
            game.headers["Result"] = "*"

            board = game.board()
            node = game

            # Đi ngẫu nhiên từ 10 đến max_plies nước.
            for _ in range(rng.randint(10, max_plies)):
                if board.is_game_over():
                    break
                move = rng.choice(list(board.legal_moves))
                node = node.add_variation(move)  # gắn nước vào cây PGN
                board.push(move)

            # Cập nhật kết quả thật của ván (thường là "*" vì ngẫu nhiên hiếm khi kết thúc).
            game.headers["Result"] = board.result(claim_draw=True)

            # Ghi PGN ra file, cách nhau một dòng trống.
            handle.write(str(game))
            handle.write("\n\n")

    return dest


def _default_dest_from_url(url: str) -> Path:
    """Lấy tên file từ URL và đặt mặc định trong ``data/raw``."""

    name = url.rstrip("/").split("/")[-1] or "downloaded.pgn"
    return Path("data/raw") / name


def main(argv: Optional[list[str]] = None) -> int:
    """Điểm vào CLI (được ``scripts/download_data.py`` gọi)."""

    import argparse

    from ..utils.logging_utils import get_logger

    parser = argparse.ArgumentParser(description="Download or generate PGN data.")
    parser.add_argument("--url", default=None, help="URL of a PGN file to download")
    parser.add_argument("--dest", default=None, help="Destination path")
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        metavar="N",
        help="Instead of downloading, generate N random games locally",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    logger = get_logger("chess_ai.download")

    # Chế độ sinh dữ liệu mẫu.
    if args.sample:
        dest = Path(args.dest) if args.dest else Path("data/raw/sample_games.pgn")
        path = generate_sample_pgn(dest, num_games=args.sample, seed=args.seed)
        logger.info("Generated %d random games at %s", args.sample, path)
        return 0

    # Chế độ tải file (mặc định dùng URL Lichess nhỏ).
    url = args.url or LICHESS_STANDARD_URL
    dest = Path(args.dest) if args.dest else _default_dest_from_url(url)
    download_file(url, dest, logger=logger)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
