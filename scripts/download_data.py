"""Tải bộ dữ liệu PGN (ví dụ dump hàng tháng của Lichess).

Ví dụ::

    # Tải tháng mặc định của Lichess vào data/raw/
    python scripts/download_data.py

    # Chỉ định URL và đích
    python scripts/download_data.py --url https://.../games.pgn.zst --dest data/raw/lichess.pgn.zst

Script chỉ là lớp mỏng gọi ``chess_ai.data.download.main``.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

from chess_ai.data.download import main as download_main


if __name__ == "__main__":
    raise SystemExit(download_main())
