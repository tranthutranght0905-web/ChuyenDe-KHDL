"""Logger nhỏ để mọi script in ra cùng một định dạng dễ đọc.

Định dạng mỗi dòng log:
    HH:MM:SS | LEVEL   | nội dung

Ví dụ:
    10:08:23 | INFO    | Device: cpu
    10:13:16 | INFO    |   val   | loss 4.8253 | policy 4.3663 | ...
"""

from __future__ import annotations

import logging
import sys

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(message)s"
_DATE_FORMAT = "%H:%M:%S"


def get_logger(name: str = "chess_ai", level: int = logging.INFO) -> logging.Logger:
    """Trả về logger đã cấu hình (chỉ cấu hình một lần cho mỗi tên).

    ``propagate = False`` để tránh log bị in lặp qua root logger.
    """

    logger = logging.getLogger(name)

    # Nếu logger chưa có handler nào thì gắn một handler in ra stdout.
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False

    return logger
