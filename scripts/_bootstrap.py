"""Bootstrap dùng chung cho mọi script trong ``scripts/``.

Vì sao cần file này?
    1. Thêm thư mục ``src/`` vào ``sys.path`` để ``import chess_ai`` chạy được
       ngay cả khi chưa ``pip install -e .``.
    2. Chuyển working directory về thư mục gốc dự án, để các đường dẫn tương đối
       trong config (``data/...``, ``checkpoints/``, ``outputs/``) luôn đúng dù
       bạn chạy script từ bất kỳ đâu.

Cách dùng: đầu mỗi script chỉ cần ``import _bootstrap``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# scripts/_bootstrap.py -> parents[1] = thư mục gốc dự án.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

# Thêm src/ vào đầu sys.path (ưu tiên cao nhất).
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Đổi cwd về gốc dự án để đường dẫn tương đối ổn định.
os.chdir(PROJECT_ROOT)
