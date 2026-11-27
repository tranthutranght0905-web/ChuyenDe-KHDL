"""Gói con ``utils`` — các tiện ích dùng chung.

    logging_utils.py : get_logger() — logger thống nhất cho mọi script.
    seed.py          : set_seed() và resolve_device().
"""

from __future__ import annotations

from .logging_utils import get_logger
from .seed import resolve_device, set_seed

__all__ = ["get_logger", "resolve_device", "set_seed"]
