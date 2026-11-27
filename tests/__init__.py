"""Gói test của dự án.

Chạy toàn bộ:
    python -m pytest -q

Các file:
    test_encoding.py : mã hoá bàn cờ 15 kênh, index 4096, mask nước hợp lệ.
    test_dataset.py  : PGN -> Position -> Dataset/DataLoader, chia theo ván.
    test_model.py    : shape đầu ra và miền giá trị của Value.
    test_api.py      : smoke test các endpoint FastAPI.
"""
