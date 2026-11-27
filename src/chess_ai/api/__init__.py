"""Gói con ``api`` — backend FastAPI phục vụ giao diện web React.

Các file:
    app.py              : tạo ứng dụng FastAPI, khai báo toàn bộ route /api/*.
    schemas.py          : các model Pydantic cho request/response.
    service.py          : ModelService — nạp checkpoint và chạy suy luận.
    training_manager.py : TrainingManager — chạy huấn luyện ở thread nền.

Luồng tổng quát:
    React UI  ──HTTP /api/*──►  FastAPI  ──►  ModelService  ──►  PyTorch model
                                     │
                                     └──►  TrainingManager  ──►  Trainer
"""

from __future__ import annotations

from .app import create_app

__all__ = ["create_app"]
