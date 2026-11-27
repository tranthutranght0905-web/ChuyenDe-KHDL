"""Khởi động backend FastAPI phục vụ model cho giao diện React.

    python scripts/serve.py                 # http://127.0.0.1:8001
    python scripts/serve.py --port 8080 --reload

Tài liệu API tự sinh tại ``http://127.0.0.1:8001/docs``.

Nếu đã chạy ``npm run build`` trong ``web/``, backend sẽ phục vụ luôn giao diện
tại ``http://127.0.0.1:8001`` (một cổng duy nhất). Nếu chưa build, hãy chạy
song song ``cd web; npm run dev`` (Vite proxy ``/api`` sang cổng này).
"""

from __future__ import annotations

import argparse
import os

import _bootstrap  # noqa: F401  (sys.path + cwd)

from chess_ai.utils import get_logger


def main(argv: list[str] | None = None) -> int:
    # Import uvicorn ở đây để --help vẫn chạy nhanh nếu thiếu package.
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the chess AI API server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--reload", action="store_true", help="Auto-reload on code changes.")
    args = parser.parse_args(argv)

    logger = get_logger("chess_ai.serve")
    logger.info("Starting API on http://%s:%d  (docs at /docs)", args.host, args.port)

    # Khi dùng --reload, uvicorn chạy tiến trình con; cần PYTHONPATH chứa src/
    # để tiến trình con vẫn import được chess_ai.
    pythonpath = os.environ.get("PYTHONPATH", "")
    src = str(_bootstrap.SRC_DIR)
    if src not in pythonpath.split(os.pathsep):
        os.environ["PYTHONPATH"] = src + (os.pathsep + pythonpath if pythonpath else "")

    uvicorn.run(
        "chess_ai.api.app:app",   # import string để reload hoạt động
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
