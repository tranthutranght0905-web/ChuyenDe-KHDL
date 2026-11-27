"""Lưu trữ bền vững lịch sử các ván đấu người chơi đấu với AI.

Mỗi ván đấu được lưu trong ``outputs/games_history.json`` dưới dạng danh sách
các dict (mới nhất nằm ở đầu). Dùng ``threading.Lock`` để đảm bảo an toàn khi
nhiều request truy cập đồng thời.
"""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


class GameHistoryStore:
    """Kho lưu lịch sử ván đấu dạng JSON file, thread-safe."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def _read_unlocked(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _write_unlocked(self, items: List[Dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def list_games(self) -> List[Dict[str, Any]]:
        """Trả về toàn bộ lịch sử ván đấu (mới nhất lên đầu)."""
        with self._lock:
            return list(self._read_unlocked())

    def add_game(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Thêm một ván đấu mới vào đầu danh sách và lưu ra đĩa."""
        moves = list(payload.get("moves") or [])
        record: Dict[str, Any] = {
            "id": uuid.uuid4().hex[:12],
            "created_at": datetime.now(timezone.utc).isoformat(),
            "player_color": payload["player_color"],
            "result": payload["result"],
            "termination": payload["termination"],
            "plies": len(moves),
            "moves": moves,
            "pgn": payload.get("pgn", ""),
            "final_fen": payload["final_fen"],
            "checkpoint": payload.get("checkpoint"),
            "temperature": float(payload.get("temperature", 0.0)),
        }
        with self._lock:
            items = self._read_unlocked()
            items.insert(0, record)
            self._write_unlocked(items)
        return record

    def delete_game(self, game_id: str) -> bool:
        """Xoá một ván đấu theo id; trả True nếu tìm thấy và đã xoá."""
        with self._lock:
            items = self._read_unlocked()
            kept = [item for item in items if item.get("id") != game_id]
            if len(kept) == len(items):
                return False
            self._write_unlocked(kept)
            return True

    def clear(self) -> int:
        """Xoá toàn bộ lịch sử; trả về số ván đã xoá."""
        with self._lock:
            items = self._read_unlocked()
            count = len(items)
            if count:
                self._write_unlocked([])
            return count
