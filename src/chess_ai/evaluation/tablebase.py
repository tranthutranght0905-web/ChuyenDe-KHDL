"""Tra cứu bảng tàn cuộc Syzygy Endgame Tablebase (Offline ≤ 5 quân & Online ≤ 7 quân).

Hoạt động hoàn toàn độc lập, an toàn (fail-safe):
    1. Ưu tiên tra file Syzygy cục bộ trong ``data/syzygy/`` (<= 5 quân, < 1 ms).
    2. Nếu không có file cục bộ và ``allow_online=True``, gọi API miễn phí của
       Lichess Tablebase (``https://tablebase.lichess.ovh/standard`` — hỗ trợ
       tới <= 7 quân) với timeout rất ngắn (mặc định 0.35s) và cache LRU.
    3. Nếu mất mạng, quá thời gian, hoặc bàn cờ còn > 7 quân / còn quyền nhập
       thành -> trả về ``None`` để Batched MCTS xử lý như bình thường.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Optional, Tuple

import chess
import chess.syzygy

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_SYZYGY_DIR = _PROJECT_ROOT / "data" / "syzygy"
_LICHESS_TB_URL = "https://tablebase.lichess.ovh/standard"

# Cache LRU cho kết quả tra cứu online (tránh gọi mạng lặp lại cho cùng thế cờ).
_TB_CACHE: "OrderedDict[str, Optional[Tuple[str, float]]]" = OrderedDict()
_TB_CACHE_MAX = 2048
_HTTP_CLIENT = None

# Cache đối tượng Syzygy Tablebase offline nếu người dùng có thư mục data/syzygy/.
_OFFLINE_TB_PATH: Optional[Path] = None
_OFFLINE_TB: Optional[chess.syzygy.Tablebase] = None


def _count_pieces(board: chess.Board) -> int:
    return int(board.occupied).bit_count()


def _probe_offline(board: chess.Board, syzygy_dir: Path) -> Optional[Tuple[chess.Move, float]]:
    """Tra cứu file Syzygy cục bộ (.rtbw / .rtbz) nếu có trên máy."""
    global _OFFLINE_TB_PATH, _OFFLINE_TB

    if _count_pieces(board) > 5 or not syzygy_dir.exists():
        return None

    if _OFFLINE_TB is None or _OFFLINE_TB_PATH != syzygy_dir:
        has_files = any(syzygy_dir.glob("*.rtbw")) or any(syzygy_dir.glob("*.rtbz"))
        if not has_files:
            return None
        try:
            _OFFLINE_TB = chess.syzygy.open_tablebase(str(syzygy_dir))
            _OFFLINE_TB_PATH = syzygy_dir
        except Exception:
            return None

    best_move: Optional[chess.Move] = None
    best_rank: Optional[Tuple[int, int]] = None  # (wdl_for_us, dtz_priority)
    best_wdl = 0

    for move in board.legal_moves:
        board.push(move)
        try:
            if board.is_checkmate():
                board.pop()
                return move, 1.0
            child_wdl = _OFFLINE_TB.get_wdl(board)
            child_dtz = _OFFLINE_TB.get_dtz(board)
        except Exception:
            child_wdl = None
            child_dtz = None
        finally:
            board.pop()

        if child_wdl is None:
            continue

        # Đảo dấu từ góc nhìn đối thủ sang góc nhìn của ta.
        our_wdl = -int(child_wdl)
        our_dtz = -int(child_dtz) if child_dtz is not None else 0

        # Ưu tiên: thắng nhanh nhất (dtz dương nhỏ nhất), hoà, thua chậm nhất (dtz âm lớn nhất).
        if our_wdl > 0:
            dtz_key = -abs(our_dtz) if our_dtz != 0 else -1000
        elif our_wdl < 0:
            dtz_key = abs(our_dtz)
        else:
            dtz_key = 0

        rank = (our_wdl, dtz_key)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_move = move
            best_wdl = our_wdl

    if best_move is None:
        return None

    val = 0.99 if best_wdl > 0 else (-0.99 if best_wdl < 0 else 0.0)
    return best_move, val


def _probe_online(board: chess.Board, timeout_sec: float = 0.8) -> Optional[Tuple[chess.Move, float]]:
    """Tra cứu Lichess Syzygy Tablebase API miễn phí (<= 7 quân)."""
    global _HTTP_CLIENT
    epd = board.epd()
    if epd in _TB_CACHE:
        _TB_CACHE.move_to_end(epd)
        cached = _TB_CACHE[epd]
        if cached is None:
            return None
        uci, val = cached
        move = chess.Move.from_uci(uci)
        if board.is_legal(move):
            return move, val
        return None

    try:
        import httpx

        if _HTTP_CLIENT is None:
            _HTTP_CLIENT = httpx.Client(
                headers={"Accept": "application/json"},
                follow_redirects=True,
            )
        resp = _HTTP_CLIENT.get(
            _LICHESS_TB_URL,
            params={"fen": board.fen()},
            timeout=timeout_sec,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
    except Exception:
        return None

    moves = data.get("moves") or []
    if not moves:
        return None

    # Lichess API trả danh sách moves đã sắp xếp tối ưu từ tốt nhất -> kém nhất.
    best_entry = moves[0]
    uci = best_entry.get("uci")
    if not uci:
        return None

    try:
        move = chess.Move.from_uci(uci)
    except ValueError:
        return None
    if not board.is_legal(move):
        return None

    category = str(data.get("category", "")).lower()
    if category in ("win", "maybe-win", "cursed-win"):
        val = 0.99
    elif category in ("loss", "maybe-loss"):
        val = -0.99
    else:
        val = 0.0

    _TB_CACHE[epd] = (uci, val)
    if len(_TB_CACHE) > _TB_CACHE_MAX:
        _TB_CACHE.popitem(last=False)

    return move, val


def probe_endgame_tablebase(
    board: chess.Board,
    syzygy_dir: Optional[Path] = None,
    allow_online: bool = True,
    timeout_sec: float = 0.8,
) -> Optional[Tuple[chess.Move, float]]:
    """Trả về ``(best_move, value)`` nếu thế cờ thuộc bảng tàn cuộc Syzygy (<= 7 quân).

    Trả về ``None`` nếu bàn cờ còn > 7 quân, còn quyền nhập thành, ván đã kết thúc,
    hoặc không thể tra cứu (khi đó hệ thống rơi về Batched MCTS bình thường).
    """
    if board.castling_rights or board.is_game_over(claim_draw=True):
        return None

    n_pieces = _count_pieces(board)
    if n_pieces > 7 or n_pieces < 2:
        return None

    tb_dir = syzygy_dir if syzygy_dir is not None else _DEFAULT_SYZYGY_DIR
    offline = _probe_offline(board, tb_dir)
    if offline is not None:
        return offline

    if allow_online:
        return _probe_online(board, timeout_sec=timeout_sec)

    return None
