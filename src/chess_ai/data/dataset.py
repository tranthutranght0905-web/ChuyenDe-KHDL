"""Biến các ván PGN thành mẫu huấn luyện có giám sát.

================================================================================
LUỒNG DỮ LIỆU TỪ FILE PGN ĐẾN DATALOADER
================================================================================

    data/raw/*.pgn.zst  (hoặc .pgn/.gz/.bz2)
              │
              │  build_positions_from_pgn()
              ▼
    List[Position]  — mỗi Position là MỘT thế cờ kèm nhãn:
              │
              │  split_by_game()   (chia theo VÁN, chống rò rỉ)
              ▼
    train_positions / val_positions
              │
              │  ChessDataset + collate_fn
              ▼
    DataLoader  ->  mỗi batch gồm:
        states  : (B, 15, 8, 8)  float32
        targets : (B,)           int64  — index nước đi đúng (0..4095)
        values  : (B,)           float32 — kết quả ván theo bên đang đi (+1/0/-1)

--------------------------------------------------------------------------------
MỘT "Position" GỒM NHỮNG GÌ?
--------------------------------------------------------------------------------
    game_id       : số thứ tự ván — dùng để chia train/val theo ván.
    fen           : thế cờ TRƯỚC khi đi nước đó.
    last_move_uci : nước đi ngay trước đó (để tô kênh 13/14), có thể None.
    move_uci      : nước đi thực tế con người đã đi  -> NHÃN POLICY.
    value         : kết quả cuối ván theo góc nhìn BÊN ĐANG ĐI -> NHÃN VALUE.

--------------------------------------------------------------------------------
NHÃN VALUE ĐƯỢC TÍNH NHƯ THẾ NÀO?
--------------------------------------------------------------------------------
Kết quả PGN là theo góc nhìn Trắng:
    "1-0"      -> Trắng thắng  -> +1 cho Trắng
    "0-1"      -> Đen thắng    -> -1 cho Trắng
    "1/2-1/2"  -> hoà           ->  0
    "*"        -> chưa xác định ->  0

Nhưng mạng học Value theo góc nhìn BÊN ĐANG ĐI, nên nếu bên đang đi là Đen ta
đảo dấu:
    value = result_value            nếu bên đi là Trắng
    value = -result_value           nếu bên đi là Đen

Ví dụ ván Trắng thắng (result_value = +1):
    thế cờ Trắng đi -> value = +1 (bên đi thắng)
    thế cờ Đen đi   -> value = -1 (bên đi thua)

--------------------------------------------------------------------------------
TẠI SAO LƯU FEN THAY VÌ LƯU TENSOR?
--------------------------------------------------------------------------------
Mỗi tensor 15×8×8 float32 = 3.840 byte. Với 6,7 triệu thế cờ (100.000 ván)
sẽ tốn khoảng 25 GB nếu giữ sẵn tensor trong RAM. Lưu FEN (chuỗi ngắn) tiết
kiệm hơn rất nhiều; tensor được dựng lại trong ``__getitem__`` khi DataLoader
cần.

Ngoài ra, các chuỗi UCI của nước đi được ``sys.intern`` để mọi Position dùng
chung một đối tượng chuỗi (chỉ có tối đa vài nghìn nước UCI khác nhau), và
các giá trị Value +1/0/−1 cũng được tra từ bảng có sẵn. Nhờ vậy 100.000 ván
chỉ tốn khoảng 1,5 GB RAM thay vì hơn 2,3 GB.
"""

from __future__ import annotations

import bz2
import gzip
import random
import sys
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

import chess
import chess.pgn
import torch
from torch.utils.data import DataLoader, Dataset

from .encoding import board_to_tensor, mirror_move, move_to_index

# Kết quả trong header PGN -> giá trị theo góc nhìn TRẮNG.
_RESULT_TO_WHITE: Dict[str, float] = {
    "1-0": 1.0,        # Trắng thắng
    "0-1": -1.0,       # Đen thắng
    "1/2-1/2": 0.0,    # Hoà
    "*": 0.0,          # Chưa xác định / ván chưa kết thúc
}

# Bảng tra giá trị Value theo GÓC NHÌN BÊN ĐANG ĐI.
# Mục đích: dùng lại đúng các đối tượng float 1.0 / 0.0 / -1.0 thay vì tạo
# float mới cho từng thế cờ. Với 6,7 triệu thế cờ, việc này tiết kiệm khoảng
# 160 MB RAM (mỗi đối tượng float trong Python tốn ~24 byte).
_VALUE_WHITE_TO_MOVE: Dict[float, float] = {1.0: 1.0, 0.0: 0.0, -1.0: -1.0}
_VALUE_BLACK_TO_MOVE: Dict[float, float] = {1.0: -1.0, 0.0: 0.0, -1.0: 1.0}


class Position(NamedTuple):
    """Một mẫu huấn luyện (xem docstring đầu file để hiểu từng trường)."""

    game_id: int
    fen: str
    last_move_uci: Optional[str]
    move_uci: str
    value: float


# =============================================================================
# ĐỌC FILE PGN (kể cả file nén)
# =============================================================================
def _open_text(path: str | Path):
    """Mở file PGN, tự động xử lý nén ``.gz`` / ``.bz2`` / ``.zst``.

    Trả về một file-like object ở chế độ text. Với ``.zst`` cần cài thêm gói
    ``zstandard`` (pip install zstandard).
    """

    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".gz":
        # gzip có sẵn trong thư viện chuẩn.
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    if suffix == ".bz2":
        # bz2 cũng có sẵn trong thư viện chuẩn.
        return bz2.open(path, "rt", encoding="utf-8", errors="ignore")
    if suffix == ".zst":
        # zstd là thư viện ngoài, chỉ cần khi đọc dump Lichess.
        try:
            import zstandard  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "Reading .zst files requires the 'zstandard' package: pip install zstandard"
            ) from exc
        return zstandard.open(path, "rt", encoding="utf-8", errors="ignore")

    # File PGN thường.
    return path.open("r", encoding="utf-8", errors="ignore")


def _header_elo(value: Optional[str]) -> int:
    """Đọc Elo từ header PGN; trả 0 nếu thiếu hoặc không phải số."""

    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0


# =============================================================================
# BƯỚC 1: PGN -> DANH SÁCH Position
# =============================================================================
def build_positions_from_pgn(
    pgn_path: str | Path,
    max_games: Optional[int] = None,
    min_elo: int = 0,
    logger=None,
) -> List[Position]:
    """Đọc ``pgn_path`` và trả về danh sách phẳng các :class:`Position`.

    Tham số:
        pgn_path:  đường dẫn PGN (có thể nén .gz/.bz2/.zst).
        max_games: dừng sau khi CHẤP NHẬN đủ số ván này (None = đọc hết).
        min_elo:   bỏ ván nếu CẢ HAI kỳ thủ đều dưới mức Elo này.
        logger:    logger tuỳ chọn để in tiến độ.

    Với mỗi nước đi trong ván, ta tạo một Position cho THẾ CỜ TRƯỚC khi đi,
    với nhãn Policy là chính nước đi đó.
    """

    positions: List[Position] = []
    accepted = 0   # số ván được dùng
    skipped = 0    # số ván bị bỏ (Elo thấp hoặc lỗi PGN)

    with _open_text(pgn_path) as handle:
        # Đọc lần lượt từng ván cho đến khi hết file hoặc đủ max_games.
        while max_games is None or accepted < max_games:
            try:
                game = chess.pgn.read_game(handle)
            except Exception:  # pragma: no cover - PGN hỏng thì dừng an toàn
                break
            if game is None:
                break  # hết file

            headers = game.headers
            white_elo = _header_elo(headers.get("WhiteElo"))
            black_elo = _header_elo(headers.get("BlackElo"))

            # --- Lọc Elo: chỉ bỏ khi CẢ HAI đều yếu -------------------------
            if min_elo and max(white_elo, black_elo) < min_elo:
                skipped += 1
                continue

            # --- Kết quả ván, quy về góc nhìn Trắng --------------------------
            result_value = _RESULT_TO_WHITE.get(headers.get("Result", "*"), 0.0)

            try:
                board = game.board()               # bàn cờ ở thế ban đầu
                last_move: Optional[chess.Move] = None

                # mainline_moves() duyệt các nước đi chính của ván (bỏ biến).
                for move in game.mainline_moves():
                    side_to_move = board.turn

                    # Đổi dấu nếu bên đang đi là Đen (xem giải thích đầu file).
                    # Tra từ bảng để dùng lại đối tượng float, tiết kiệm RAM.
                    value = (
                        _VALUE_WHITE_TO_MOVE[result_value]
                        if side_to_move == chess.WHITE
                        else _VALUE_BLACK_TO_MOVE[result_value]
                    )

                    # sys.intern: mọi thế cờ có cùng nước đi sẽ trỏ chung một
                    # chuỗi UCI (ví dụ "e2e4"), thay vì mỗi Position giữ một
                    # bản sao chuỗi riêng. Tiết kiệm ~700 MB khi có 6,7 triệu
                    # thế cờ. Giá trị chuỗi và phép so sánh không thay đổi.
                    move_uci = sys.intern(move.uci())
                    last_move_uci = (
                        sys.intern(last_move.uci()) if last_move is not None else None
                    )

                    positions.append(
                        Position(
                            game_id=accepted,
                            fen=board.fen(),
                            last_move_uci=last_move_uci,
                            move_uci=move_uci,
                            value=value,
                        )
                    )

                    # Đi nước đi để sang thế cờ kế tiếp.
                    board.push(move)
                    last_move = move

            except Exception:  # pragma: no cover - ván lỗi thì bỏ qua
                skipped += 1
                continue

            accepted += 1

            # Cứ 100 ván in tiến độ một lần.
            if logger is not None and accepted % 100 == 0:
                logger.info(
                    "Parsed %d games (%d positions, %d skipped)",
                    accepted,
                    len(positions),
                    skipped,
                )

    if logger is not None:
        logger.info(
            "Finished parsing: %d games, %d positions (%d skipped)",
            accepted,
            len(positions),
            skipped,
        )
    return positions


def build_random_positions(
    num_games: int = 5,
    seed: int = 0,
    max_plies: int = 40,
) -> List[Position]:
    """Sinh dữ liệu từ nước đi NGẪU NHIÊN — chỉ để smoke-test pipeline.

    Nước đi ngẫu nhiên không mang tín hiệu cờ vua, nhãn Value luôn = 0 (hoà).
    Dùng để kiểm tra toàn bộ luồng chạy trước khi tải dữ liệu thật.
    """

    rng = random.Random(seed)
    positions: List[Position] = []

    for game_id in range(num_games):
        board = chess.Board()
        last_move: Optional[chess.Move] = None
        plies: List[Position] = []

        # Mỗi ván đi ngẫu nhiên từ 5 đến max_plies nước.
        for _ in range(rng.randint(5, max_plies)):
            if board.is_game_over():
                break
            move = rng.choice(list(board.legal_moves))
            plies.append(
                Position(
                    game_id=game_id,
                    fen=board.fen(),
                    last_move_uci=last_move.uci() if last_move is not None else None,
                    move_uci=move.uci(),
                    value=0.0,  # ngẫu nhiên -> coi như hoà
                )
            )
            board.push(move)
            last_move = move
        positions.extend(plies)

    return positions


# =============================================================================
# BƯỚC 2: CHIA TRAIN / VALIDATION THEO VÁN
# =============================================================================
def split_by_game(
    positions: List[Position],
    val_split: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Position], List[Position]]:
    """Chia vị trí thành train/val **theo ván** để tránh rò rỉ dữ liệu.

    Nếu chia theo từng thế cờ, hai thế cờ gần như giống nhau trong cùng một ván
    có thể rơi vào cả train và val -> mô hình "học thuộc" và điểm val bị thổi
    phồng. Gom theo ``game_id`` đảm bảo toàn bộ ván chỉ nằm ở một phía.

    Cách làm:
        1. Lấy danh sách game_id duy nhất, xáo trộn với seed cố định.
        2. Lấy ``round(n_game * val_split)`` ván đầu làm validation.
        3. Mọi Position thuộc các ván đó -> val; còn lại -> train.
    """

    game_ids = sorted({p.game_id for p in positions})
    rng = random.Random(seed)
    rng.shuffle(game_ids)

    n_val = int(round(len(game_ids) * val_split))
    val_ids = set(game_ids[:n_val])

    train = [p for p in positions if p.game_id not in val_ids]
    val = [p for p in positions if p.game_id in val_ids]

    # Nếu val_split quá nhỏ khiến val rỗng, lấy tạm 1 mẫu cuối của train
    # để các phép đánh giá không bị chia cho 0.
    if not val and train:
        val = train[-1:]
        train = train[:-1]
    return train, val


# =============================================================================
# BƯỚC 3: DATASET CHO PYTORCH
# =============================================================================
class ChessDataset(Dataset):
    """``torch.utils.data.Dataset`` bọc danh sách :class:`Position`.

    ``__getitem__`` trả về bộ ba ``(state, target, value)``:
        state : tensor (15, 8, 8) — đầu vào mạng
        target: int 0..4095       — index nước đi đúng (nhãn Policy)
        value : tensor scalar     — +1/0/-1 theo bên đang đi (nhãn Value)

    Khi ``augment=True``, mỗi mẫu có 50% khả năng được lật bàn + đổi màu.
    Cờ vua đối xứng qua phép biến đổi này, và vì cả lượt đi lẫn nhãn Value đều
    được nhìn từ bên đang đi, nhãn Value KHÔNG cần đổi dấu.
    """

    def __init__(self, positions: List[Position], augment: bool = False):
        self.positions = positions
        self.augment = augment

    def __len__(self) -> int:
        # DataLoader dùng hàm này để biết số mẫu mỗi epoch.
        return len(self.positions)

    def __getitem__(self, index: int):
        pos = self.positions[index]

        # Dựng lại bàn cờ và các nước đi từ chuỗi đã lưu.
        board = chess.Board(pos.fen)
        last_move = (
            chess.Move.from_uci(pos.last_move_uci) if pos.last_move_uci else None
        )
        move = chess.Move.from_uci(pos.move_uci)

        # --- Augmentation: lật bàn + đổi màu (50% xác suất) -----------------
        if self.augment and random.random() < 0.5:
            board = board.mirror()  # đổi màu mọi quân + lật bàn + đổi lượt đi
            last_move = mirror_move(last_move) if last_move is not None else None
            move = mirror_move(move)

        # --- Chuyển sang tensor/số ------------------------------------------
        state = board_to_tensor(board, last_move)
        target = move_to_index(move)
        value = torch.tensor(pos.value, dtype=torch.float32)
        return state, target, value


def collate_fn(batch):
    """Gộp nhiều mẫu thành một batch, ép đúng dtype cho vòng huấn luyện.

    DataLoader gọi hàm này với ``batch`` là list các kết quả ``__getitem__``.
    Kết quả:
        states  : (B, 15, 8, 8) float32
        targets : (B,)          int64   (CrossEntropyLoss cần long)
        values  : (B,)          float32
    """

    states = torch.stack([item[0] for item in batch]).float()
    targets = torch.tensor([item[1] for item in batch], dtype=torch.long)
    values = torch.stack([item[2] for item in batch]).float()
    return states, targets, values


# =============================================================================
# BƯỚC 4: HÀM TỔNG HỢP — CONFIG -> DATALOADER
# =============================================================================
def build_dataloaders(
    data_cfg,
    batch_size: int,
    seed: int = 42,
    logger=None,
) -> Tuple[DataLoader, DataLoader, Dict[str, int]]:
    """Hàm cấp cao: cấu hình dữ liệu -> ``(train_loader, val_loader, info)``.

    ``info`` chứa số thế cờ mỗi tập, tiện để ghi log:
        {"train_positions": 191650, "val_positions": 10157}

    Đây là hàm được gọi bởi ``scripts/train.py`` và API ``/api/train``.
    """

    # Kiểm tra file tồn tại trước, báo lỗi thân thiện nếu thiếu.
    if not Path(data_cfg.pgn_path).exists():
        raise FileNotFoundError(
            f"PGN file not found: {data_cfg.pgn_path}. "
            "Run 'python scripts/make_sample_data.py' or 'scripts/download_data.py' first."
        )

    # Bước 1: PGN -> List[Position].
    positions = build_positions_from_pgn(
        data_cfg.pgn_path,
        max_games=data_cfg.max_games,
        min_elo=data_cfg.min_elo,
        logger=logger,
    )

    # Cắt bớt nếu cấu hình giới hạn số thế cờ.
    if data_cfg.max_samples is not None:
        positions = positions[: data_cfg.max_samples]
    if not positions:
        raise RuntimeError("No positions were produced from the PGN file.")

    # Bước 2: chia theo ván.
    train_pos, val_pos = split_by_game(positions, data_cfg.val_split, seed)

    # Bước 3: DataLoader cho train — shuffle=True để mỗi epoch thứ tự khác nhau.
    train_loader = DataLoader(
        ChessDataset(train_pos, augment=data_cfg.augment),
        batch_size=batch_size,
        shuffle=True,
        num_workers=data_cfg.num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),  # tăng tốc copy lên GPU nếu có
        drop_last=False,                        # giữ cả batch cuối (có thể nhỏ hơn)
    )

    # DataLoader cho validation — KHÔNG shuffle, KHÔNG augment (đánh giá khách quan).
    val_loader = DataLoader(
        ChessDataset(val_pos, augment=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=data_cfg.num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    info = {"train_positions": len(train_pos), "val_positions": len(val_pos)}
    return train_loader, val_loader, info
