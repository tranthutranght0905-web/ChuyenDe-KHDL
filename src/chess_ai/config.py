"""Cấu hình của dự án: dataclass có kiểu + đọc YAML + ghi đè từ dòng lệnh.

================================================================================
CẤU HÌNH NẰM Ở ĐÂU VÀ ĐƯỢC DÙNG NHƯ THẾ NÀO?
================================================================================
- File YAML mặc định : ``configs/default.yaml``  (chạy thử với dữ liệu mẫu)
- File YAML Lichess  : ``configs/lichess.yaml``  (dữ liệu thật, cấu hình cho CPU)
- Hàm đọc file       : :func:`load_config`  -> trả về một :class:`Config`
- Ghi đè nhanh CLI   : ``--set train.lr=1e-4 train.epochs=5``
  (:func:`parse_overrides` biến chuỗi ``"train.lr=1e-4"`` thành dict lồng nhau)

Có 3 nhóm cấu hình:

* :class:`DataConfig`  – dữ liệu đầu vào: file PGN, số ván, lọc Elo, chia val…
* :class:`ModelConfig` – kiến trúc mạng: 15 kênh vào, 64 kênh, 6 residual block…
* :class:`TrainConfig` – quá trình huấn luyện: epoch, batch, learning rate…

Một :class:`Config` hoàn chỉnh được lưu kèm trong checkpoint. Nhờ vậy khi nạp
lại model, ta dựng đúng kiến trúc mà không cần nhớ tham số đã dùng.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import yaml


# =============================================================================
# 1. CẤU HÌNH DỮ LIỆU (section "data" trong file YAML)
# =============================================================================
@dataclass
class DataConfig:
    """Mọi thứ liên quan đến việc biến file PGN thành tensor để huấn luyện."""

    # Đường dẫn file PGN. Hỗ trợ .pgn, .pgn.gz, .pgn.bz2, .pgn.zst.
    # Mặc định là 4 ván mẫu để chạy được ngay, không cần tải dữ liệu.
    pgn_path: str = "data/sample_games.pgn"

    # Chỉ đọc tối đa bao nhiêu VÁN (None = đọc hết file).
    # Đây là số ván được CHẤP NHẬN sau khi lọc Elo, không phải số thế cờ.
    max_games: Optional[int] = None

    # Lọc chất lượng: bỏ ván mà CẢ HAI người chơi đều dưới mức Elo này.
    # Điều kiện bỏ: max(WhiteElo, BlackElo) < min_elo.
    min_elo: int = 0

    # Tỉ lệ VÁN dành cho validation, ví dụ 0.1 = 10% số ván.
    # Chia theo ván (game_id) chứ không theo từng thế cờ, để tránh rò rỉ dữ liệu
    # vì các thế cờ trong cùng một ván rất giống nhau.
    val_split: float = 0.1

    # Số tiến trình con dùng để nạp dữ liệu (0 = nạp trong tiến trình chính).
    num_workers: int = 0

    # Bật tăng cường dữ liệu: lật bàn + đổi màu ngẫu nhiên (xác suất 50%).
    # Cờ vua đối xứng qua phép biến đổi này nên nhãn Value không đổi.
    augment: bool = False

    # Giới hạn số THẾ CỜ tối đa sau khi đọc PGN (None = không giới hạn).
    # Hữu ích khi muốn chạy thử nhanh.
    max_samples: Optional[int] = None


# =============================================================================
# 2. CẤU HÌNH MÔ HÌNH (section "model")
# =============================================================================
@dataclass
class ModelConfig:
    """Siêu tham số của mạng Policy–Value."""

    # Số kênh đầu vào = số mặt phẳng biểu diễn bàn cờ (15 theo encoding mặc định).
    in_channels: int = 15

    # Độ rộng của "thân" mạng: số kênh feature map sau mỗi phép conv.
    # 64 = bản nhẹ chạy CPU; 128 = bản mặc định nặng hơn nhưng học tốt hơn.
    channels: int = 128

    # Độ sâu: số khối residual (ResidualBlock) xếp chồng.
    num_res_blocks: int = 10

    # Số lớp đầu ra Policy = 64 ô đi × 64 ô đến = 4096.
    policy_size: int = 4096

    # Xác suất dropout trong các residual block (0 = không dropout).
    dropout: float = 0.0

    # Bật khối Squeeze-and-Excitation (SE-ResNet chuẩn Leela Chess Zero / Lc0).
    # Mặc định False để tương thích ngược 100% với mọi checkpoint cũ.
    use_se: bool = False

    # Hệ số nén kênh trong khối SE (channels // se_reduction).
    se_reduction: int = 8


# =============================================================================
# 3. CẤU HÌNH HUẤN LUYỆN (section "train")
# =============================================================================
@dataclass
class TrainConfig:
    """Vòng lặp huấn luyện, tối ưu hoá và lưu kết quả."""

    # Seed cố định cho random / numpy / torch -> tái lập kết quả.
    seed: int = 42

    # Thiết bị chạy: "auto" (tự chọn CUDA nếu có, ngược lại CPU) | "cpu" | "cuda".
    device: str = "auto"

    # Số vòng duyệt toàn bộ tập train. Mỗi epoch = 1 lần train + 1 lần validate.
    epochs: int = 20

    # Số mẫu trong một batch. Batch lớn hơn -> gradient mượt hơn nhưng tốn RAM.
    batch_size: int = 128

    # Learning rate ban đầu của Adam.
    lr: float = 1e-3

    # Hệ số L2 regularization (weight decay) của Adam, chống overfit nhẹ.
    weight_decay: float = 1e-4

    # λ trong công thức: loss = policy_loss + λ * value_loss.
    # λ = 0.5 nghĩa là Value đóng góp một nửa trọng số so với Policy.
    value_loss_weight: float = 0.5

    # Cắt gradient theo norm để tránh "nổ gradient" (0 = tắt).
    grad_clip: float = 1.0

    # Bộ điều chỉnh learning rate: "none" | "cosine" | "plateau".
    lr_scheduler: str = "cosine"

    # Mixed precision (chỉ có tác dụng trên CUDA) – tăng tốc, giảm bộ nhớ.
    amp: bool = False

    # Thư mục lưu checkpoint (best.pt, last.pt, *.meta.json).
    checkpoint_dir: str = "checkpoints"

    # Thư mục lưu history.json và biểu đồ loss_curve.png.
    output_dir: str = "outputs"

    # Cứ mỗi bao nhiêu step thì ghi log tiến độ (0 = tắt log theo step).
    log_every: int = 50

    # Early stopping: dừng nếu val loss không cải thiện sau bấy nhiêu epoch.
    # 0 = tắt early stopping.
    patience: int = 5


# =============================================================================
# 4. CẤU HÌNH TỔNG (gom 3 section)
# =============================================================================
@dataclass
class Config:
    """Cấu hình gốc, gom 3 nhóm nhỏ ở trên."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


# Ánh xạ tên section -> class dataclass, dùng khi trộn dict thô từ YAML.
_SECTIONS: Dict[str, type] = {
    "data": DataConfig,
    "model": ModelConfig,
    "train": TrainConfig,
}


def to_dict(cfg: Config) -> Dict[str, Any]:
    """Chuyển :class:`Config` thành dict thuần (ghi được ra JSON/YAML).

    Được dùng khi lưu ``config`` vào checkpoint và khi API trả thông tin model.
    """

    return asdict(cfg)


def from_dict(raw: Mapping[str, Any]) -> Config:
    """Dựng :class:`Config` từ dict lồng nhau; báo lỗi nếu có key lạ.

    Nhờ kiểm tra key lạ, lỗi gõ sai trong YAML (ví dụ ``echos`` thay vì
    ``epochs``) sẽ được phát hiện ngay thay vì bị bỏ qua âm thầm.
    """

    sections: Dict[str, Any] = {}
    for name, cls in _SECTIONS.items():
        # Lấy phần dữ liệu của section (nếu thiếu thì dùng dict rỗng).
        values = dict(raw.get(name, {}) or {})
        # Tập hợp các field hợp lệ của dataclass.
        valid = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = set(values) - valid
        if unknown:
            raise ValueError(
                f"Unknown keys in config section '{name}': {sorted(unknown)}"
            )
        sections[name] = cls(**values)
    return Config(**sections)  # type: ignore[arg-type]


def _deep_update(base: Dict[str, Any], updates: Mapping[str, Any]) -> Dict[str, Any]:
    """Trộn đệ quy ``updates`` vào ``base`` và trả về dict MỚI.

    Ví dụ:
        base     = {"train": {"lr": 0.001, "epochs": 20}}
        updates  = {"train": {"lr": 0.0001}}
        kết quả  = {"train": {"lr": 0.0001, "epochs": 20}}
    """

    base = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), Mapping):
            # Cả hai đều là dict -> trộn tiếp vào bên trong.
            base[key] = _deep_update(dict(base[key]), value)
        else:
            # Ngược lại thì ghi đè trực tiếp.
            base[key] = value
    return base


def parse_overrides(pairs: list[str]) -> Dict[str, Any]:
    """Biến ``["train.lr=1e-4", "model.channels=64"]`` thành dict lồng nhau.

    Giá trị được đọc bằng :func:`yaml.safe_load`, nên:
        ``1e-4`` -> float, ``true`` -> bool, ``null`` -> None, ``64`` -> int.

    Kết quả dùng làm ``overrides`` cho :func:`load_config`.
    """

    nested: Dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Override '{pair}' must have the form section.key=value")
        # Tách tại dấu "=" ĐẦU TIÊN để giá trị có thể chứa dấu "=".
        dotted_key, raw_value = pair.split("=", 1)
        value = yaml.safe_load(raw_value)
        cursor = nested
        parts = dotted_key.split(".")
        # Đi dọc các phần trung gian, tạo dict rỗng nếu chưa có.
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        # Gán giá trị ở key cuối cùng.
        cursor[parts[-1]] = value
    return nested


def load_config(
    path: Optional[str | Path] = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Config:
    """Đọc cấu hình từ ``path`` (nếu có) rồi áp dụng ``overrides``.

    Key nào thiếu sẽ rơi về giá trị mặc định trong dataclass, nên một file
    YAML chỉ chứa một phần tham số vẫn hợp lệ.

    Thứ tự ưu tiên (cao nhất thắng):
        overrides (CLI/API)  >  file YAML  >  giá trị mặc định trong dataclass
    """

    raw: Dict[str, Any] = {}
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {p}")
        with p.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        if not isinstance(raw, Mapping):
            raise ValueError(f"Config file {p} must contain a mapping at the top level")

    if overrides:
        raw = _deep_update(raw, overrides)

    return from_dict(raw)


# File YAML mặc định đi kèm dự án, dùng khi không truyền đường dẫn.
# parents[2] từ src/chess_ai/config.py -> thư mục gốc dự án.
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def load_default_config(overrides: Optional[Mapping[str, Any]] = None) -> Config:
    """Tiện ích: nạp ``configs/default.yaml`` (nếu tồn tại) kèm overrides."""

    path = DEFAULT_CONFIG_PATH if DEFAULT_CONFIG_PATH.exists() else None
    return load_config(path, overrides)
