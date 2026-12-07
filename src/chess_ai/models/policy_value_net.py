"""Mạng nơ-ron Policy–Value (ResNet thu nhỏ, lấy cảm hứng từ AlphaZero).

================================================================================
MẠNG NHẬN GÌ, TRẢ GÌ?
================================================================================
    INPUT : tensor (B, 15, 8, 8)
            B = số thế cờ trong batch; 15 = số kênh mã hoá bàn cờ;
            8×8 = bàn cờ.

    OUTPUT: hai đầu ra song song
        policy_logits : (B, 4096) — điểm thô cho từng nước đi (from,to)
        value         : (B, 1)    — đánh giá thế cờ trong [-1, 1]

    Ý nghĩa Value (theo góc nhìn BÊN ĐANG ĐI):
        +1  = bên đi đang thắng
         0  = cân bằng / hoà
        -1  = bên đi đang thua

================================================================================
KIẾN TRÚC
================================================================================
    input (B, 15, 8, 8)
        │
        ▼
    STEM: Conv 3×3 (15 -> channels) + BatchNorm + ReLU
        │
        ▼
    N × ResidualBlock:  Conv3×3-BN-ReLU -> Conv3×3-BN -> cộng residual -> ReLU
        │
        ├──────────────► POLICY HEAD
        │                  Conv 1×1 (channels -> 2) + BN + ReLU
        │                  Flatten (2*8*8 = 128)
        │                  Linear 128 -> 4096 logits
        │
        └──────────────► VALUE HEAD
                           Conv 1×1 (channels -> 1) + BN + ReLU
                           Flatten (1*8*8 = 64)
                           Linear 64 -> 64 -> ReLU -> Linear 64 -> 1 -> tanh

Với cấu hình đã huấn luyện (channels=64, num_res_blocks=6):
    tổng số tham số ≈ 985.479 (~1 triệu).

================================================================================
VÌ SAO DÙNG RESIDUAL (SKIP CONNECTION)?
================================================================================
Khối residual học "phần hiệu chỉnh" cộng thêm vào đầu vào (out + x), giúp
gradient chảy thẳng qua nhiều tầng, mạng sâu vẫn huấn luyện ổn định.

================================================================================
MẸO HIỂU NHANH
================================================================================
- Policy head trả về LOGITS (chưa softmax). Khi cần xác suất, dùng softmax.
  Lúc huấn luyện, CrossEntropyLoss tự làm softmax bên trong.
- Value head kết thúc bằng tanh nên đầu ra luôn nằm trong (-1, 1).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig


class SqueezeExcitation(nn.Module):
    """Khối Squeeze-and-Excitation (SE) chuẩn Leela Chess Zero (Lc0).

    Giúp mạng Residual tập trung chú ý toàn cục (global board context) trên cả
    bàn cờ 8×8 thay vì chỉ nhìn cục bộ qua kernel 3×3:
        1. Squeeze : Global Average Pooling (B, C, 8, 8) -> (B, C).
        2. Excite  : FC(C -> C//r) -> ReLU -> FC(C//r -> 2*C) -> (scale, shift).
        3. Scale   : out = x * sigmoid(scale) + shift.
    """

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(8, channels // max(1, reduction))
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Global Average Pooling trên 2 chiều không gian 8×8 -> (B, C).
        pooled = x.mean(dim=(2, 3))
        h = F.relu(self.fc1(pooled))
        scale_shift = self.fc2(h)
        scale, shift = scale_shift.chunk(2, dim=1)
        scale = torch.sigmoid(scale).unsqueeze(-1).unsqueeze(-1)
        shift = shift.unsqueeze(-1).unsqueeze(-1)
        return x * scale + shift


class ResidualBlock(nn.Module):
    """Một khối residual cơ bản: Conv-BN-ReLU -> Conv-BN -> (SE) -> cộng -> ReLU.

    Công thức:
        out = ReLU( SE(BN(Conv( ReLU(BN(Conv(x))) ))) + x )

    Hai conv 3×3 giữ nguyên kích thước không gian 8×8 nhờ padding=1.
    """

    def __init__(
        self,
        channels: int,
        dropout: float = 0.0,
        use_se: bool = False,
        se_reduction: int = 8,
    ):
        super().__init__()

        # Conv thứ nhất: channels -> channels, kernel 3×3, padding 1.
        # bias=False vì BatchNorm ngay sau đã có tham số dịch (beta).
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)

        # Conv thứ hai: tương tự conv1.
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

        # Dropout2d tắt ngẫu nhiên cả kênh feature (nếu dropout > 0).
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        # Chỉ đăng ký SE block khi use_se=True để giữ nguyên state_dict của checkpoint cũ.
        self.se = SqueezeExcitation(channels, se_reduction) if use_se else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Lưu đầu vào để cộng residual (skip connection).
        residual = x

        # Nhánh biến đổi: Conv -> BN -> ReLU -> Conv -> BN.
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.dropout(out)
        if self.se is not None:
            out = self.se(out)

        # Cộng đầu vào gốc rồi ReLU lần cuối.
        out = out + residual
        return F.relu(out)


class ChessPolicyValueNet(nn.Module):
    """Mạng residual với 2 đầu ra Policy và Value.

    Tham số:
        in_channels:    số kênh đầu vào (15 với encoding mặc định).
        channels:       độ rộng thân mạng (số feature map).
        num_res_blocks: số khối residual xếp chồng.
        policy_size:    số lớp Policy (4096 với mã hoá from*64+to).
        dropout:        xác suất dropout trong residual block.
    """

    def __init__(
        self,
        in_channels: int = 15,
        channels: int = 128,
        num_res_blocks: int = 10,
        policy_size: int = 4096,
        dropout: float = 0.0,
        use_se: bool = False,
        se_reduction: int = 8,
    ):
        super().__init__()

        # Lưu lại để sau này API đọc thông tin kiến trúc.
        self.in_channels = in_channels
        self.policy_size = policy_size
        self.num_res_blocks = num_res_blocks
        self.channels = channels
        self.use_se = use_se
        self.se_reduction = se_reduction

        # ------------------------------------------------------------------
        # THÂN MẠNG DÙNG CHUNG (shared body)
        # ------------------------------------------------------------------
        # Stem: biến 15 kênh đầu vào thành `channels` feature map.
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        # Tháp residual: N khối liên tiếp (có thể bật SE-ResNet chuẩn Lc0).
        self.res_blocks = nn.Sequential(
            *[
                ResidualBlock(channels, dropout, use_se=use_se, se_reduction=se_reduction)
                for _ in range(num_res_blocks)
            ]
        )

        # ------------------------------------------------------------------
        # POLICY HEAD — dự đoán nước đi
        # ------------------------------------------------------------------
        # Giảm số kênh từ `channels` xuống 2 bằng conv 1×1.
        self.policy_conv = nn.Conv2d(channels, 2, kernel_size=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(2)

        # Flatten 2×8×8 = 128 chiều -> 4096 logits (mỗi nước đi một logit).
        self.policy_fc = nn.Linear(2 * 8 * 8, policy_size)

        # ------------------------------------------------------------------
        # VALUE HEAD — đánh giá thế cờ
        # ------------------------------------------------------------------
        # Giảm về 1 kênh (bản đồ "giá trị" 8×8).
        self.value_conv = nn.Conv2d(channels, 1, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(1)

        # Flatten 1×8×8 = 64 -> 64 -> 1.
        self.value_fc1 = nn.Linear(1 * 8 * 8, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor):
        """Trả về ``(policy_logits, value)``.

        policy_logits: (B, policy_size) — điểm thô, chưa softmax.
        value:         (B, 1)           — trong [-1, 1] nhờ tanh.
        """

        # 1) Thân mạng: stem + các khối residual.
        x = self.stem(x)
        x = self.res_blocks(x)

        # 2) Nhánh Policy.
        p = F.relu(self.policy_bn(self.policy_conv(x)))  # (B, 2, 8, 8)
        p = p.flatten(start_dim=1)                        # (B, 128)
        policy_logits = self.policy_fc(p)                 # (B, 4096)

        # 3) Nhánh Value.
        v = F.relu(self.value_bn(self.value_conv(x)))     # (B, 1, 8, 8)
        v = v.flatten(start_dim=1)                        # (B, 64)
        v = F.relu(self.value_fc1(v))                     # (B, 64)
        value = torch.tanh(self.value_fc2(v))             # (B, 1) trong [-1, 1]

        return policy_logits, value

    @torch.no_grad()
    def predict(self, x: torch.Tensor):
        """Tiện ích suy luận: trả về ``(softmax_probs, value)``.

        Khác ``forward``: Policy được softmax thành xác suất (tổng = 1).
        Hàm tự chuyển mạng sang chế độ eval (tắt BatchNorm/Dropout động).
        """

        self.eval()
        logits, value = self(x)
        return F.softmax(logits, dim=1), value

    def count_parameters(self) -> int:
        """Đếm số tham số huấn luyện được (dùng để in log và hiển thị UI)."""

        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(cfg: ModelConfig) -> ChessPolicyValueNet:
    """Tạo mạng từ :class:`~chess_ai.config.ModelConfig`.

    Được gọi ở 3 nơi: huấn luyện (scripts/train.py), đánh giá, và API khi nạp
    checkpoint. Nhờ dùng chung hàm này, kiến trúc luôn khớp với lúc train.
    """

    return ChessPolicyValueNet(
        in_channels=cfg.in_channels,
        channels=cfg.channels,
        num_res_blocks=cfg.num_res_blocks,
        policy_size=cfg.policy_size,
        dropout=cfg.dropout,
        use_se=cfg.use_se,
        se_reduction=cfg.se_reduction,
    )
