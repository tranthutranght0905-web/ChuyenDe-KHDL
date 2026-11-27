"""Gói con ``models`` — mạng Policy–Value và các khối xây dựng.

File chính: ``policy_value_net.py``
    ResidualBlock       : một khối Conv-BN-ReLU + skip connection.
    ChessPolicyValueNet : mạng đầy đủ, trả về (policy_logits, value).
    build_model(cfg)    : tạo mạng từ ModelConfig.
"""

from __future__ import annotations

from .policy_value_net import ChessPolicyValueNet, ResidualBlock, build_model

__all__ = ["ChessPolicyValueNet", "ResidualBlock", "build_model"]
