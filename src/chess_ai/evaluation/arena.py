"""Đấu trường kiểm chứng mô hình (Arena Gating), ước lượng Elo và vẽ biểu đồ AlphaZero.

================================================================================
VAI TRÒ TRONG ALPHAZERO & KHOA HỌC DỮ LIỆU
================================================================================
Sau mỗi vòng huấn luyện trên dữ liệu Self-Play, mô hình ứng viên ``M_candidate``
được đem đấu trực tiếp với mô hình tốt nhất hiện tại ``M_best`` (đổi màu Trắng/Đen
luân phiên để loại bỏ thiên lệch đi trước):

    - Tính điểm thắng: score = (wins + 0.5 * draws) / total_games
    - Ước lượng chênh lệch Elo theo công thức logistic chuẩn:
          ΔElo = -400 * log10(1 / score - 1)
    - Quy tắc Gating: chỉ cập nhật M_best = M_candidate nếu score >= gating_threshold
      (mặc định 0.55), đảm bảo mô hình tiến hóa đơn điệu không bị tụt hạng.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import chess
import torch
import torch.nn as nn

from .mcts import PolicyValueMCTS
from .predict import PolicyValueEngine


def compute_elo_diff(score: float, max_abs_elo: float = 400.0) -> float:
    """Ước lượng chênh lệch Elo (ΔElo) từ tỷ lệ điểm ``score ∈ [0, 1]``.

    Công thức Elo chuẩn:
        E = 1 / (1 + 10^(-ΔElo / 400))  =>  ΔElo = -400 * log10(1 / E - 1)

    Khi score == 1.0 hoặc 0.0 (log không xác định), giới hạn biên ở ±max_abs_elo.
    """

    eps = 1e-6
    if score >= 1.0 - eps:
        return float(max_abs_elo)
    if score <= eps:
        return -float(max_abs_elo)
    raw = -400.0 * math.log10(1.0 / score - 1.0)
    return max(-float(max_abs_elo), min(float(max_abs_elo), raw))


@dataclass
class ArenaResult:
    """Kết quả đối đầu giữa ``challenger`` (ứng viên) và ``defender`` (đương kim)."""

    challenger_wins: int = 0
    defender_wins: int = 0
    draws: int = 0
    gating_threshold: float = 0.55

    @property
    def games(self) -> int:
        return self.challenger_wins + self.defender_wins + self.draws

    @property
    def score(self) -> float:
        if self.games == 0:
            return 0.0
        return (self.challenger_wins + 0.5 * self.draws) / self.games

    @property
    def elo_diff(self) -> float:
        return compute_elo_diff(self.score)

    @property
    def accepted(self) -> bool:
        return self.games > 0 and self.score >= self.gating_threshold

    def as_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["games"] = self.games
        data["score"] = self.score
        data["elo_diff"] = self.elo_diff
        data["accepted"] = self.accepted
        return data


def _play_single_arena_game(
    white_mcts: PolicyValueMCTS,
    black_mcts: PolicyValueMCTS,
    *,
    opening_temp: float = 0.25,
    opening_temp_plies: int = 4,
    max_moves: int = 160,
) -> float:
    """Chơi 1 ván Arena giữa 2 MCTS. Trả về kết quả theo góc nhìn Trắng (+1/0/-1)."""

    board = chess.Board()
    last_move: Optional[chess.Move] = None

    for ply in range(max_moves):
        if board.is_game_over(claim_draw=True):
            break

        temp = opening_temp if ply < opening_temp_plies else 0.0
        active_mcts = white_mcts if board.turn == chess.WHITE else black_mcts
        move, _ = active_mcts.select_move_with_value(
            board, last_move=last_move, temperature=temp
        )
        board.push(move)
        last_move = move

    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return 0.0
    return 1.0 if outcome.winner == chess.WHITE else -1.0


def play_arena_match(
    challenger: nn.Module,
    defender: nn.Module,
    device: torch.device,
    *,
    num_games: int = 10,
    num_simulations: int = 32,
    c_puct: float = 1.5,
    max_children: int = 24,
    opening_temp: float = 0.25,
    opening_temp_plies: int = 4,
    max_moves: int = 160,
    gating_threshold: float = 0.55,
) -> ArenaResult:
    """Cho ``challenger`` đấu ``num_games`` ván với ``defender`` (đổi màu luân phiên)."""

    challenger.to(device).eval()
    defender.to(device).eval()

    chal_mcts = PolicyValueMCTS(
        PolicyValueEngine(challenger, device=device),
        num_simulations=num_simulations,
        c_puct=c_puct,
        max_children=max_children,
    )
    def_mcts = PolicyValueMCTS(
        PolicyValueEngine(defender, device=device),
        num_simulations=num_simulations,
        c_puct=c_puct,
        max_children=max_children,
    )

    result = ArenaResult(gating_threshold=gating_threshold)

    for idx in range(num_games):
        challenger_is_white = (idx % 2 == 0)
        if challenger_is_white:
            white_outcome = _play_single_arena_game(
                chal_mcts,
                def_mcts,
                opening_temp=opening_temp,
                opening_temp_plies=opening_temp_plies,
                max_moves=max_moves,
            )
            chal_outcome = white_outcome
        else:
            white_outcome = _play_single_arena_game(
                def_mcts,
                chal_mcts,
                opening_temp=opening_temp,
                opening_temp_plies=opening_temp_plies,
                max_moves=max_moves,
            )
            chal_outcome = -white_outcome

        if chal_outcome > 0:
            result.challenger_wins += 1
        elif chal_outcome < 0:
            result.defender_wins += 1
        else:
            result.draws += 1

    return result


def plot_alphazero_history(
    history: Sequence[Dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Vẽ biểu đồ 3 bảng chuẩn Khoa học Dữ liệu cho quá trình tiến hóa AlphaZero:

    1. AlphaZero Policy Loss & Value Loss theo từng vòng lặp (iteration).
    2. Tỷ lệ thắng Arena (%) so với ngưỡng Gating.
    3. Tiến triển Elo tương đối tích lũy qua các vòng Self-Play.
    """

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not history:
        raise ValueError("AlphaZero history is empty; nothing to plot.")

    iters = [int(h["iteration"]) for h in history]
    policy_losses = [float(h["train"]["policy_loss"]) for h in history]
    value_losses = [float(h["train"]["value_loss"]) for h in history]
    arena_scores = [float(h["arena"]["score"]) * 100.0 for h in history]
    gating_pct = float(history[0]["arena"].get("gating_threshold", 0.55)) * 100.0
    cum_elos = [float(h.get("cumulative_elo", 0.0)) for h in history]
    accepted = [bool(h["arena"]["accepted"]) for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=140)

    # 1) Loss curves
    axes[0].plot(iters, policy_losses, marker="o", label="Policy Loss (Soft CE)")
    axes[0].plot(iters, value_losses, marker="s", label="Value Loss (MSE)")
    axes[0].set_title("AlphaZero Training Loss")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    # 2) Arena Win-Rate
    colors = ["#16a34a" if ok else "#9ca3af" for ok in accepted]
    axes[1].bar(iters, arena_scores, color=colors, alpha=0.85, edgecolor="#1f2937")
    axes[1].axhline(gating_pct, color="#dc2626", linestyle="--", label=f"Gating ({gating_pct:.0f}%)")
    axes[1].set_ylim(0, 105)
    axes[1].set_title("Arena Score (Challenger vs Best)")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Score (%)")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)
    axes[1].legend()

    # 3) Cumulative Relative Elo
    axes[2].plot(iters, cum_elos, marker="D", color="#2563eb", linewidth=2)
    axes[2].axhline(0.0, color="#6b7280", linestyle=":", linewidth=1)
    axes[2].set_title("Cumulative Relative Elo Gain")
    axes[2].set_xlabel("Iteration")
    axes[2].set_ylabel("ΔElo (relative to Iter 0)")
    axes[2].grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_alphazero_history_file(
    history_json: str | Path,
    output_path: str | Path,
) -> Path:
    """Đọc ``alphazero_history.json`` và vẽ biểu đồ ra ``output_path``."""

    with Path(history_json).open("r", encoding="utf-8") as handle:
        history = json.load(handle)
    return plot_alphazero_history(history, output_path)
