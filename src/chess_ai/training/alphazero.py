"""Vòng lặp Học tăng cường Tự chơi AlphaZero (Self-Play RL + Replay Buffer + Soft-Target Loss).

================================================================================
KIẾN TRÚC ALPHAZERO HOÀN CHỈNH (KHÔNG MINIMAX, KHÔNG ALPHA-BETA, KHÔNG HEURISTIC)
================================================================================
Module này bổ sung mảnh ghép thứ 3 biến hệ thống Policy–Value + MCTS thành
**AlphaZero hoàn chỉnh** (hỗ trợ cả train từ đầu lẫn Warm-Start từ checkpoint
Supervised Learning Lichess ``best.pt``):

    ┌─────────────────────────────────────────────────────────────────────┐
    │  VÒNG LẶP ALPHAZERO (Iteration 1, 2, ..., K)                        │
    │                                                                     │
    │  1. Self-Play (Tự chơi):                                            │
    │     Mạng hiện tại M_k + MCTS (PUCT + Dirichlet Noise + Temp)        │
    │     tự đấu N ván → sinh dữ liệu (s, π_MCTS, z).                     │
    │                                                                     │
    │  2. Replay Buffer & Training (Huấn luyện lại):                      │
    │     Đẩy mẫu mới vào Replay Buffer (giữ lịch sử các vòng gần nhất),  │
    │     huấn luyện M_candidate bằng hàm mất mát chuẩn AlphaZero:        │
    │                                                                     │
    │         L = (z - v)² - Σ_a π_MCTS(a|s) * log p(a|s) + c * ||θ||²    │
    │                                                                     │
    │  3. Arena Gating (Đấu kiểm chứng & Ước lượng Elo):                  │
    │     Cho M_candidate đấu với M_k (đổi màu Trắng/Đen).                │
    │     Nếu điểm thắng >= gating_threshold (mặc định 0.55) →            │
    │     chấp nhận M_{k+1} = M_candidate và lưu checkpoint tốt nhất.     │
    └─────────────────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

import copy
import json
import random
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

import chess
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from ..data.encoding import (
    NUM_SQUARES,
    POLICY_SIZE,
    board_to_tensor,
    mirror_move,
    mirror_square,
)
from ..evaluation.mcts import PolicyValueMCTS
from ..evaluation.predict import PolicyValueEngine


# =============================================================================
# 1. CẤU TRÚC MẪU SELF-PLAY & REPLAY BUFFER
# =============================================================================
@dataclass(slots=True)
class SelfPlaySample:
    """Một mẫu huấn luyện sinh ra từ AlphaZero Self-Play.

    - ``fen``           : trạng thái bàn cờ trước nước đi.
    - ``last_move_uci`` : nước đi liền trước (để tô kênh 13–14), rỗng nếu đầu ván.
    - ``policy_target`` : phân phối mục tiêu dạng thưa ``{move_index: pi_a}``
                          từ lượt thăm MCTS ``N(s, a) / Σ N(s, b)``.
    - ``value``         : kết quả cuối ván ``z ∈ {-1.0, 0.0, +1.0}`` theo góc
                          nhìn bên đang đi ở ``fen``.
    """

    fen: str
    last_move_uci: str
    policy_target: Dict[int, float]
    value: float

    def to_json_dict(self) -> Dict[str, object]:
        return {
            "fen": self.fen,
            "last_move_uci": self.last_move_uci,
            "policy_target": {str(k): float(v) for k, v in self.policy_target.items()},
            "value": float(self.value),
        }

    @classmethod
    def from_json_dict(cls, data: Dict[str, object]) -> "SelfPlaySample":
        raw_policy = data.get("policy_target", {})
        policy_target = {int(k): float(v) for k, v in dict(raw_policy).items()}  # type: ignore[arg-type]
        return cls(
            fen=str(data["fen"]),
            last_move_uci=str(data.get("last_move_uci", "")),
            policy_target=policy_target,
            value=float(data["value"]),  # type: ignore[arg-type]
        )


@dataclass
class SelfPlayStats:
    """Thống kê một đợt Self-Play (dùng cho phân tích KHDL & theo dõi tiến độ)."""

    games: int = 0
    white_wins: int = 0
    black_wins: int = 0
    draws: int = 0
    total_samples: int = 0
    avg_plies: float = 0.0
    checkmates: int = 0
    resignations: int = 0
    max_move_draws: int = 0

    def as_dict(self) -> Dict[str, float | int]:
        return asdict(self)


class ReplayBuffer:
    """Hàng đợi vòng lưu các mẫu Self-Play qua nhiều vòng lặp AlphaZero.

    Giúp ổn định quá trình học tăng cường (tránh quên kiến thức cũ khi chỉ học
    trên vài chục ván của vòng gần nhất).
    """

    def __init__(self, max_size: int = 50_000) -> None:
        self.max_size = max(1, int(max_size))
        self._buffer: Deque[SelfPlaySample] = deque(maxlen=self.max_size)

    def __len__(self) -> int:
        return len(self._buffer)

    def extend(self, samples: Iterable[SelfPlaySample]) -> None:
        self._buffer.extend(samples)

    def samples(self) -> List[SelfPlaySample]:
        return list(self._buffer)

    def sample_batch(self, k: int, rng: Optional[random.Random] = None) -> List[SelfPlaySample]:
        if k >= len(self._buffer):
            return list(self._buffer)
        chooser = rng or random
        return chooser.sample(list(self._buffer), k)

    def save_jsonl(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for item in self._buffer:
                handle.write(json.dumps(item.to_json_dict()) + "\n")

    def load_jsonl(self, path: str | Path) -> int:
        path = Path(path)
        if not path.exists():
            return 0
        loaded = 0
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                self._buffer.append(SelfPlaySample.from_json_dict(json.loads(line)))
                loaded += 1
        return loaded


# =============================================================================
# 2. DATASET & COLOR-FLIP AUGMENTATION CHO PHÂN PHỐI MỀM π_MCTS
# =============================================================================
def mirror_move_index(index: int) -> int:
    """Lật dọc chỉ số nước đi trong [0, 4095] (dùng cho Color-Flip Augmentation)."""

    from_sq, to_sq = divmod(index, NUM_SQUARES)
    return mirror_square(from_sq) * NUM_SQUARES + mirror_square(to_sq)


class SelfPlayDataset(Dataset):
    """Dataset PyTorch chuyển ``SelfPlaySample`` thành ``(state, pi_vector, value)``."""

    def __init__(
        self,
        samples: Sequence[SelfPlaySample],
        augment: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        self.samples = list(samples)
        self.augment = augment
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        board = chess.Board(sample.fen)
        last_move = chess.Move.from_uci(sample.last_move_uci) if sample.last_move_uci else None

        flip = self.augment and self._rng.random() < 0.5
        if flip:
            board = board.mirror()
            if last_move is not None:
                last_move = mirror_move(last_move)

        state = board_to_tensor(board, last_move=last_move)

        policy_vec = torch.zeros(POLICY_SIZE, dtype=torch.float32)
        for move_idx, prob in sample.policy_target.items():
            mapped_idx = mirror_move_index(move_idx) if flip else move_idx
            policy_vec[mapped_idx] += float(prob)

        # Chuẩn hoá lại để đảm bảo tổng bằng 1.0 tuyệt đối.
        total = float(policy_vec.sum().item())
        if total > 0.0:
            policy_vec.div_(total)

        value = torch.tensor(sample.value, dtype=torch.float32)
        return state, policy_vec, value


# =============================================================================
# 3. SINH VÁN TỰ CHƠI (SELF-PLAY ENGINE)
# =============================================================================
def _terminal_outcome_for_white(board: chess.Board) -> float:
    """Trả về kết quả ván cờ theo góc nhìn Trắng: +1.0 / 0.0 / -1.0."""

    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return 0.0
    return 1.0 if outcome.winner == chess.WHITE else -1.0


def generate_self_play_game(
    model: nn.Module,
    device: torch.device,
    *,
    num_simulations: int = 48,
    c_puct: float = 1.5,
    max_children: int = 24,
    dirichlet_alpha: float = 0.3,
    dirichlet_epsilon: float = 0.25,
    temp_threshold: int = 24,
    temperature: float = 1.0,
    max_moves: int = 160,
    resign_threshold: Optional[float] = None,
    resign_min_ply: int = 30,
) -> Tuple[List[SelfPlaySample], Dict[str, object]]:
    """Chạy 1 ván tự chơi (Self-Play) hoàn chỉnh và trả về ``(samples, info)``."""

    engine = PolicyValueEngine(model, device=device)
    mcts = PolicyValueMCTS(
        engine,
        num_simulations=num_simulations,
        c_puct=c_puct,
        max_children=max_children,
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_epsilon=dirichlet_epsilon,
    )

    board = chess.Board()
    last_move: Optional[chess.Move] = None
    # Lưu tạm: (fen, last_move_uci, policy_target, turn_is_white)
    trajectory: List[Tuple[str, str, Dict[int, float], bool]] = []
    resigned_winner_white: Optional[float] = None
    termination = "max_moves"

    for ply in range(max_moves):
        if board.is_game_over(claim_draw=True):
            termination = "checkmate" if board.is_checkmate() else "draw"
            break

        cur_temp = temperature if ply < temp_threshold else 0.0
        move, policy_target, root_value = mcts.search_for_self_play(
            board,
            last_move=last_move,
            temperature=cur_temp,
            add_noise=True,
        )

        # Kiểm tra đầu hàng sớm nếu value quá thấp (tùy chọn).
        if (
            resign_threshold is not None
            and ply >= resign_min_ply
            and root_value <= resign_threshold
        ):
            # Bên đang đi đầu hàng -> đối thủ thắng.
            resigned_winner_white = -1.0 if board.turn == chess.WHITE else 1.0
            termination = "resign"
            break

        trajectory.append(
            (
                board.fen(),
                last_move.uci() if last_move is not None else "",
                policy_target,
                board.turn == chess.WHITE,
            )
        )
        board.push(move)
        last_move = move
    else:
        if board.is_game_over(claim_draw=True):
            termination = "checkmate" if board.is_checkmate() else "draw"

    if resigned_winner_white is not None:
        white_outcome = resigned_winner_white
    elif board.is_game_over(claim_draw=True):
        white_outcome = _terminal_outcome_for_white(board)
    else:
        # Chạm giới hạn max_moves -> tính hòa 0.0 (tránh gán nhãn sai lệch).
        white_outcome = 0.0

    samples: List[SelfPlaySample] = []
    for fen, last_uci, policy_target, is_white in trajectory:
        z = white_outcome if is_white else -white_outcome
        samples.append(
            SelfPlaySample(
                fen=fen,
                last_move_uci=last_uci,
                policy_target=policy_target,
                value=float(z),
            )
        )

    info = {
        "plies": len(trajectory),
        "white_outcome": white_outcome,
        "termination": termination,
    }
    return samples, info


def generate_self_play_games(
    model: nn.Module,
    device: torch.device,
    num_games: int,
    *,
    num_simulations: int = 48,
    c_puct: float = 1.5,
    max_children: int = 24,
    dirichlet_alpha: float = 0.3,
    dirichlet_epsilon: float = 0.25,
    temp_threshold: int = 24,
    temperature: float = 1.0,
    max_moves: int = 160,
    resign_threshold: Optional[float] = None,
    progress_callback: Optional[Callable[[int, int, Dict[str, object]], None]] = None,
) -> Tuple[List[SelfPlaySample], SelfPlayStats]:
    """Chạy ``num_games`` ván tự chơi liên tiếp và gom thống kê."""

    all_samples: List[SelfPlaySample] = []
    stats = SelfPlayStats()
    total_plies = 0

    model.eval()
    for idx in range(1, num_games + 1):
        game_samples, info = generate_self_play_game(
            model,
            device,
            num_simulations=num_simulations,
            c_puct=c_puct,
            max_children=max_children,
            dirichlet_alpha=dirichlet_alpha,
            dirichlet_epsilon=dirichlet_epsilon,
            temp_threshold=temp_threshold,
            temperature=temperature,
            max_moves=max_moves,
            resign_threshold=resign_threshold,
        )
        all_samples.extend(game_samples)
        stats.games += 1
        stats.total_samples += len(game_samples)
        total_plies += int(info["plies"])  # type: ignore[arg-type]

        outcome = float(info["white_outcome"])  # type: ignore[arg-type]
        if outcome > 0:
            stats.white_wins += 1
        elif outcome < 0:
            stats.black_wins += 1
        else:
            stats.draws += 1

        term = str(info["termination"])
        if term == "checkmate":
            stats.checkmates += 1
        elif term == "resign":
            stats.resignations += 1
        elif term == "max_moves":
            stats.max_move_draws += 1

        if progress_callback is not None:
            progress_callback(idx, num_games, info)

    stats.avg_plies = (total_plies / stats.games) if stats.games > 0 else 0.0
    return all_samples, stats


# =============================================================================
# 4. HÀM MẤT MÁT & HUẤN LUYỆN CHUẨN ALPHAZERO (SOFT CROSS-ENTROPY + MSE)
# =============================================================================
def alphazero_loss(
    policy_logits: torch.Tensor,
    value_pred: torch.Tensor,
    policy_targets: torch.Tensor,
    value_targets: torch.Tensor,
    value_loss_weight: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hàm mất mát chuẩn AlphaZero:

        L_policy = -(1/N) * Σ_i Σ_a π_{i,a} * log(softmax(logits_i)_a)
        L_value  =  (1/N) * Σ_i (v_i - z_i)²
        L_total  = L_policy + λ * L_value

    Khác với Supervised Learning (nhãn 1-hot), ``policy_targets`` ở đây là
    phân phối xác suất mềm ``π_MCTS`` giúp mạng học toàn bộ cấu trúc tìm kiếm
    của cây MCTS.
    """

    log_probs = F.log_softmax(policy_logits, dim=1)
    policy_loss = -(policy_targets * log_probs).sum(dim=1).mean()
    value_loss = F.mse_loss(value_pred.view(-1), value_targets.view(-1))
    total_loss = policy_loss + value_loss_weight * value_loss
    return total_loss, policy_loss, value_loss


@dataclass
class AlphaZeroTrainMetrics:
    """Chỉ số huấn luyện của 1 vòng cập nhật AlphaZero."""

    loss: float
    policy_loss: float
    value_loss: float
    policy_top1_agreement: float
    value_mae: float
    num_samples: int

    def as_dict(self) -> Dict[str, float | int]:
        return asdict(self)


def train_on_replay_buffer(
    model: nn.Module,
    buffer: ReplayBuffer,
    device: torch.device,
    *,
    epochs: int = 2,
    batch_size: int = 128,
    lr: float = 2e-4,
    weight_decay: float = 1e-4,
    value_loss_weight: float = 1.0,
    grad_clip: float = 1.0,
    augment: bool = True,
    max_train_samples: Optional[int] = None,
    amp: bool = False,
    seed: int = 42,
) -> AlphaZeroTrainMetrics:
    """Huấn luyện mạng ``model`` trên các mẫu từ ``ReplayBuffer`` bằng AlphaZero loss."""

    all_samples = buffer.samples()
    if not all_samples:
        raise ValueError("ReplayBuffer is empty; run self-play before training.")

    if max_train_samples is not None and len(all_samples) > max_train_samples:
        rng = random.Random(seed)
        train_samples = rng.sample(all_samples, max_train_samples)
    else:
        train_samples = all_samples

    dataset = SelfPlayDataset(train_samples, augment=augment, seed=seed)
    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model.to(device)
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    use_amp = bool(amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    total_loss_sum = 0.0
    policy_loss_sum = 0.0
    value_loss_sum = 0.0
    agreement_sum = 0.0
    mae_sum = 0.0
    total_count = 0

    for _ in range(max(1, epochs)):
        for states, policy_targets, value_targets in loader:
            states = states.to(device, non_blocking=True)
            policy_targets = policy_targets.to(device, non_blocking=True)
            value_targets = value_targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, value_pred = model(states)
                loss, p_loss, v_loss = alphazero_loss(
                    logits,
                    value_pred,
                    policy_targets,
                    value_targets,
                    value_loss_weight=value_loss_weight,
                )

            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            bs = states.size(0)
            total_count += bs
            total_loss_sum += float(loss.item()) * bs
            policy_loss_sum += float(p_loss.item()) * bs
            value_loss_sum += float(v_loss.item()) * bs

            with torch.no_grad():
                pred_top1 = logits.argmax(dim=1)
                target_top1 = policy_targets.argmax(dim=1)
                agreement_sum += float((pred_top1 == target_top1).float().sum().item())
                mae_sum += float((value_pred.view(-1) - value_targets).abs().sum().item())

    model.eval()
    denom = max(1, total_count)
    return AlphaZeroTrainMetrics(
        loss=total_loss_sum / denom,
        policy_loss=policy_loss_sum / denom,
        value_loss=value_loss_sum / denom,
        policy_top1_agreement=agreement_sum / denom,
        value_mae=mae_sum / denom,
        num_samples=len(train_samples),
    )


def clone_model(model: nn.Module, device: torch.device) -> nn.Module:
    """Tạo bản sao độc lập của mô hình (dùng cho ứng viên M_candidate vs M_best)."""

    cloned = copy.deepcopy(model)
    cloned.to(device)
    return cloned
