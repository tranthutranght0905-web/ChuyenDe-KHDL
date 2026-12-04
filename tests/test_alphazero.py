"""Kiểm thử tự động cho toàn bộ pipeline AlphaZero Self-Play RL & Arena."""

from __future__ import annotations

from pathlib import Path

import chess
import pytest
import torch

from chess_ai.config import ModelConfig
from chess_ai.data.encoding import POLICY_SIZE, move_to_index
from chess_ai.evaluation.arena import (
    compute_elo_diff,
    play_arena_match,
    plot_alphazero_history,
)
from chess_ai.evaluation.mcts import PolicyValueMCTS
from chess_ai.evaluation.predict import PolicyValueEngine
from chess_ai.models import build_model
from chess_ai.training.alphazero import (
    ReplayBuffer,
    SelfPlayDataset,
    SelfPlaySample,
    alphazero_loss,
    clone_model,
    generate_self_play_games,
    mirror_move_index,
    train_on_replay_buffer,
)


def _tiny_model() -> torch.nn.Module:
    cfg = ModelConfig(in_channels=15, channels=16, num_res_blocks=1, policy_size=POLICY_SIZE)
    return build_model(cfg)


def test_mcts_self_play_returns_valid_move_and_policy() -> None:
    model = _tiny_model()
    engine = PolicyValueEngine(model, device=torch.device("cpu"))
    mcts = PolicyValueMCTS(
        engine,
        num_simulations=8,
        c_puct=1.5,
        dirichlet_alpha=0.3,
        dirichlet_epsilon=0.25,
    )

    board = chess.Board()
    move, policy_target, root_val = mcts.search_for_self_play(
        board, temperature=1.0, add_noise=True
    )

    assert move in board.legal_moves
    assert len(policy_target) >= 1
    assert abs(sum(policy_target.values()) - 1.0) < 1e-5
    assert -1.0 <= root_val <= 1.0
    legal_indices = {move_to_index(m) for m in board.legal_moves}
    assert set(policy_target.keys()).issubset(legal_indices)


def test_mirror_move_index_is_involution() -> None:
    for move in chess.Board().legal_moves:
        idx = move_to_index(move)
        assert mirror_move_index(mirror_move_index(idx)) == idx


def test_replay_buffer_save_load_and_maxlen(tmp_path: Path) -> None:
    buf = ReplayBuffer(max_size=3)
    samples = [
        SelfPlaySample(
            fen=chess.Board().fen(),
            last_move_uci="",
            policy_target={796: 0.7, 860: 0.3},
            value=1.0 if i % 2 == 0 else -1.0,
        )
        for i in range(5)
    ]
    buf.extend(samples)
    assert len(buf) == 3

    jsonl_path = tmp_path / "replay.jsonl"
    buf.save_jsonl(jsonl_path)

    buf2 = ReplayBuffer(max_size=10)
    loaded = buf2.load_jsonl(jsonl_path)
    assert loaded == 3
    assert len(buf2) == 3
    assert buf2.samples()[0].policy_target == {796: 0.7, 860: 0.3}


def test_self_play_dataset_and_augmentation() -> None:
    board = chess.Board()
    move = chess.Move.from_uci("e2e4")
    sample = SelfPlaySample(
        fen=board.fen(),
        last_move_uci="",
        policy_target={move_to_index(move): 1.0},
        value=1.0,
    )
    ds = SelfPlayDataset([sample] * 6, augment=True, seed=7)
    state, policy_vec, val = ds[0]
    assert state.shape == (15, 8, 8)
    assert policy_vec.shape == (POLICY_SIZE,)
    assert abs(float(policy_vec.sum().item()) - 1.0) < 1e-5
    assert float(val.item()) == pytest.approx(1.0)


def test_alphazero_loss_and_end_to_end_iteration(tmp_path: Path) -> None:
    device = torch.device("cpu")
    model = _tiny_model()

    # 1. Self-Play sinh mẫu thật từ mô hình nhỏ
    samples, sp_stats = generate_self_play_games(
        model,
        device,
        num_games=2,
        num_simulations=4,
        temp_threshold=4,
        max_moves=10,
    )
    assert sp_stats.games == 2
    assert len(samples) > 0

    buf = ReplayBuffer(max_size=1000)
    buf.extend(samples)

    # 2. Clone & train trên Replay Buffer bằng Soft Cross-Entropy + MSE
    candidate = clone_model(model, device)
    before_weight = next(candidate.parameters()).detach().clone()

    train_metrics = train_on_replay_buffer(
        candidate,
        buf,
        device,
        epochs=1,
        batch_size=8,
        lr=1e-3,
        augment=True,
        seed=42,
    )
    after_weight = next(candidate.parameters()).detach()
    assert train_metrics.loss > 0.0
    assert not torch.equal(before_weight, after_weight)

    # 3. Arena match giữa candidate và defender
    arena_res = play_arena_match(
        candidate,
        model,
        device,
        num_games=2,
        num_simulations=4,
        max_moves=10,
        gating_threshold=0.55,
    )
    assert arena_res.games == 2
    assert 0.0 <= arena_res.score <= 1.0

    # 4. Elo helper & vẽ biểu đồ AlphaZero
    assert compute_elo_diff(0.5) == pytest.approx(0.0, abs=1e-6)
    assert compute_elo_diff(0.75) > 0.0
    assert compute_elo_diff(0.25) < 0.0

    history = [
        {
            "iteration": 1,
            "self_play": sp_stats.as_dict(),
            "train": train_metrics.as_dict(),
            "arena": arena_res.as_dict(),
            "cumulative_elo": arena_res.elo_diff if arena_res.accepted else 0.0,
        }
    ]
    out_png = plot_alphazero_history(history, tmp_path / "alphazero_curve.png")
    assert out_png.exists() and out_png.stat().st_size > 0


def test_alphazero_loss_zero_for_perfect_prediction() -> None:
    logits = torch.full((2, POLICY_SIZE), -100.0)
    logits[0, 10] = 100.0
    logits[1, 20] = 100.0
    targets = torch.zeros((2, POLICY_SIZE))
    targets[0, 10] = 1.0
    targets[1, 20] = 1.0
    v_pred = torch.tensor([[1.0], [-1.0]])
    v_true = torch.tensor([1.0, -1.0])

    total, p_loss, v_loss = alphazero_loss(logits, v_pred, targets, v_true)
    assert float(p_loss.item()) < 1e-5
    assert float(v_loss.item()) < 1e-6
    assert float(total.item()) < 1e-5
