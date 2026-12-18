"""Kiểm thử cho các nâng cấp suy luận: ONNX Runtime, Background Pondering & Syzygy Tablebase."""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import chess
import pytest
import torch

from chess_ai.config import Config
from chess_ai.evaluation.mcts import PolicyValueMCTS
from chess_ai.evaluation.predict import PolicyValueEngine
from chess_ai.evaluation.tablebase import probe_endgame_tablebase
from chess_ai.models import build_model


def _make_tiny_checkpoint(tmp_path: Path) -> tuple[torch.nn.Module, Path]:
    cfg = Config()
    cfg.model.channels = 16
    cfg.model.num_res_blocks = 1
    cfg.model.use_se = True
    model = build_model(cfg.model)
    model.eval()
    ckpt = tmp_path / "tiny.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": {}}, ckpt)
    return model, ckpt


def test_onnx_runtime_export_and_parity(tmp_path: Path) -> None:
    """ONNX Runtime xuất tự động từ .pt và cho đầu ra khớp sát PyTorch."""
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")

    model, ckpt = _make_tiny_checkpoint(tmp_path)
    board = chess.Board()

    eng_pt = PolicyValueEngine(model, device=torch.device("cpu"), checkpoint_path=ckpt, use_onnx=False)
    eng_ort = PolicyValueEngine(model, device=torch.device("cpu"), checkpoint_path=ckpt, use_onnx=True)

    assert eng_pt.backend_name == "pytorch"
    assert eng_ort.backend_name == "onnxruntime"
    assert ckpt.with_suffix(".onnx").exists()

    p_pt, v_pt = eng_pt.evaluate(board)
    p_ort, v_ort = eng_ort.evaluate(board)
    assert float((p_pt - p_ort).abs().max().item()) < 1e-4
    assert abs(v_pt - v_ort) < 1e-4

    # Kiểm tra evaluate_batch (dynamic batch axis).
    boards = [chess.Board(), chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")]
    res_pt = eng_pt.evaluate_batch(boards)
    res_ort = eng_ort.evaluate_batch(boards)
    for (pp, vp), (po, vo) in zip(res_pt, res_ort):
        assert float((pp - po).abs().max().item()) < 1e-4
        assert abs(vp - vo) < 1e-4


def test_background_pondering_and_tree_reuse(tmp_path: Path) -> None:
    """Background Pondering mở rộng cây ở nền và dừng sạch khi người chơi đi nước mới."""
    model, _ = _make_tiny_checkpoint(tmp_path)
    engine = PolicyValueEngine(model, device=torch.device("cpu"), use_onnx=False)
    mcts = PolicyValueMCTS(engine, num_simulations=16, batch_size=4, reuse_tree=True)

    # AI vừa đi e2e4 -> bắt đầu ponder ở thế cờ lượt Đen.
    board = chess.Board()
    ai_move = chess.Move.from_uci("e2e4")
    board.push(ai_move)

    mcts.start_pondering(board, last_move=ai_move, max_time_sec=1.5, max_simulations=64)
    time.sleep(0.15)  # Cho luồng nền kịp chạy vài batch.

    # Người chơi đi e7e5 -> gọi select_move_with_value phải dừng pondering sạch và trả nước hợp lệ.
    opp_move = chess.Move.from_uci("e7e5")
    board.push(opp_move)
    chosen, val = mcts.select_move_with_value(board, last_move=opp_move, temperature=0.0, max_time_sec=0.1)
    assert chosen in board.legal_moves
    assert -1.0 <= val <= 1.0
    mcts.stop_pondering()


def test_tablebase_skips_opening_and_probes_endgame_mock() -> None:
    """Tablebase bỏ qua thế cờ > 7 quân và chọn đúng nước tối ưu khi <= 7 quân."""
    # Thế cờ khai cuộc (32 quân) -> luôn trả None ngay lập tức.
    assert probe_endgame_tablebase(chess.Board(), allow_online=False) is None
    assert probe_endgame_tablebase(chess.Board(), allow_online=True) is None

    # Thế cờ tàn cuộc 3 quân: Trắng Vua+Hậu vs Đen Vua.
    endgame = chess.Board("8/8/8/8/8/2K5/4Q3/k7 w - - 0 1")
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "category": "win",
        "moves": [{"uci": "e2b2"}],
    }

    with patch("httpx.Client.get", return_value=mock_resp):
        hit = probe_endgame_tablebase(endgame, allow_online=True, timeout_sec=0.2)

    assert hit is not None
    move, val = hit
    assert move == chess.Move.from_uci("e2b2")
    assert val > 0.9
