"""Xem top-k nước đi và value của một thế cờ từ checkpoint.

Ví dụ::

    # Thế cờ xuất phát
    python scripts/predict.py --checkpoint checkpoints/best.pt

    # Một FEN cụ thể
    python scripts/predict.py --checkpoint checkpoints/best.pt \\
        --fen "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 0 3"

Mặc định script dùng MASK để chỉ hiện nước hợp lệ. Thêm ``--no-mask`` nếu muốn
xem đầu ra thô (có thể có nước sai luật).
"""

from __future__ import annotations

import argparse

import chess

import _bootstrap  # noqa: F401

from chess_ai.evaluation import load_model_from_checkpoint, predict_top_moves
from chess_ai.utils import get_logger, resolve_device

START_FEN = chess.STARTING_FEN


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict top moves for a position.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--fen", default=START_FEN, help="FEN to analyse.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-mask", action="store_true", help="Do not restrict to legal moves.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logger = get_logger("chess_ai.predict")
    device = resolve_device(args.device)

    # Nạp model và dựng bàn cờ từ FEN.
    model, _, _ = load_model_from_checkpoint(args.checkpoint, device=device)
    board = chess.Board(args.fen)

    # Suy luận: trả về danh sách (move, prob) + value.
    moves, value = predict_top_moves(
        model, board, top_k=args.top_k, device=device, use_mask=not args.no_mask
    )

    # In kết quả thân thiện.
    print()
    print(board)
    print(f"\nFEN: {board.fen()}")
    side = "White" if board.turn == chess.WHITE else "Black"
    print(f"Value (from {side}'s perspective): {value:+.3f}")
    print("\nTop moves:")
    for rank, (move, prob) in enumerate(moves, start=1):
        san = board.san(move)
        print(f"  {rank}. {move.uci():5s} {san:8s} {prob:6.2%}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
