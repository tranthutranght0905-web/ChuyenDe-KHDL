"""Cho engine đã huấn luyện đấu với đối thủ ngẫu nhiên hoặc Stockfish.

Ví dụ::

    # 20 ván với đối thủ ngẫu nhiên
    python scripts/play.py --checkpoint checkpoints/best.pt --vs random --games 20

    # 10 ván với Stockfish giới hạn ~1320 Elo
    python scripts/play.py --checkpoint checkpoints/best.pt --vs stockfish \\
        --stockfish "C:/engines/stockfish/stockfish.exe" --games 10 --stockfish-elo 1320
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from chess_ai.evaluation import (
    PolicyValueEngine,
    load_model_from_checkpoint,
    play_vs_random,
    play_vs_stockfish,
)
from chess_ai.utils import get_logger, resolve_device


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Play games with the trained engine.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--vs", choices=["random", "stockfish"], default="random")
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy play")
    parser.add_argument("--lookahead", type=int, choices=[0, 1], default=1, help="0 = policy-only, 1 = smart 1-ply lookahead")
    parser.add_argument("--mcts", type=int, default=0, help="MCTS PUCT simulations per move (0 = disabled, e.g. 64)")
    parser.add_argument("--max-plies", type=int, default=300)
    parser.add_argument("--device", default="auto")
    # Tuỳ chọn Stockfish
    parser.add_argument("--stockfish", default="stockfish", help="Path to the Stockfish binary.")
    parser.add_argument("--stockfish-elo", type=int, default=None)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--movetime", type=float, default=None, help="Seconds per Stockfish move.")
    parser.add_argument("--output", default=None, help="Optional JSON file for the game log.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logger = get_logger("chess_ai.play")
    device = resolve_device(args.device)

    # Nạp model và bọc trong engine chọn nước.
    model, _, _ = load_model_from_checkpoint(args.checkpoint, device=device)
    engine = PolicyValueEngine(model, device=device)

    # Chọn đối thủ.
    if args.vs == "random":
        result = play_vs_random(
            engine, num_games=args.games, temperature=args.temperature,
            max_plies=args.max_plies, lookahead=args.lookahead,
            mcts_simulations=args.mcts, logger=logger,
        )
    else:
        result = play_vs_stockfish(
            engine,
            stockfish_path=args.stockfish,
            num_games=args.games,
            elo=args.stockfish_elo,
            depth=args.depth,
            movetime=args.movetime,
            temperature=args.temperature,
            max_plies=args.max_plies,
            lookahead=args.lookahead,
            mcts_simulations=args.mcts,
            logger=logger,
        )

    logger.info("Result vs %s: %s", args.vs, result.summary())

    # Ghi log chi tiết ra JSON nếu được yêu cầu.
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as handle:
            json.dump(
                {"opponent": args.vs, "summary": result.summary(),
                 "wins": result.wins, "losses": result.losses, "draws": result.draws,
                 "games": result.games},
                handle, indent=2,
            )
        logger.info("Saved game log to %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
