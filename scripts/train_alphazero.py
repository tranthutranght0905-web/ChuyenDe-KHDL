"""Chạy vòng lặp Học tăng cường Tự chơi AlphaZero (Self-Play RL + Arena Gating).

Ví dụ sử dụng:
    # 1. Warm-start từ checkpoint Supervised Learning Lichess (khuyên dùng trên Colab T4):
    python scripts/train_alphazero.py \\
        --checkpoint checkpoints/best.pt \\
        --iterations 5 \\
        --games-per-iter 20 \\
        --mcts-sims 48 \\
        --arena-games 10

    # 2. Chạy thử nhanh (smoke test trên CPU):
    python scripts/train_alphazero.py \\
        --checkpoint checkpoints/best.pt \\
        --iterations 1 \\
        --games-per-iter 2 \\
        --mcts-sims 8 \\
        --arena-games 2 \\
        --max-moves 40
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

# Thêm src/ vào sys.path khi chạy trực tiếp từ thư mục gốc dự án.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chess_ai.config import Config, load_config, to_dict  # noqa: E402
from chess_ai.evaluation.arena import play_arena_match, plot_alphazero_history  # noqa: E402
from chess_ai.evaluation.predict import load_model_from_checkpoint  # noqa: E402
from chess_ai.models import build_model  # noqa: E402
from chess_ai.training.alphazero import (  # noqa: E402
    ReplayBuffer,
    clone_model,
    generate_self_play_games,
    train_on_replay_buffer,
)
from chess_ai.utils.seed import resolve_device, set_seed  # noqa: E402


def _save_alphazero_checkpoint(
    path: Path,
    model: torch.nn.Module,
    cfg: Config,
    iteration: int,
    metrics: Dict[str, Any],
    history: List[Dict[str, Any]],
) -> None:
    """Lưu checkpoint tương thích 100% với ``load_model_from_checkpoint`` và Web UI."""

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": iteration,
        "iteration": iteration,
        "training_mode": "alphazero_self_play",
        "model_state_dict": model.state_dict(),
        "best_val_loss": float(metrics.get("train", {}).get("loss", 0.0)),
        "metrics": metrics,
        "config": to_dict(cfg),
        "history": history,
    }
    torch.save(payload, path)

    meta_path = path.with_suffix(path.suffix + ".meta.json")
    meta = {
        "epoch": iteration,
        "iteration": iteration,
        "training_mode": "alphazero_self_play",
        "metrics": metrics,
        "config": to_dict(cfg),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Huấn luyện AlphaZero Self-Play RL (Policy-Value ResNet + MCTS PUCT + Arena)."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best.pt",
        help="Checkpoint khởi tạo (Warm-Start từ SL). Truyền 'none' để train từ đầu.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="File YAML cấu hình kiến trúc (chỉ dùng khi --checkpoint none).",
    )
    parser.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations", type=int, default=5, help="Số vòng lặp AlphaZero.")
    parser.add_argument("--games-per-iter", type=int, default=20, help="Số ván tự chơi mỗi vòng.")
    parser.add_argument("--mcts-sims", type=int, default=48, help="Số lượt mô phỏng MCTS khi tự chơi.")
    parser.add_argument("--arena-sims", type=int, default=32, help="Số lượt mô phỏng MCTS khi đấu Arena.")
    parser.add_argument("--arena-games", type=int, default=10, help="Số ván Arena mỗi vòng.")
    parser.add_argument("--gating-threshold", type=float, default=0.55, help="Ngưỡng điểm chấp nhận model mới.")
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.3)
    parser.add_argument("--dirichlet-epsilon", type=float, default=0.25)
    parser.add_argument("--temp-threshold", type=int, default=24, help="Số ply đầu lấy mẫu temperature=1.0.")
    parser.add_argument("--max-moves", type=int, default=160, help="Giới hạn ply mỗi ván tự chơi.")
    parser.add_argument("--buffer-size", type=int, default=50_000, help="Dung lượng Replay Buffer.")
    parser.add_argument("--train-epochs", type=int, default=2, help="Số epoch cập nhật mạng mỗi vòng.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--value-loss-weight", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true", help="Bật Mixed Precision trên CUDA.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Thư mục lưu alphazero_history.json, replay buffer và biểu đồ.",
    )
    parser.add_argument(
        "--checkpoint-out",
        type=str,
        default="checkpoints/alphazero_best.pt",
        help="Đường dẫn lưu checkpoint AlphaZero tốt nhất.",
    )
    parser.add_argument(
        "--clear-buffer",
        action="store_true",
        help="Bắt đầu Replay Buffer mới (không nạp mẫu cũ từ model đời trước).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    print(f"[AlphaZero] Device: {device} | Iterations: {args.iterations} | Games/iter: {args.games_per_iter}")

    if args.checkpoint.lower() != "none" and Path(args.checkpoint).exists():
        best_model, cfg, _ = load_model_from_checkpoint(args.checkpoint, device=device)
        print(f"[AlphaZero] Warm-start từ checkpoint: {args.checkpoint}")
    else:
        cfg = load_config(args.config)
        best_model = build_model(cfg.model).to(device)
        print(f"[AlphaZero] Khởi tạo mô hình mới từ đầu theo config: {args.config}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    replay_path = out_dir / "alphazero_replay.jsonl"
    history_path = out_dir / "alphazero_history.json"
    plot_path = out_dir / "alphazero_curve.png"
    ckpt_out = Path(args.checkpoint_out)

    buffer = ReplayBuffer(max_size=args.buffer_size)
    if replay_path.exists() and not args.clear_buffer:
        loaded = buffer.load_jsonl(replay_path)
        print(f"[AlphaZero] Đã nạp {loaded} mẫu cũ từ Replay Buffer: {replay_path}")
    elif args.clear_buffer and replay_path.exists():
        print("[AlphaZero] Bắt đầu Replay Buffer mới sạch (--clear-buffer).")

    history: List[Dict[str, Any]] = []
    cumulative_elo = 0.0
    saved_this_run = False

    for iteration in range(1, args.iterations + 1):
        t0 = time.time()
        print(f"\n================ ITERATION {iteration}/{args.iterations} ================")

        # 1) Self-Play: mô hình tốt nhất hiện tại tự chơi sinh dữ liệu (s, π_MCTS, z).
        samples, sp_stats = generate_self_play_games(
            best_model,
            device,
            num_games=args.games_per_iter,
            num_simulations=args.mcts_sims,
            c_puct=args.c_puct,
            dirichlet_alpha=args.dirichlet_alpha,
            dirichlet_epsilon=args.dirichlet_epsilon,
            temp_threshold=args.temp_threshold,
            max_moves=args.max_moves,
        )
        buffer.extend(samples)
        buffer.save_jsonl(replay_path)
        print(
            f"[Self-Play] {sp_stats.games} ván -> +{sp_stats.total_samples} thế cờ "
            f"(Buffer: {len(buffer)} | W:{sp_stats.white_wins} D:{sp_stats.draws} B:{sp_stats.black_wins} "
            f"| Avg plies: {sp_stats.avg_plies:.1f})"
        )

        # 2) Train: sao chép best_model -> candidate, huấn luyện trên Replay Buffer.
        candidate = clone_model(best_model, device)
        train_metrics = train_on_replay_buffer(
            candidate,
            buffer,
            device,
            epochs=args.train_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            value_loss_weight=args.value_loss_weight,
            augment=True,
            amp=args.amp,
            seed=args.seed + iteration,
        )
        print(
            f"[Train] Loss={train_metrics.loss:.4f} (Policy={train_metrics.policy_loss:.4f}, "
            f"Value={train_metrics.value_loss:.4f}) | Top-1 Agree={train_metrics.policy_top1_agreement*100:.2f}% "
            f"| Value MAE={train_metrics.value_mae:.4f}"
        )

        # 3) Arena Gating: cho candidate đấu với best_model.
        arena_res = play_arena_match(
            candidate,
            best_model,
            device,
            num_games=args.arena_games,
            num_simulations=args.arena_sims,
            c_puct=args.c_puct,
            max_moves=args.max_moves,
            gating_threshold=args.gating_threshold,
        )
        if arena_res.accepted:
            best_model = candidate
            cumulative_elo += arena_res.elo_diff
            status_str = "ACCEPTED -> Cập nhật best model"
        else:
            status_str = "REJECTED -> Giữ nguyên best model"

        elapsed = time.time() - t0
        print(
            f"[Arena] Challenger W:{arena_res.challenger_wins} D:{arena_res.draws} L:{arena_res.defender_wins} "
            f"| Score={arena_res.score*100:.1f}% | ΔElo={arena_res.elo_diff:+.1f} "
            f"| CumElo={cumulative_elo:+.1f} | {status_str} ({elapsed:.1f}s)"
        )

        record = {
            "iteration": iteration,
            "elapsed_sec": round(elapsed, 2),
            "buffer_size": len(buffer),
            "self_play": sp_stats.as_dict(),
            "train": train_metrics.as_dict(),
            "arena": arena_res.as_dict(),
            "cumulative_elo": round(cumulative_elo, 2),
        }
        history.append(record)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        if arena_res.accepted or not saved_this_run:
            _save_alphazero_checkpoint(ckpt_out, best_model, cfg, iteration, record, history)
            saved_this_run = True

    plot_alphazero_history(history, plot_path)
    print(f"\n[AlphaZero] Hoàn tất! Lịch sử: {history_path} | Biểu đồ: {plot_path} | Checkpoint: {ckpt_out}")


if __name__ == "__main__":
    main()
