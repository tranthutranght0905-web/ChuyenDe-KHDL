"""Kết nối Chess AI (Policy–Value + Batched MCTS) trực tiếp lên Lichess Bot API.

Ví dụ sử dụng:
    # 1. Nâng cấp tài khoản mới thành BOT + online chờ nhận kèo:
    $env:LICHESS_TOKEN = "lip_xxxxxxxx"
    python scripts/lichess_bot.py --upgrade --checkpoint checkpoints/alphazero_best.pt --mcts 256 --movetime 1.0

    # 2. Tự động thách đấu một bot khác trên Lichess (vd: maia1 / maia5 / maia9):
    python scripts/lichess_bot.py --checkpoint checkpoints/alphazero_best.pt --mcts 256 --movetime 1.0 --challenge maia5 --rated
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import chess
import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chess_ai.evaluation.predict import PolicyValueEngine, load_model_from_checkpoint  # noqa: E402
from chess_ai.utils import get_logger, resolve_device  # noqa: E402

LICHESS_API = "https://lichess.org"


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def get_account(client: httpx.Client, token: str) -> dict:
    res = client.get(f"{LICHESS_API}/api/account", headers=_headers(token), timeout=15.0)
    res.raise_for_status()
    return res.json()


def upgrade_to_bot(client: httpx.Client, token: str, logger) -> bool:
    res = client.post(f"{LICHESS_API}/api/bot/account/upgrade", headers=_headers(token), timeout=15.0)
    if res.status_code == 200:
        logger.info("Đã nâng cấp tài khoản lên Lichess BOT thành công!")
        return True
    logger.warning("Không thể nâng cấp lên BOT (HTTP %s): %s", res.status_code, res.text)
    return False


def send_challenge(
    client: httpx.Client,
    token: str,
    opponent: str,
    clock_limit: int,
    clock_increment: int,
    rated: bool,
    color: str,
    logger,
) -> Optional[str]:
    payload = {
        "rated": "true" if rated else "false",
        "clock.limit": str(clock_limit),
        "clock.increment": str(clock_increment),
        "color": color,
        "variant": "standard",
    }
    res = client.post(
        f"{LICHESS_API}/api/challenge/{opponent}",
        headers=_headers(token),
        data=payload,
        timeout=15.0,
    )
    if res.status_code in (200, 201):
        data = res.json()
        cid = data.get("id") or data.get("challenge", {}).get("id")
        logger.info(
            "Đã gửi lời thách đấu tới %s (%s, %d+%d, id=%s)",
            opponent,
            "Rated" if rated else "Casual",
            clock_limit // 60,
            clock_increment,
            cid,
        )
        return cid
    logger.error("Gửi thách đấu tới %s thất bại (HTTP %s): %s", opponent, res.status_code, res.text)
    return None


def _build_board(initial_fen: str, moves_str: str) -> tuple[chess.Board, Optional[chess.Move]]:
    if not initial_fen or initial_fen == "startpos":
        board = chess.Board()
    else:
        board = chess.Board(initial_fen)

    last_move: Optional[chess.Move] = None
    if moves_str:
        for uci in moves_str.strip().split():
            mv = chess.Move.from_uci(uci)
            board.push(mv)
            last_move = mv
    return board, last_move


def play_game_loop(
    game_id: str,
    bot_id: str,
    token: str,
    engine: PolicyValueEngine,
    engine_lock: threading.Lock,
    mcts_sims: int,
    movetime: Optional[float],
    temperature: float,
    logger,
) -> None:
    logger.info("[%s] Bắt đầu ván đấu: https://lichess.org/%s", game_id, game_id)
    my_color: Optional[bool] = None
    initial_fen = "startpos"

    def maybe_make_move(state: dict) -> None:
        nonlocal my_color, initial_fen
        status = state.get("status", "started")
        if status != "started":
            logger.info("[%s] Ván đấu kết thúc: status=%s, winner=%s", game_id, status, state.get("winner"))
            return
        if my_color is None:
            return

        moves_str = state.get("moves", "")
        board, last_move = _build_board(initial_fen, moves_str)
        if board.is_game_over() or board.turn != my_color:
            return

        t0 = time.perf_counter()
        with engine_lock:
            move, val = engine.select_move_with_value(
                board,
                last_move=last_move,
                temperature=temperature,
                lookahead=1,
                mcts_simulations=mcts_sims,
                max_time_sec=movetime,
            )
        dt = time.perf_counter() - t0

        with httpx.Client(timeout=15.0) as post_client:
            res = post_client.post(
                f"{LICHESS_API}/api/bot/game/{game_id}/move/{move.uci()}",
                headers=_headers(token),
            )
            if res.status_code == 200:
                logger.info(
                    "[%s] Bot đi %s (val=%+.3f, %.2fs)",
                    game_id,
                    move.uci(),
                    val,
                    dt,
                )
            else:
                logger.warning("[%s] Gửi nước %s lỗi HTTP %s: %s", game_id, move.uci(), res.status_code, res.text)

    try:
        with httpx.Client(timeout=None) as stream_client:
            with stream_client.stream(
                "GET",
                f"{LICHESS_API}/api/bot/game/stream/{game_id}",
                headers=_headers(token),
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    etype = event.get("type")
                    if etype == "gameFull":
                        white_id = (event.get("white") or {}).get("id", "").lower()
                        black_id = (event.get("black") or {}).get("id", "").lower()
                        if white_id == bot_id:
                            my_color = chess.WHITE
                        elif black_id == bot_id:
                            my_color = chess.BLACK
                        initial_fen = event.get("initialFen") or "startpos"
                        logger.info(
                            "[%s] %s (Trắng) vs %s (Đen) | Bot cầm %s",
                            game_id,
                            white_id or "?",
                            black_id or "?",
                            "Trắng" if my_color == chess.WHITE else "Đen",
                        )
                        maybe_make_move(event.get("state") or {})
                    elif etype == "gameState":
                        maybe_make_move(event)
    except Exception as exc:
        logger.error("[%s] Lỗi stream ván đấu: %s", game_id, exc)


def fetch_online_bots(
    client: httpx.Client,
    token: str,
    exclude_id: str,
    min_elo: int,
    max_elo: int,
    limit: int = 60,
) -> list[tuple[str, int]]:
    """Lấy danh sách các Bot đang ONLINE trên Lichess lọc theo khoảng Elo Blitz."""
    bots: list[tuple[str, int]] = []
    with client.stream(
        "GET",
        f"{LICHESS_API}/api/bot/online",
        params={"nb": limit},
        headers=_headers(token),
        timeout=15.0,
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            item = json.loads(line)
            uname = item.get("username") or item.get("id")
            if not uname or uname.lower() == exclude_id:
                continue
            blitz = (item.get("perfs") or {}).get("blitz") or {}
            rating = int(blitz.get("rating") or 1500)
            if min_elo <= rating <= max_elo:
                bots.append((uname, rating))
    random.shuffle(bots)
    return bots


def auto_match_worker(
    token: str,
    bot_id: str,
    active_games: set[str],
    clock_limit: int,
    clock_increment: int,
    rated: bool,
    color: str,
    min_elo: int,
    max_elo: int,
    max_games: int,
    logger,
) -> None:
    """Tự động tìm bot đang online trên Lichess và gửi kèo liên tục khi rảnh."""
    tried_recently: dict[str, float] = {}
    games_started = 0

    with httpx.Client(timeout=15.0) as client:
        while max_games <= 0 or games_started < max_games:
            # Chờ đến khi bot không còn ván nào đang đánh.
            if active_games:
                time.sleep(3.0)
                continue

            try:
                candidates = fetch_online_bots(client, token, bot_id, min_elo, max_elo)
            except Exception as exc:
                logger.warning("Không lấy được danh sách bot online (%s), thử lại sau 10s...", exc)
                time.sleep(10.0)
                continue

            now = time.time()
            # Lọc bớt các bot vừa thử trong 5 phút gần nhất.
            fresh = [(u, r) for u, r in candidates if now - tried_recently.get(u.lower(), 0.0) > 300.0]
            if not fresh:
                tried_recently.clear()
                fresh = candidates

            if not fresh:
                logger.info("Không tìm thấy bot online trong khoảng %d–%d Elo, thử lại sau 15s...", min_elo, max_elo)
                time.sleep(15.0)
                continue

            for opponent, rating in fresh:
                if active_games:
                    break
                tried_recently[opponent.lower()] = time.time()
                logger.info("Auto-match: đang gửi kèo tới %s (Blitz ~%d Elo)...", opponent, rating)
                cid = send_challenge(
                    client,
                    token,
                    opponent=opponent,
                    clock_limit=clock_limit,
                    clock_increment=clock_increment,
                    rated=rated,
                    color=color,
                    logger=logger,
                )
                if not cid:
                    time.sleep(2.0)
                    continue

                # Đợi tối đa 15s xem đối thủ có nhận kèo không.
                accepted = False
                for _ in range(15):
                    if active_games:
                        accepted = True
                        games_started += 1
                        break
                    time.sleep(1.0)

                if accepted:
                    break

                # Huỷ kèo nếu quá 15s chưa ai nhận rồi sang bot tiếp theo.
                try:
                    client.post(f"{LICHESS_API}/api/challenge/{cid}/cancel", headers=_headers(token))
                except Exception:
                    pass
                logger.info("Auto-match: %s không nhận sau 15s -> chuyển sang bot khác.", opponent)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chạy Chess AI làm Bot online trên Lichess.")
    parser.add_argument("--token", default=os.environ.get("LICHESS_TOKEN", ""), help="Lichess API token (hoặc set env LICHESS_TOKEN).")
    parser.add_argument("--checkpoint", default="checkpoints/alphazero_best.pt", help="Đường dẫn file checkpoint .pt.")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument("--mcts", type=int, default=256, help="Số lượt mô phỏng Batched MCTS mỗi nước.")
    parser.add_argument("--movetime", type=float, default=1.0, help="Thời gian tối đa (giây) cho mỗi nước đi.")
    parser.add_argument("--temperature", type=float, default=0.0, help="0.0 = đánh mạnh nhất (greedy).")
    parser.add_argument("--upgrade", action="store_true", help="Tự động gọi API nâng cấp tài khoản lên BOT trước khi chạy.")
    parser.add_argument("--challenge", default=None, help="Tên tài khoản/bot muốn tự động thách đấu (vd: maia1, maia5, maia9).")
    parser.add_argument("--clock", type=int, default=180, help="Thời gian mỗi bên (giây) khi thách đấu (mặc định 180 = 3 phút).")
    parser.add_argument("--increment", type=int, default=2, help="Cộng giây mỗi nước (mặc định 2s).")
    parser.add_argument("--rated", action="store_true", help="Thách đấu ván tính điểm Elo (Rated).")
    parser.add_argument("--color", choices=["random", "white", "black"], default="random")
    parser.add_argument("--auto-match", action="store_true", help="Tự động tìm & thách đấu các bot đang online trên Lichess.")
    parser.add_argument("--min-elo", type=int, default=1200, help="Elo tối thiểu của bot đối thủ khi dùng --auto-match.")
    parser.add_argument("--max-elo", type=int, default=2200, help="Elo tối đa của bot đối thủ khi dùng --auto-match.")
    parser.add_argument("--max-games", type=int, default=0, help="Số ván tối đa cho --auto-match (0 = không giới hạn).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = get_logger("chess_ai.lichess_bot")

    token = args.token.strip()
    if not token:
        logger.error("Thiếu Lichess API token! Truyền --token <TOKEN> hoặc đặt $env:LICHESS_TOKEN.")
        return 1

    device = resolve_device(args.device)
    logger.info("Đang nạp checkpoint %s trên %s...", args.checkpoint, device)
    model, _, _ = load_model_from_checkpoint(args.checkpoint, device=device)
    engine = PolicyValueEngine(model, device=device)
    engine_lock = threading.Lock()

    with httpx.Client(timeout=15.0) as client:
        if args.upgrade:
            upgrade_to_bot(client, token, logger)

        account = get_account(client, token)
        bot_id = account["id"].lower()
        title = account.get("title")
        logger.info("Đăng nhập Lichess: %s (title=%s)", account.get("username"), title)
        if title != "BOT":
            logger.warning(
                "Tài khoản '%s' CHƯA có danh hiệu BOT! Hãy chạy kèm --upgrade trên một tài khoản mới chưa chơi ván nào.",
                account.get("username"),
            )

        if args.challenge:
            send_challenge(
                client,
                token,
                opponent=args.challenge,
                clock_limit=args.clock,
                clock_increment=args.increment,
                rated=args.rated,
                color=args.color,
                logger=logger,
            )

    active_games: set[str] = set()
    if args.auto_match:
        threading.Thread(
            target=auto_match_worker,
            args=(
                token,
                bot_id,
                active_games,
                args.clock,
                args.increment,
                args.rated,
                args.color,
                args.min_elo,
                args.max_elo,
                args.max_games,
                logger,
            ),
            daemon=True,
        ).start()
        logger.info(
            "Đã bật Auto-Match: tự động tìm bot online (%d–%d Elo, %s).",
            args.min_elo,
            args.max_elo,
            "Rated" if args.rated else "Casual",
        )

    logger.info("Bot đang ONLINE và lắng nghe sự kiện từ Lichess (Ctrl+C để dừng)...")

    while True:
        try:
            with httpx.Client(timeout=None) as stream_client:
                with stream_client.stream(
                    "GET",
                    f"{LICHESS_API}/api/stream/event",
                    headers=_headers(token),
                ) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        ev = json.loads(line)
                        etype = ev.get("type")

                        if etype == "challenge":
                            ch = ev["challenge"]
                            cid = ch["id"]
                            variant = (ch.get("variant") or {}).get("key", "standard")
                            challenger = (ch.get("challenger") or {}).get("id", "?")
                            if challenger.lower() == bot_id:
                                continue
                            with httpx.Client(timeout=15.0) as act_client:
                                if variant == "standard":
                                    act_client.post(
                                        f"{LICHESS_API}/api/challenge/{cid}/accept",
                                        headers=_headers(token),
                                    )
                                    logger.info("Đã chấp nhận thách đấu từ %s (id=%s)", challenger, cid)
                                else:
                                    act_client.post(
                                        f"{LICHESS_API}/api/challenge/{cid}/decline",
                                        headers=_headers(token),
                                        data={"reason": "standard"},
                                    )
                                    logger.info("Từ chối biến thể %s từ %s", variant, challenger)

                        elif etype == "gameStart":
                            gid = ev["game"]["id"]
                            if gid in active_games:
                                continue
                            active_games.add(gid)

                            def _runner(game_id: str = gid) -> None:
                                try:
                                    play_game_loop(
                                        game_id=game_id,
                                        bot_id=bot_id,
                                        token=token,
                                        engine=engine,
                                        engine_lock=engine_lock,
                                        mcts_sims=args.mcts,
                                        movetime=args.movetime,
                                        temperature=args.temperature,
                                        logger=logger,
                                    )
                                finally:
                                    active_games.discard(game_id)

                            threading.Thread(target=_runner, daemon=True).start()
        except KeyboardInterrupt:
            logger.info("Đã dừng Lichess Bot.")
            return 0
        except Exception as exc:
            logger.warning("Mất kết nối stream (%s), tự kết nối lại sau 3s...", exc)
            time.sleep(3.0)


if __name__ == "__main__":
    raise SystemExit(main())
