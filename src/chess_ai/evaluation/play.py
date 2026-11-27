"""Cho mạng đã huấn luyện đấu với đối thủ ngẫu nhiên hoặc Stockfish.

================================================================================
CÁCH TÍNH ĐIỂM TRẬN ĐẤU
================================================================================
Mỗi ván chỉ có 3 kết quả theo góc nhìn của model:
    thắng (win)  -> 1 điểm
    hoà   (draw) -> 0.5 điểm
    thua  (loss) -> 0 điểm

    score = (wins + 0.5 * draws) / total_games      ∈ [0, 1]

Ví dụ: 20 ván, 8 thắng, 10 hoà, 2 thua -> (8 + 5) / 20 = 0.65 (65%).

--------------------------------------------------------------------------------
CÁCH CHƠI MỘT VÁN
--------------------------------------------------------------------------------
    board = thế ban đầu
    lặp đến khi ván kết thúc hoặc đủ max_plies:
        nếu là lượt của model:
            move = engine.select_move(board, last_move, temperature)
        ngược lại:
            move = opponent(board)        # random hoặc Stockfish
        board.push(move)

Đổi màu qua các ván (Trắng/Đen luân phiên) để kết quả công bằng.

--------------------------------------------------------------------------------
STOCKFISH
--------------------------------------------------------------------------------
Stockfish là chương trình riêng, KHÔNG cài qua pip. Cần tải binary và truyền
đường dẫn qua ``--stockfish``. Có thể giới hạn sức mạnh bằng UCI_LimitStrength
+ UCI_Elo (nếu engine hỗ trợ), hoặc Skill Level.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import chess
import chess.engine

from .predict import PolicyValueEngine

# Kiểu hàm đối thủ: nhận bàn cờ, trả về nước đi.
Opponent = Callable[[chess.Board], chess.Move]


@dataclass
class MatchResult:
    """Kết quả tổng hợp của một loạt ván, theo góc nhìn của model."""

    wins: int = 0
    losses: int = 0
    draws: int = 0
    games: List[Dict] = field(default_factory=list)  # log chi tiết từng ván

    @property
    def total(self) -> int:
        """Tổng số ván đã chơi."""
        return self.wins + self.losses + self.draws

    @property
    def score(self) -> float:
        """Điểm chuẩn cờ vua trong [0, 1] (thắng = 1, hoà = 0.5)."""

        if self.total == 0:
            return 0.0
        return (self.wins + 0.5 * self.draws) / self.total

    def summary(self) -> str:
        """Chuỗi tóm tắt kiểu ``games=20 | W=8 L=2 D=10 | score=65.0%``."""
        return (
            f"games={self.total} | W={self.wins} L={self.losses} D={self.draws} "
            f"| score={self.score:.1%}"
        )


def random_opponent(board: chess.Board) -> chess.Move:
    """Đối thủ ngẫu nhiên: chọn đều trong các nước hợp lệ.

    Đây là baseline yếu nhất, dùng để kiểm tra model có biết đi cờ hay không.
    """

    return random.choice(list(board.legal_moves))


def play_single_game(
    engine: PolicyValueEngine,
    opponent: Opponent,
    model_color: bool,
    temperature: float = 0.0,
    max_plies: int = 300,
    lookahead: int = 0,
    mcts_simulations: int = 0,
) -> Dict:
    """Chơi MỘT ván và trả về bản ghi kết quả.

    ``model_color`` là :data:`chess.WHITE` hoặc :data:`chess.BLACK`.

    Trả về dict gồm:
        result     : "win" | "loss" | "draw"
        plies      : số nước đã đi
        final_fen  : thế cờ cuối
        termination: lý do kết thúc (checkmate, stalemate, max_plies…)
    """

    board = chess.Board()
    last_move: Optional[chess.Move] = None
    plies = 0

    # Chơi đến khi luật cờ kết thúc ván hoặc chạm giới hạn số nước.
    while not board.is_game_over(claim_draw=True) and plies < max_plies:
        if board.turn == model_color:
            # Lượt của model.
            move = engine.select_move(
                board,
                last_move=last_move,
                temperature=temperature,
                lookahead=lookahead,
                mcts_simulations=mcts_simulations,
            )
        else:
            # Lượt của đối thủ.
            move = opponent(board)

        board.push(move)
        last_move = move
        plies += 1

    # Xác định kết quả theo góc nhìn model.
    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        # Không có người thắng (hoà hoặc vượt max_plies).
        result = "draw"
    elif outcome.winner == model_color:
        result = "win"
    else:
        result = "loss"

    return {
        "result": result,
        "plies": plies,
        "final_fen": board.fen(),
        "termination": str(outcome.termination) if outcome else "max_plies",
    }


def run_match(
    engine: PolicyValueEngine,
    opponent: Opponent,
    num_games: int,
    temperature: float = 0.0,
    max_plies: int = 300,
    start_as_white: bool = True,
    lookahead: int = 0,
    mcts_simulations: int = 0,
    logger=None,
) -> MatchResult:
    """Chơi ``num_games`` ván, đổi màu luân phiên, rồi tổng hợp kết quả.

    Công thức chọn màu:
        ván chẵn (0,2,4…) -> model cầm màu ``start_as_white``
        ván lẻ  (1,3,5…) -> model cầm màu ngược lại
    """

    result = MatchResult()

    for game_index in range(num_games):
        # Đổi màu mỗi ván để triệt tiêu lợi thế đi trước.
        model_color = chess.WHITE if (game_index % 2 == 0) == start_as_white else chess.BLACK

        record = play_single_game(
            engine,
            opponent,
            model_color,
            temperature=temperature,
            max_plies=max_plies,
            lookahead=lookahead,
            mcts_simulations=mcts_simulations,
        )
        record["game"] = game_index + 1
        record["model_color"] = "white" if model_color == chess.WHITE else "black"
        result.games.append(record)

        # Cộng dồn thắng/thua/hoà.
        if record["result"] == "win":
            result.wins += 1
        elif record["result"] == "loss":
            result.losses += 1
        else:
            result.draws += 1

        if logger is not None:
            logger.info(
                "Game %d/%d (%s): %s in %d plies",
                game_index + 1,
                num_games,
                record["model_color"],
                record["result"],
                record["plies"],
            )

    return result


def play_vs_random(
    engine: PolicyValueEngine,
    num_games: int = 20,
    temperature: float = 0.0,
    max_plies: int = 300,
    lookahead: int = 0,
    mcts_simulations: int = 0,
    logger=None,
) -> MatchResult:
    """Chơi ``num_games`` ván với đối thủ ngẫu nhiên."""

    return run_match(
        engine,
        random_opponent,
        num_games,
        temperature=temperature,
        max_plies=max_plies,
        lookahead=lookahead,
        mcts_simulations=mcts_simulations,
        logger=logger,
    )


def play_vs_stockfish(
    engine: PolicyValueEngine,
    stockfish_path: str,
    num_games: int = 10,
    elo: Optional[int] = None,
    depth: Optional[int] = 5,
    movetime: Optional[float] = None,
    temperature: float = 0.0,
    max_plies: int = 300,
    lookahead: int = 0,
    mcts_simulations: int = 0,
    logger=None,
) -> MatchResult:
    """Chơi ``num_games`` ván với Stockfish ở sức mạnh giới hạn.

    Tham số:
        stockfish_path: đường dẫn tới binary Stockfish.
        elo:            giới hạn Elo (nếu engine hỗ trợ UCI_Elo).
        depth:          độ sâu tìm kiếm mỗi nước.
        movetime:       nếu có, giới hạn theo thời gian (giây) thay cho depth.
    """

    # Giới hạn tìm kiếm: ưu tiên thời gian nếu được cung cấp.
    limit = chess.engine.Limit(depth=depth) if movetime is None else chess.engine.Limit(time=movetime)

    # Mở engine qua giao thức UCI.
    sf = chess.engine.SimpleEngine.popen_uci(stockfish_path)

    try:
        # Thử giới hạn Elo chuẩn UCI; nếu engine không hỗ trợ thì dùng Skill Level.
        if elo is not None:
            try:
                sf.configure({"UCI_LimitStrength": True, "UCI_Elo": int(elo)})
            except chess.engine.EngineError:
                sf.configure({"Skill Level": max(0, min(20, elo // 100))})

        def stockfish_opponent(board: chess.Board) -> chess.Move:
            """Hàm đối thủ: nhờ Stockfish tính một nước."""
            return sf.play(board, limit).move

        return run_match(
            engine,
            stockfish_opponent,
            num_games,
            temperature=temperature,
            max_plies=max_plies,
            lookahead=lookahead,
            mcts_simulations=mcts_simulations,
            logger=logger,
        )
    finally:
        # Luôn đóng engine kể cả khi có lỗi.
        sf.quit()
