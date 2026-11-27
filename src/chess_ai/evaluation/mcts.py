"""Tìm kiếm cây Monte Carlo (MCTS — PUCT) thuần Policy–Value theo kiểu AlphaZero.

================================================================================
NGUYÊN LÝ HOẠT ĐỘNG (KHÔNG MINIMAX, KHÔNG ALPHA-BETA, KHÔNG HEURISTIC THỦ CÔNG)
================================================================================
MCTS chỉ sử dụng duy nhất 2 đầu ra của mạng ``ChessPolicyValueNet`` kết hợp luật
kết thúc ván của ``python-chess``:
    - Policy Head P(s, a): dẫn đường chọn nhánh tiềm năng để mở rộng.
    - Value  Head v(s)   : đánh giá thế cờ lá trong [-1, 1] theo bên đang đi.

Mỗi lượt mô phỏng (simulation) thực hiện 4 bước:
    1. Selection       : đi từ gốc xuống lá theo công thức PUCT:
                         score(s, a) = Q(s, a) + c_puct * P(s, a) * sqrt(N(s)) / (1 + N(s, a))
    2. Expansion       : tại lá chưa mở, gọi mạng Policy–Value lấy prior P(s, a)
                         cho các nước hợp lệ và tạo nút con.
    3. Evaluation      : lấy giá trị v(s) từ Value Head (hoặc -1 / 0 nếu lá là
                         trạng thái chiếu bí / hoà thực tế).
    4. Backpropagation : cộng dồn giá trị ngược lên gốc (đảo dấu ở mỗi tầng)
                         để cập nhật số lượt thăm N và giá trị trung bình Q.

Quy ước dấu của ``_MCTSNode``:
    ``value_sum`` lưu tổng giá trị theo góc nhìn của NGƯỜI VỪA ĐI NƯỚC DẪN VÀO
    NÚT ĐÓ (tức nút cha). Nhờ vậy công thức PUCT tại nút cha chỉ cần dùng trực
    tiếp ``child.q_value`` mà không cần đảo dấu lại.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import chess
import torch

from ..data.encoding import move_to_index

if TYPE_CHECKING:
    from .predict import PolicyValueEngine


@dataclass
class _MCTSNode:
    """Một nút trên cây tìm kiếm MCTS."""

    prior: float
    visit_count: int = 0
    value_sum: float = 0.0
    children: Dict[chess.Move, "_MCTSNode"] = field(default_factory=dict)
    expanded: bool = False

    @property
    def q_value(self) -> float:
        """Giá trị trung bình Q(s, a) theo góc nhìn của nút cha."""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


class PolicyValueMCTS:
    """Bộ tìm kiếm MCTS (PUCT) thuần Policy–Value."""

    def __init__(
        self,
        engine: "PolicyValueEngine",
        num_simulations: int = 64,
        c_puct: float = 1.5,
        max_children: int = 24,
    ) -> None:
        self.engine = engine
        self.num_simulations = max(1, int(num_simulations))
        self.c_puct = float(c_puct)
        self.max_children = max(1, int(max_children))

    def _select_child(self, node: _MCTSNode) -> Tuple[chess.Move, _MCTSNode]:
        """Bước 1 (Selection): chọn nước con tối đa hoá công thức PUCT."""

        sqrt_parent = math.sqrt(max(1, node.visit_count))
        best_score = -float("inf")
        best_move: Optional[chess.Move] = None
        best_child: Optional[_MCTSNode] = None

        for move, child in node.children.items():
            # Q(s, a) + c_puct * P(s, a) * sqrt(N(s)) / (1 + N(s, a))
            u = self.c_puct * child.prior * sqrt_parent / (1.0 + child.visit_count)
            score = child.q_value + u
            if score > best_score:
                best_score = score
                best_move = move
                best_child = child

        assert best_move is not None and best_child is not None
        return best_move, best_child

    def _expand_and_evaluate(
        self,
        node: _MCTSNode,
        board: chess.Board,
        last_move: Optional[chess.Move],
        eval_cache: Dict[Tuple[str, str], Tuple[torch.Tensor, float]],
        is_root: bool = False,
    ) -> float:
        """Bước 2 & 3 (Expansion + Evaluation).

        Trả về ``leaf_value`` trong ``[-1, 1]`` theo góc nhìn BÊN ĐANG ĐI tại
        ``board`` (lá hiện tại).
        """

        # Nếu là trạng thái kết thúc thực tế -> dùng đúng kết quả luật cờ.
        if board.is_game_over(claim_draw=True):
            return -1.0 if board.is_checkmate() else 0.0

        # Nếu bên sắp đi tại lá bên trong cây có nước chiếu hết ngay -> thắng +1.0.
        if not is_root:
            mate_move = _find_mate_in_one_fast(board)
            if mate_move is not None:
                return 1.0

        # Kiểm tra cache trong cùng lần tìm kiếm để tránh gọi mạng lặp lại.
        cache_key = (board.epd(), last_move.uci() if last_move is not None else "")
        cached = eval_cache.get(cache_key)
        if cached is None:
            probs, value = self.engine.evaluate(board, last_move=last_move, use_mask=True)
            eval_cache[cache_key] = (probs, value)
        else:
            probs, value = cached

        # Lấy danh sách nước hợp lệ kèm xác suất tiên nghiệm từ Policy Head.
        # Khi có phong cấp, ưu tiên phong Hậu nếu nhiều quân phong cấp trùng index.
        scored_moves: List[Tuple[chess.Move, float]] = []
        seen_pairs: Dict[Tuple[int, int], int] = {}
        for move in board.legal_moves:
            pair = (move.from_square, move.to_square)
            prior = float(probs[move_to_index(move)].item())
            if pair in seen_pairs:
                if move.promotion == chess.QUEEN:
                    scored_moves[seen_pairs[pair]] = (move, prior)
                continue
            seen_pairs[pair] = len(scored_moves)
            scored_moves.append((move, prior))

        # Giữ top max_children nước theo Policy prior để cây gọn và sâu hơn.
        if len(scored_moves) > self.max_children:
            scored_moves.sort(key=lambda item: item[1], reverse=True)
            scored_moves = scored_moves[: self.max_children]

        prior_sum = sum(p for _, p in scored_moves)
        if prior_sum <= 0.0:
            uniform = 1.0 / max(1, len(scored_moves))
            for move, _ in scored_moves:
                node.children[move] = _MCTSNode(prior=uniform)
        else:
            for move, p in scored_moves:
                node.children[move] = _MCTSNode(prior=p / prior_sum)

        node.expanded = True
        return float(value)

    def _backpropagate(self, path: List[_MCTSNode], leaf_value: float) -> None:
        """Bước 4 (Backpropagation): cập nhật ngược từ lá lên gốc, đảo dấu từng tầng."""

        # leaf_value theo góc nhìn bên sắp đi ở nút lá -> đảo dấu thành góc nhìn cha của lá.
        value = -leaf_value
        for node in reversed(path):
            node.visit_count += 1
            node.value_sum += value
            value = -value

    def search(
        self,
        board: chess.Board,
        last_move: Optional[chess.Move] = None,
    ) -> Tuple[Dict[chess.Move, _MCTSNode], float]:
        """Chạy ``num_simulations`` lượt MCTS từ ``board`` và trả về ``(children, root_eval)``."""

        root = _MCTSNode(prior=1.0)
        eval_cache: Dict[Tuple[str, str], Tuple[torch.Tensor, float]] = {}

        # Mở rộng nút gốc trước.
        root_eval = self._expand_and_evaluate(root, board, last_move, eval_cache, is_root=True)
        if not root.children:
            return {}, root_eval

        # Nếu có duy nhất 1 nước hợp lệ -> không cần chạy mô phỏng.
        if len(root.children) == 1:
            only_move = next(iter(root.children))
            root.children[only_move].visit_count = 1
            root.children[only_move].value_sum = root_eval
            return root.children, root_eval

        for _ in range(self.num_simulations):
            sim_board = board.copy(stack=True)
            node = root
            path: List[_MCTSNode] = [root]
            cur_last_move = last_move

            # 1) Selection: đi sâu tới lá chưa mở hoặc thế cờ kết thúc.
            while node.expanded and node.children:
                move, node = self._select_child(node)
                sim_board.push(move)
                cur_last_move = move
                path.append(node)

            # 2 & 3) Expansion + Evaluation bằng mạng Policy–Value.
            leaf_value = self._expand_and_evaluate(node, sim_board, cur_last_move, eval_cache)

            # 4) Backpropagation lên toàn bộ đường đi.
            self._backpropagate(path, leaf_value)

        return root.children, root_eval

    def select_move_with_value(
        self,
        board: chess.Board,
        last_move: Optional[chess.Move] = None,
        temperature: float = 0.0,
    ) -> Tuple[chess.Move, float]:
        """Chọn một nước đi bằng MCTS và trả về ``(move, estimated_value)``."""

        # Kiểm tra nhanh chiếu hết 1 nước (kết thúc tức thì theo luật cờ).
        for move in board.legal_moves:
            board.push(move)
            is_mate = board.is_checkmate()
            board.pop()
            if is_mate:
                return move, 1.0

        children, root_eval = self.search(board, last_move=last_move)
        if not children:
            raise ValueError("No legal moves available.")

        moves = list(children.keys())
        nodes = [children[m] for m in moves]

        if temperature <= 0:
            # Chọn nước được thăm nhiều nhất (hoà lượt thăm thì ưu tiên Q cao hơn).
            best_idx = max(
                range(len(moves)),
                key=lambda i: (nodes[i].visit_count, nodes[i].q_value, nodes[i].prior),
            )
            chosen_node = nodes[best_idx]
            val = chosen_node.q_value if chosen_node.visit_count > 0 else root_eval
            return moves[best_idx], float(val)

        # Lấy mẫu theo phân phối lượt thăm N(s, a) ** (1 / temperature) kiểu AlphaZero.
        visits = torch.tensor(
            [max(0, n.visit_count) for n in nodes], dtype=torch.float32
        )
        if float(visits.sum().item()) <= 0:
            best_idx = max(range(len(moves)), key=lambda i: nodes[i].prior)
            return moves[best_idx], float(root_eval)

        inv_temp = 1.0 / max(temperature, 1e-4)
        # Dùng log-space ổn định số học khi temperature nhỏ (inv_temp lớn).
        log_visits = torch.where(
            visits > 0,
            torch.log(visits.clamp_min(1e-8)) * inv_temp,
            torch.tensor(-1e9, dtype=torch.float32),
        )
        probs = torch.softmax(log_visits, dim=0)
        chosen_idx = int(torch.multinomial(probs, num_samples=1).item())
        chosen_node = nodes[chosen_idx]
        val = chosen_node.q_value if chosen_node.visit_count > 0 else root_eval
        return moves[chosen_idx], float(val)


def _find_mate_in_one_fast(board: chess.Board) -> Optional[chess.Move]:
    """Kiểm tra nhanh nước chiếu hết 1 nước (chỉ thử các nước có gây chiếu)."""

    for move in board.legal_moves:
        if not board.gives_check(move):
            continue
        board.push(move)
        is_mate = board.is_checkmate()
        board.pop()
        if is_mate:
            return move
    return None
