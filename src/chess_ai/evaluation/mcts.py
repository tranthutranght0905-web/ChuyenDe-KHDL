"""Tìm kiếm cây Monte Carlo (Batched MCTS — PUCT) thuần Policy–Value chuẩn AlphaZero / Lc0.

================================================================================
NGUYÊN LÝ HOẠT ĐỘNG (100% THUẦN POLICY–VALUE — KHÔNG MINIMAX, KHÔNG ALPHA-BETA)
================================================================================
MCTS chỉ sử dụng duy nhất 2 đầu ra của mạng ``ChessPolicyValueNet`` kết hợp luật
kết thúc ván của ``python-chess``:
    - Policy Head P(s, a): dẫn đường chọn nhánh tiềm năng để mở rộng.
    - Value  Head v(s)   : đánh giá thế cờ lá trong [-1, 1] theo bên đang đi.

CÁC KỸ THUẬT NÂNG CAO CHUẨN ALPHAZERO / LEELA CHESS ZERO (LC0):
    1. Batched Neural Net Evaluation + Virtual Loss:
       Gom nhiều lá (``batch_size``) chạy 1 lượt forward GPU/CPU duy nhất, dùng
       Virtual Loss để các đường đi trong cùng batch phân tán sang nhiều nhánh
       khác nhau thay vì dồn vào cùng một lá.
    2. First Play Urgency (FPU Reduction — chuẩn Lc0 / KataGo):
       Các nút con chưa thăm được gán ``Q_fpu = Q_parent - fpu_reduction * sqrt(Σ P_visited)``
       thay vì 0.0 cứng, giúp tránh lãng phí mô phỏng vào nước yếu.
    3. Dynamic c_puct Scaling (chuẩn bài báo AlphaZero):
       ``c_puct(s) = log((1 + N(s) + c_base) / c_base) + c_init`` giúp độ khám phá
       co giãn mượt ở số lượt mô phỏng lớn (400–2000 sims).
    4. Exact Proven Win / Proven Loss Solver Backup:
       Lan truyền ngược trạng thái thắng/thua chắc chắn theo luật cờ (chiếu hết
       bắt buộc 1, 2, 3+ nước) để chọn ngay đòn chiếu bí bắt buộc và loại bỏ nước
       tự sát mà không cần heuristic thủ công.
    5. Cross-Move Tree Reuse + Persistent LRU Evaluation Cache:
       Tái sử dụng nhánh cây MCTS từ nước đi trước (AI đi m1 → đối thủ đáp m2)
       và lưu cache LRU các thế cờ đã đánh giá qua nhiều nước đi liên tiếp.

Quy ước dấu của ``_MCTSNode``:
    - ``value_sum`` / ``q_value`` và ``proven`` đều lưu theo góc nhìn của
      NGƯỜI VỪA ĐI NƯỚC DẪN VÀO NÚT ĐÓ (tức nút cha).
      * ``proven ==  1``: nút cha thắng bắt buộc khi chọn nước đi vào nút này.
      * ``proven == -1``: nút cha thua bắt buộc khi chọn nước đi vào nút này.
      * ``proven ==  0``: chưa chứng minh xong.
    - ``raw_value`` lưu đánh giá mạng v(s) theo góc nhìn BÊN ĐANG ĐI tại nút đó.
"""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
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
    in_flight: int = 0
    raw_value: float = 0.0
    children: Dict[chess.Move, "_MCTSNode"] = field(default_factory=dict)
    expanded: bool = False
    all_legal_expanded: bool = False
    terminal_value: Optional[float] = None  # Giá trị theo góc nhìn bên đi tại nút này
    proven: int = 0  # +1: cha thắng chắc, -1: cha thua chắc, 0: chưa chứng minh

    @property
    def q_value(self) -> float:
        """Giá trị trung bình Q(s, a) theo góc nhìn của nút cha."""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


class _LRUEvalCache:
    """Bộ nhớ đệm LRU có giới hạn kích thước cho kết quả forward Policy–Value."""

    def __init__(self, max_size: int = 8192) -> None:
        self.max_size = max(0, int(max_size))
        self._data: "OrderedDict[Tuple[str, str], Tuple[torch.Tensor, float]]" = OrderedDict()

    def get(self, key: Tuple[str, str]) -> Optional[Tuple[torch.Tensor, float]]:
        if self.max_size <= 0:
            return None
        val = self._data.get(key)
        if val is not None:
            self._data.move_to_end(key)
        return val

    def put(self, key: Tuple[str, str], value: Tuple[torch.Tensor, float]) -> None:
        if self.max_size <= 0:
            return
        if key in self._data:
            self._data.move_to_end(key)
            self._data[key] = value
            return
        self._data[key] = value
        if len(self._data) > self.max_size:
            self._data.popitem(last=False)

    def clear(self) -> None:
        self._data.clear()

    def __len__(self) -> int:
        return len(self._data)


class PolicyValueMCTS:
    """Bộ tìm kiếm Batched MCTS (PUCT + Virtual Loss + FPU + Solver + Tree Reuse)."""

    def __init__(
        self,
        engine: "PolicyValueEngine",
        num_simulations: int = 64,
        c_puct: float = 1.5,
        c_puct_base: float = 19652.0,
        max_children: int = 32,
        dirichlet_alpha: float = 0.3,
        dirichlet_epsilon: float = 0.25,
        batch_size: int = 16,
        virtual_loss: float = 1.0,
        fpu_reduction: float = 0.25,
        reuse_tree: bool = True,
        cache_size: int = 8192,
    ) -> None:
        self.engine = engine
        self.num_simulations = max(1, int(num_simulations))
        self.c_puct = float(c_puct)
        self.c_puct_base = float(c_puct_base)
        self.max_children = max(1, int(max_children))
        self.dirichlet_alpha = float(dirichlet_alpha)
        self.dirichlet_epsilon = float(dirichlet_epsilon)
        self.batch_size = max(1, int(batch_size))
        self.virtual_loss = float(virtual_loss)
        self.fpu_reduction = float(fpu_reduction)
        self.reuse_tree = bool(reuse_tree)

        # Persistent LRU evaluation cache (tái dùng xuyên suốt các nước đi trong ván).
        self._eval_cache = _LRUEvalCache(max_size=cache_size)

        # Trạng thái phục vụ Cross-Move Tree Reuse.
        self._last_root: Optional[_MCTSNode] = None
        self._last_root_board: Optional[chess.Board] = None
        self._last_root_epd: Optional[str] = None
        self._last_chosen_move: Optional[chess.Move] = None

        # Bảo vệ đa luồng cho Background Pondering (nghĩ ngầm lúc chờ người chơi).
        self._tree_lock = threading.RLock()
        self._ponder_stop = threading.Event()
        self._ponder_thread: Optional[threading.Thread] = None

    def stop_pondering(self) -> None:
        """Dừng ngay luồng tính ngầm (nếu đang chạy) và chờ thoát sạch."""
        self._ponder_stop.set()
        thread = self._ponder_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.5)
        self._ponder_thread = None
        self._ponder_stop.clear()

    def start_pondering(
        self,
        board: chess.Board,
        last_move: Optional[chess.Move] = None,
        max_time_sec: float = 6.0,
        max_simulations: int = 1200,
    ) -> None:
        """Mở rộng sẵn cây MCTS ở luồng nền trong lúc đối thủ đang suy nghĩ.

        ``board`` là thế cờ NGAY SAU nước đi của AI (tức đến lượt đối thủ).
        Khi đối thủ đi nước ``m``, :meth:`_try_reuse_subtree` khớp trực tiếp nhánh
        1-ply ``_last_root.children[m]`` và kế thừa toàn bộ lượt mô phỏng đã tích lũy.
        """
        if not self.reuse_tree or max_time_sec <= 0 or board.is_game_over(claim_draw=True):
            return

        self.stop_pondering()
        board_copy = board.copy(stack=True)
        stop_ev = self._ponder_stop

        def _worker() -> None:
            try:
                with self._tree_lock:
                    if stop_ev.is_set():
                        return
                    prev_sims = self.num_simulations
                    self.num_simulations = max(prev_sims, int(max_simulations))
                    try:
                        self.search(
                            board_copy,
                            last_move=last_move,
                            add_noise=False,
                            stop_on_proven_win=False,
                            max_time_sec=max_time_sec,
                            stop_event=stop_ev,
                            _internal_ponder=True,
                        )
                    finally:
                        self.num_simulations = prev_sims
            except Exception:
                pass  # Pondering là phụ trợ, không bao giờ làm crash server.

        self._ponder_thread = threading.Thread(
            target=_worker, name="mcts-ponder", daemon=True
        )
        self._ponder_thread.start()

    def reset_cache(self) -> None:
        """Xoá sạch cây MCTS và bộ nhớ đệm (khi bắt đầu ván mới hoặc đổi model)."""
        self.stop_pondering()
        with self._tree_lock:
            self._eval_cache.clear()
            self._last_root = None
            self._last_root_board = None
            self._last_root_epd = None
            self._last_chosen_move = None

    def _apply_dirichlet_noise(self, root: _MCTSNode) -> None:
        """Thêm nhiễu Dirichlet vào prior tại nút gốc (chuẩn AlphaZero Self-Play).

        Công thức:
            P'(s, a) = (1 - eps) * P(s, a) + eps * eta_a,   eta ~ Dir(alpha)
        """

        n_children = len(root.children)
        if n_children <= 1 or self.dirichlet_epsilon <= 0.0 or self.dirichlet_alpha <= 0.0:
            return

        alpha_vec = torch.full((n_children,), self.dirichlet_alpha, dtype=torch.float32)
        noise = torch.distributions.Dirichlet(alpha_vec).sample().tolist()
        eps = self.dirichlet_epsilon
        for child, eta in zip(root.children.values(), noise):
            child.prior = (1.0 - eps) * child.prior + eps * float(eta)

    def _dynamic_c_puct(self, total_visits: int) -> float:
        """Hệ số khám phá PUCT động chuẩn AlphaZero."""
        return math.log((1.0 + total_visits + self.c_puct_base) / self.c_puct_base) + self.c_puct

    def _select_child(
        self,
        node: _MCTSNode,
        is_root: bool = False,
        disable_fpu: bool = False,
    ) -> Tuple[chess.Move, _MCTSNode]:
        """Bước 1 (Selection): chọn nước con tối đa hoá PUCT (kèm FPU + Virtual Loss)."""

        total_n = node.visit_count + node.in_flight
        sqrt_parent = math.sqrt(max(1, total_n))
        c_puct = self._dynamic_c_puct(total_n)

        # Tính FPU (First Play Urgency) từ giá trị nút cha theo góc nhìn bên đang đi tại `node`.
        parent_player_q = -node.q_value if node.visit_count > 0 else node.raw_value
        if disable_fpu or self.fpu_reduction <= 0.0:
            fpu_value = parent_player_q
        else:
            visited_prior = 0.0
            for child in node.children.values():
                if (child.visit_count + child.in_flight) > 0:
                    visited_prior += child.prior
            fpu_value = parent_player_q - self.fpu_reduction * math.sqrt(max(0.0, visited_prior))
            if fpu_value < -1.0:
                fpu_value = -1.0
            elif fpu_value > 1.0:
                fpu_value = 1.0

        # Kiểm tra xem có nhánh nào chưa thua chắc không để tránh phí mô phỏng vào nước tự sát.
        has_non_losing = any(c.proven != -1 for c in node.children.values())

        best_score = -float("inf")
        best_move: Optional[chess.Move] = None
        best_child: Optional[_MCTSNode] = None

        for move, child in node.children.items():
            # Nếu có nhánh thắng chắc (forced mate) -> ưu tiên tuyệt đối.
            if child.proven == 1:
                return move, child

            n_eff = child.visit_count + child.in_flight
            if n_eff > 0:
                q = (child.value_sum - self.virtual_loss * child.in_flight) / n_eff
            else:
                q = fpu_value

            # Phạt nặng nước đã chứng minh thua chắc nếu vẫn còn nước sống.
            if child.proven == -1 and has_non_losing:
                q = -2.0

            u = c_puct * child.prior * sqrt_parent / (1.0 + n_eff)
            score = q + u
            if score > best_score:
                best_score = score
                best_move = move
                best_child = child

        assert best_move is not None and best_child is not None
        return best_move, best_child

    def _populate_children(
        self,
        node: _MCTSNode,
        board: chess.Board,
        probs: torch.Tensor,
        value: float,
        max_children_override: Optional[int] = None,
    ) -> float:
        """Gán danh sách nút con từ phân phối Policy ``probs`` cho ``node``."""

        node.raw_value = float(value)
        if node.expanded:
            return float(value)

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

        total_legal = len(scored_moves)
        limit = (
            max(1, int(max_children_override))
            if max_children_override is not None
            else self.max_children
        )
        # Giữ top `limit` nước theo Policy prior để cây gọn và sâu hơn.
        if total_legal > limit:
            scored_moves.sort(key=lambda item: item[1], reverse=True)
            scored_moves = scored_moves[:limit]
            node.all_legal_expanded = False
        else:
            node.all_legal_expanded = True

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

    def _check_terminal(
        self,
        node: _MCTSNode,
        board: chess.Board,
        is_root: bool = False,
    ) -> Optional[float]:
        """Kiểm tra trạng thái kết thúc hoặc Mate-in-1 (có cache ngay trên nút)."""

        if node.terminal_value is not None:
            return node.terminal_value

        if board.is_game_over(claim_draw=True):
            if board.is_checkmate():
                node.terminal_value = -1.0
                node.proven = 1  # Nút cha vừa chiếu hết -> cha thắng chắc!
            else:
                node.terminal_value = 0.0
            return node.terminal_value

        if not is_root:
            mate_move = _find_mate_in_one_fast(board)
            if mate_move is not None:
                node.terminal_value = 1.0
                node.proven = -1  # Bên đi tại nút này chiếu bí ngay -> nút cha thua chắc!
                return 1.0

        return None

    def _expand_root(
        self,
        root: _MCTSNode,
        board: chess.Board,
        last_move: Optional[chess.Move],
        max_children_override: Optional[int] = None,
    ) -> float:
        """Mở rộng nút gốc (tận dụng cache nếu có)."""

        term = self._check_terminal(root, board, is_root=True)
        if term is not None:
            return term

        if root.expanded and root.children:
            return root.raw_value

        cache_key = (board.epd(), last_move.uci() if last_move is not None else "")
        cached = self._eval_cache.get(cache_key)
        if cached is None:
            probs, value = self.engine.evaluate(board, last_move=last_move, use_mask=True)
            self._eval_cache.put(cache_key, (probs, value))
        else:
            probs, value = cached

        return self._populate_children(
            root, board, probs, value, max_children_override=max_children_override
        )

    def _update_proven(self, node: _MCTSNode) -> None:
        """Lan truyền chứng minh thắng/thua chính xác (Exact Mate Solver Backup)."""

        if not node.expanded or not node.children:
            return

        # Nếu tồn tại ít nhất 1 nước con làm bên hiện tại thắng chắc (child.proven == 1),
        # thì nước đi của cha dẫn vào `node` là thua chắc (node.proven = -1).
        all_losing = True
        for child in node.children.values():
            if child.proven == 1:
                node.proven = -1
                return
            if child.proven != -1:
                all_losing = False

        # Chỉ kết luận `node` thua chắc (tức cha thắng chắc) khi MỌI nước hợp lệ đã mở đều thua.
        if all_losing and node.all_legal_expanded:
            node.proven = 1

    def _backpropagate(self, path: List[_MCTSNode], leaf_value: float) -> None:
        """Bước 4 (Backpropagation): cập nhật ngược N, W và trạng thái proven từ lá lên gốc."""

        # leaf_value theo góc nhìn bên sắp đi ở nút lá -> đảo dấu thành góc nhìn cha của lá.
        value = -leaf_value
        for idx in range(len(path) - 1, -1, -1):
            node = path[idx]
            node.visit_count += 1
            node.value_sum += value
            if idx < len(path) - 1:
                self._update_proven(node)
            value = -value

    def _try_reuse_subtree(
        self,
        board: chess.Board,
        last_move: Optional[chess.Move],
    ) -> Optional[_MCTSNode]:
        """Thử tái sử dụng nhánh cây từ lượt tìm kiếm trước (0, 1 hoặc 2 ply sau)."""

        if (
            not self.reuse_tree
            or self._last_root is None
            or self._last_root_board is None
            or self._last_root_epd is None
        ):
            return None

        target_epd = board.epd()
        if target_epd == self._last_root_epd:
            return self._last_root

        # Trường hợp 1-ply: đối thủ hoặc chính ta vừa đi `last_move` từ `_last_root`.
        if last_move is not None and last_move in self._last_root.children:
            probe = self._last_root_board.copy(stack=False)
            if probe.is_legal(last_move):
                probe.push(last_move)
                if probe.epd() == target_epd:
                    return self._last_root.children[last_move]

        # Trường hợp 2-ply (phổ biến nhất): AI vừa đi `_last_chosen_move`, đối thủ đáp `last_move`.
        m1 = self._last_chosen_move
        if (
            m1 is not None
            and last_move is not None
            and m1 in self._last_root.children
        ):
            mid_node = self._last_root.children[m1]
            if last_move in mid_node.children:
                probe = self._last_root_board.copy(stack=False)
                if probe.is_legal(m1):
                    probe.push(m1)
                    if probe.is_legal(last_move):
                        probe.push(last_move)
                        if probe.epd() == target_epd:
                            return mid_node.children[last_move]

        return None

    def search(
        self,
        board: chess.Board,
        last_move: Optional[chess.Move] = None,
        add_noise: bool = False,
        stop_on_proven_win: bool = False,
        max_time_sec: Optional[float] = None,
        stop_event: Optional[threading.Event] = None,
        _internal_ponder: bool = False,
    ) -> Tuple[Dict[chess.Move, _MCTSNode], float]:
        """Chạy ``num_simulations`` lượt Batched MCTS từ ``board`` và trả về ``(children, root_eval)``.

        Khi ``add_noise=True`` (dùng trong AlphaZero Self-Play), luôn tạo cây mới và
        trộn nhiễu Dirichlet vào prior tại nút gốc để tăng khám phá.
        """
        if not _internal_ponder:
            self.stop_pondering()

        with self._tree_lock:
            return self._search_locked(
                board,
                last_move=last_move,
                add_noise=add_noise,
                stop_on_proven_win=stop_on_proven_win,
                max_time_sec=max_time_sec,
                stop_event=stop_event,
            )

    def _search_locked(
        self,
        board: chess.Board,
        last_move: Optional[chess.Move] = None,
        add_noise: bool = False,
        stop_on_proven_win: bool = False,
        max_time_sec: Optional[float] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> Tuple[Dict[chess.Move, _MCTSNode], float]:
        reused: Optional[_MCTSNode] = None
        if not add_noise:
            reused = self._try_reuse_subtree(board, last_move)

        root = reused if reused is not None else _MCTSNode(prior=1.0)
        root.proven = 0  # Không dùng trạng thái proven cũ ở tầng gốc nếu tái sử dụng.

        # Chế độ nhanh trên Web (<= 0.25s): thu hẹp top-10 nước tinh hoa theo Policy và
        # dùng batch nhỏ (4) để chạy được nhiều vòng lặp liên tiếp -> đào sâu thêm 2-3 tầng.
        is_fast_mode = (not add_noise) and (max_time_sec is not None) and (max_time_sec <= 0.25)
        fast_max_children = min(self.max_children, 10) if is_fast_mode else None

        # Mở rộng nút gốc trước.
        root_eval = self._expand_root(
            root, board, last_move, max_children_override=fast_max_children
        )
        if not root.children:
            return {}, root_eval

        if add_noise:
            self._apply_dirichlet_noise(root)

        # Nếu có duy nhất 1 nước hợp lệ -> không cần chạy mô phỏng.
        if len(root.children) == 1:
            only_move = next(iter(root.children))
            if root.children[only_move].visit_count == 0:
                root.children[only_move].visit_count = 1
                root.children[only_move].value_sum = root_eval
            self._save_root_state(root, board, only_move)
            return root.children, root_eval

        sims_done = 0
        adaptive_batch = min(self.batch_size, 4) if is_fast_mode else self.batch_size
        effective_batch = min(adaptive_batch, self.num_simulations)
        use_batch_eval = hasattr(self.engine, "evaluate_batch")
        deadline = (time.perf_counter() + max_time_sec) if (max_time_sec is not None and max_time_sec > 0) else None

        while sims_done < self.num_simulations:
            # Dừng tức thì nếu luồng nền nhận tín hiệu dừng (người chơi vừa đi nước mới).
            if stop_event is not None and stop_event.is_set():
                break

            # Giới hạn thời gian suy nghĩ tối đa (Time Budget chuẩn engine cờ vua) sau ít nhất 1 batch.
            if deadline is not None and sims_done > 0 and time.perf_counter() >= deadline:
                break

            # Nếu đã tìm ra nước chiếu bí bắt buộc ở gốc -> dừng sớm ngay (khi cho phép).
            if stop_on_proven_win and any(c.proven == 1 for c in root.children.values()):
                break

            # Dừng sớm toán học (chuẩn Lc0/KataGo): khi nước dẫn đầu chắc chắn không thể bị
            # vượt qua dù toàn bộ lượt mô phỏng còn lại dồn hết cho nước thứ 2 -> không mất chất lượng.
            if stop_on_proven_win and sims_done >= max(64, self.num_simulations // 3):
                remaining = self.num_simulations - sims_done
                top1_v = 0
                top2_v = 0
                for c in root.children.values():
                    v = c.visit_count
                    if v >= top1_v:
                        top2_v = top1_v
                        top1_v = v
                    elif v > top2_v:
                        top2_v = v
                if top1_v > top2_v + remaining:
                    break

            cur_batch = min(effective_batch, self.num_simulations - sims_done)

            # Danh sách các lá cần xử lý trong batch hiện tại:
            # (path, sim_board, cur_last_move, terminal_or_None)
            pending: List[Tuple[List[_MCTSNode], chess.Board, Optional[chess.Move], Optional[float]]] = []
            # Gom các lá chưa có trong LRU cache để gọi evaluate_batch 1 lần duy nhất.
            to_eval_keys: Dict[Tuple[str, str], Tuple[chess.Board, Optional[chess.Move]]] = {}

            for _ in range(cur_batch):
                sim_board = board.copy(stack=True)
                node = root
                path: List[_MCTSNode] = [root]
                cur_last_move = last_move

                # 1) Selection: đi sâu tới lá chưa mở hoặc thế cờ kết thúc.
                while node.expanded and node.children and node.terminal_value is None:
                    move, node = self._select_child(
                        node,
                        is_root=(len(path) == 1),
                        disable_fpu=(add_noise and len(path) == 1),
                    )
                    sim_board.push(move)
                    cur_last_move = move
                    path.append(node)

                # Áp dụng Virtual Loss lên toàn bộ đường đi (trừ gốc) để phân tán batch.
                for p_node in path[1:]:
                    p_node.in_flight += 1

                term = self._check_terminal(node, sim_board, is_root=(len(path) == 1))
                pending.append((path, sim_board, cur_last_move, term))

                if term is None:
                    cache_key = (
                        sim_board.epd(),
                        cur_last_move.uci() if cur_last_move is not None else "",
                    )
                    if self._eval_cache.get(cache_key) is None and cache_key not in to_eval_keys:
                        to_eval_keys[cache_key] = (sim_board, cur_last_move)

            # 2) Batched Neural Network Evaluation cho mọi lá mới chưa có trong cache.
            if to_eval_keys:
                keys_list = list(to_eval_keys.keys())
                boards_list = [to_eval_keys[k][0] for k in keys_list]
                lms_list = [to_eval_keys[k][1] for k in keys_list]

                if use_batch_eval and len(boards_list) > 1:
                    batch_results = self.engine.evaluate_batch(
                        boards_list, last_moves=lms_list, use_mask=True
                    )
                else:
                    batch_results = [
                        self.engine.evaluate(b, last_move=lm, use_mask=True)
                        for b, lm in zip(boards_list, lms_list)
                    ]

                for k, res in zip(keys_list, batch_results):
                    self._eval_cache.put(k, res)

            # 3 & 4) Gỡ Virtual Loss, mở rộng lá mới và Backpropagation.
            for path, sim_board, cur_last_move, term in pending:
                for p_node in path[1:]:
                    p_node.in_flight -= 1

                leaf = path[-1]
                if term is not None:
                    leaf_value = term
                else:
                    cache_key = (
                        sim_board.epd(),
                        cur_last_move.uci() if cur_last_move is not None else "",
                    )
                    cached = self._eval_cache.get(cache_key)
                    if cached is None:
                        probs, value = self.engine.evaluate(
                            sim_board, last_move=cur_last_move, use_mask=True
                        )
                        self._eval_cache.put(cache_key, (probs, value))
                    else:
                        probs, value = cached
                    leaf_value = self._populate_children(
                        leaf, sim_board, probs, value, max_children_override=fast_max_children
                    )

                self._backpropagate(path, leaf_value)

            sims_done += cur_batch

        if not add_noise:
            self._save_root_state(root, board, None)

        return root.children, root_eval

    def _save_root_state(
        self,
        root: _MCTSNode,
        board: chess.Board,
        chosen_move: Optional[chess.Move],
    ) -> None:
        if not self.reuse_tree:
            return
        self._last_root = root
        self._last_root_board = board.copy(stack=False)
        self._last_root_epd = board.epd()
        self._last_chosen_move = chosen_move

    def _pick_best_greedy(
        self,
        moves: List[chess.Move],
        nodes: List[_MCTSNode],
        root_eval: float,
        opening_variety: bool = False,
    ) -> Tuple[chess.Move, float]:
        """Chọn nước tốt nhất khi ``temperature <= 0`` (ưu tiên proven win, né proven loss).

        Khi ``opening_variety=True`` (chỉ bật trong 6 nước khai cuộc đầu khi đấu với người):
        nếu có nhiều nước khai cuộc mạnh ngang ngửa nước #1 (Q chênh lệch <= 0.03 và lượt
        thăm >= 35% nước #1), chọn ngẫu nhiên có trọng số trong nhóm nước tinh hoa đó để
        đa dạng khai cuộc mà không giảm sức mạnh.
        """

        # 1) Nếu có nước chiếu bí bắt buộc (proven == 1) -> chọn ngay!
        proven_wins = [i for i, n in enumerate(nodes) if n.proven == 1]
        if proven_wins:
            best_idx = max(
                proven_wins,
                key=lambda i: (nodes[i].visit_count, nodes[i].q_value, nodes[i].prior),
            )
            return moves[best_idx], 1.0

        # 2) Loại bỏ các nước đã chứng minh thua chắc (proven == -1) nếu còn nước an toàn.
        safe_indices = [i for i, n in enumerate(nodes) if n.proven != -1]
        pool = safe_indices if safe_indices else list(range(len(moves)))

        best_idx = max(
            pool,
            key=lambda i: (nodes[i].visit_count, nodes[i].q_value, nodes[i].prior),
        )

        # 3) Đa dạng khai cuộc có kiểm soát (chỉ chọn giữa các nước mạnh ngang nước #1).
        if opening_variety and nodes[best_idx].visit_count >= 4:
            best_v = nodes[best_idx].visit_count
            best_q = nodes[best_idx].q_value
            elite = [
                i
                for i in pool
                if nodes[i].visit_count >= max(2, int(0.35 * best_v))
                and nodes[i].q_value >= best_q - 0.03
            ]
            if len(elite) > 1:
                weights = torch.tensor(
                    [float(nodes[i].visit_count) for i in elite], dtype=torch.float32
                )
                pick = elite[int(torch.multinomial(weights / weights.sum(), num_samples=1).item())]
                chosen_node = nodes[pick]
                return moves[pick], float(chosen_node.q_value)

        chosen_node = nodes[best_idx]
        val = chosen_node.q_value if chosen_node.visit_count > 0 else root_eval
        return moves[best_idx], float(val)

    def search_for_self_play(
        self,
        board: chess.Board,
        last_move: Optional[chess.Move] = None,
        temperature: float = 1.0,
        add_noise: bool = True,
    ) -> Tuple[chess.Move, Dict[int, float], float]:
        """Chạy MCTS phục vụ AlphaZero Self-Play.

        Trả về bộ ba ``(chosen_move, policy_target, root_value)``:
            - ``chosen_move``   : nước đi được chọn theo ``temperature``.
            - ``policy_target`` : phân phối mục tiêu dạng thưa ``{move_index: pi_a}`` tính từ
              tỷ lệ lượt thăm ``N(s, a) / Σ_b N(s, b)`` tại nút gốc (chuẩn AlphaZero).
            - ``root_value``    : ước lượng giá trị tại nút gốc từ MCTS.
        """

        # Nếu có nước chiếu hết ngay 1 nước -> gán xác suất 1.0 cho nước đó.
        mate_move = _find_mate_in_one_fast(board)
        if mate_move is not None:
            return mate_move, {move_to_index(mate_move): 1.0}, 1.0

        children, root_eval = self.search(
            board, last_move=last_move, add_noise=add_noise, stop_on_proven_win=False
        )
        if not children:
            raise ValueError("No legal moves available.")

        moves = list(children.keys())
        nodes = [children[m] for m in moves]
        visit_counts = [max(0, n.visit_count) for n in nodes]
        total_visits = sum(visit_counts)

        # Phân phối mục tiêu π_MCTS(a|s) = N(s, a) / Σ N(s, b) (lưu dạng sparse dict).
        policy_target: Dict[int, float] = {}
        if total_visits > 0:
            for move, count in zip(moves, visit_counts):
                if count > 0:
                    idx = move_to_index(move)
                    policy_target[idx] = policy_target.get(idx, 0.0) + (count / total_visits)
        else:
            prior_sum = sum(n.prior for n in nodes) or 1.0
            for move, n in zip(moves, nodes):
                idx = move_to_index(move)
                policy_target[idx] = policy_target.get(idx, 0.0) + (n.prior / prior_sum)

        # Chọn nước đi thực tế theo temperature.
        if temperature <= 0:
            chosen_move, val = self._pick_best_greedy(moves, nodes, root_eval)
            return chosen_move, policy_target, val

        visits = torch.tensor(visit_counts, dtype=torch.float32)
        if float(visits.sum().item()) <= 0:
            best_idx = max(range(len(moves)), key=lambda i: nodes[i].prior)
            return moves[best_idx], policy_target, float(root_eval)

        inv_temp = 1.0 / max(temperature, 1e-4)
        log_visits = torch.where(
            visits > 0,
            torch.log(visits.clamp_min(1e-8)) * inv_temp,
            torch.tensor(-1e9, dtype=torch.float32),
        )
        probs = torch.softmax(log_visits, dim=0)
        chosen_idx = int(torch.multinomial(probs, num_samples=1).item())
        chosen_node = nodes[chosen_idx]
        val = chosen_node.q_value if chosen_node.visit_count > 0 else root_eval
        return moves[chosen_idx], policy_target, float(val)

    def select_move_with_value(
        self,
        board: chess.Board,
        last_move: Optional[chess.Move] = None,
        temperature: float = 0.0,
        max_time_sec: Optional[float] = None,
    ) -> Tuple[chess.Move, float]:
        """Chọn một nước đi bằng Batched MCTS và trả về ``(move, estimated_value)``."""

        # Kiểm tra nhanh chiếu hết 1 nước (kết thúc tức thì theo luật cờ).
        mate_move = _find_mate_in_one_fast(board)
        if mate_move is not None:
            self._last_chosen_move = mate_move
            return mate_move, 1.0

        children, root_eval = self.search(
            board,
            last_move=last_move,
            add_noise=False,
            stop_on_proven_win=(temperature <= 0),
            max_time_sec=max_time_sec,
        )
        if not children:
            raise ValueError("No legal moves available.")

        moves = list(children.keys())
        nodes = [children[m] for m in moves]

        if temperature <= 0:
            # Bật đa dạng khai cuộc tinh hoa trong 6 nước đầu (<= fullmove 6); trung/tàn cuộc 100% greedy.
            use_opening_variety = board.fullmove_number <= 6
            chosen_move, val = self._pick_best_greedy(
                moves, nodes, root_eval, opening_variety=use_opening_variety
            )
            self._last_chosen_move = chosen_move
            return chosen_move, val

        # Lấy mẫu theo phân phối lượt thăm N(s, a) ** (1 / temperature) kiểu AlphaZero.
        visits = torch.tensor(
            [max(0, n.visit_count) for n in nodes], dtype=torch.float32
        )
        if float(visits.sum().item()) <= 0:
            best_idx = max(range(len(moves)), key=lambda i: nodes[i].prior)
            self._last_chosen_move = moves[best_idx]
            return moves[best_idx], float(root_eval)

        inv_temp = 1.0 / max(temperature, 1e-4)
        log_visits = torch.where(
            visits > 0,
            torch.log(visits.clamp_min(1e-8)) * inv_temp,
            torch.tensor(-1e9, dtype=torch.float32),
        )
        probs = torch.softmax(log_visits, dim=0)
        chosen_idx = int(torch.multinomial(probs, num_samples=1).item())
        chosen_node = nodes[chosen_idx]
        val = chosen_node.q_value if chosen_node.visit_count > 0 else root_eval
        self._last_chosen_move = moves[chosen_idx]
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
