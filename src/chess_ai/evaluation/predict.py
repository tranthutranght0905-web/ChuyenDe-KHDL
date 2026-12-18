"""Biến mạng đã huấn luyện thành công cụ chọn nước đi.

================================================================================
HAI ĐIỂM VÀO CHÍNH
================================================================================
1. :func:`predict_top_moves` — xem top-k nước đi + value của một thế cờ.
   Dùng trong ``scripts/predict.py`` và API ``POST /api/analyze``.

2. :class:`PolicyValueEngine` — công cụ chọn MỘT nước để chơi.
   Dùng trong ``scripts/play.py`` và API ``POST /api/move``.

--------------------------------------------------------------------------------
LUỒNG SUY LUẬN (INFERENCE)
--------------------------------------------------------------------------------
    FEN / chess.Board
          │  board_to_tensor(board, last_move)
          ▼
    tensor (1, 15, 8, 8)
          │  model(state)
          ▼
    policy_logits (1, 4096)  +  value (1, 1)
          │
          │  legal_moves_mask(board)  -> mask (1, 4096)
          │  masked_softmax(logits, mask)
          ▼
    probs (1, 4096) — nước sai luật có xác suất = 0
          │
          ├── topk -> [(move, prob), ...] + value        (predict_top_moves)
          └── argmax / sampling -> 1 nước đi             (PolicyValueEngine)

--------------------------------------------------------------------------------
CÔNG THỨC CHỌN NƯỚC THEO TEMPERATURE
--------------------------------------------------------------------------------
- temperature <= 0 (mặc định): chọn nước có xác suất cao nhất (greedy/argmax).
- temperature  > 0: lấy mẫu theo trọng số

      adjusted_i = probs_i ** (1 / temperature)
      P(i)       = adjusted_i / Σ_j adjusted_j

  temperature nhỏ (0.1)  -> gần greedy, ít ngẫu nhiên.
  temperature lớn (1.0+) -> khám phá nhiều nước ít xác suất hơn.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple

import chess
import numpy as np
import torch

from ..config import Config, from_dict
from ..data.encoding import (
    board_to_tensor,
    decode_top_moves,
    legal_moves_mask,
    masked_softmax,
)
from ..models import build_model

_LOG = logging.getLogger("chess_ai.predict")


def _build_onnx_session(
    model: torch.nn.Module,
    checkpoint_path: Optional[str | Path],
) -> Optional[object]:
    """Xuất (nếu cần) và nạp ``onnxruntime.InferenceSession`` để tăng tốc CPU 3–4×.

    Trả về ``None`` nếu thiếu ``onnxruntime`` hoặc có lỗi khi xuất, khi đó
    :class:`PolicyValueEngine` tự động chạy bằng PyTorch bình thường.
    """
    if checkpoint_path is None:
        return None
    try:
        import onnxruntime as ort
    except ImportError:
        return None

    ckpt = Path(checkpoint_path)
    if not ckpt.exists():
        return None

    onnx_path = ckpt.with_suffix(".onnx")
    need_export = (not onnx_path.exists()) or (
        onnx_path.stat().st_mtime < ckpt.stat().st_mtime
    )

    if need_export:
        try:
            in_ch = getattr(model, "in_channels", 15)
            dummy = torch.zeros((1, in_ch, 8, 8), dtype=torch.float32)
            export_kwargs = dict(
                input_names=["state"],
                output_names=["policy_logits", "value"],
                dynamic_axes={
                    "state": {0: "batch"},
                    "policy_logits": {0: "batch"},
                    "value": {0: "batch"},
                },
                opset_version=17,
                do_constant_folding=True,
            )
            try:
                torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **export_kwargs)
            except TypeError:
                torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)
            _LOG.info("Exported ONNX CPU cache: %s", onnx_path.name)
        except Exception as exc:
            _LOG.warning("ONNX export skipped (%s); falling back to PyTorch.", exc)
            return None

    try:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        cpu_count = os.cpu_count() or 4
        opts.intra_op_num_threads = max(1, min(cpu_count, 8))
        opts.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        _LOG.info("ONNX Runtime CPU accelerator enabled for %s", ckpt.name)
        return session
    except Exception as exc:
        _LOG.warning("ONNX Runtime init failed (%s); falling back to PyTorch.", exc)
        return None


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: Optional[torch.device] = None,
) -> Tuple[torch.nn.Module, Config, dict]:
    """Dựng lại model từ checkpoint do Trainer tạo ra.

    Các bước:
        1. Đọc file .pt (map_location=device để không cần GPU khi nạp trên CPU).
        2. Lấy ``config`` đã lưu -> dựng lại đúng kiến trúc.
        3. Nạp trọng số ``model_state_dict``.
        4. Chuyển sang eval mode.

    Trả về ``(model, config, raw_checkpoint)``.
    """

    device = device or torch.device("cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Checkpoint cũ có thể thiếu config -> dùng Config mặc định.
    raw_config = checkpoint.get("config")
    cfg = from_dict(raw_config) if raw_config else Config()

    # Dựng mạng đúng kích thước rồi nạp trọng số.
    model = build_model(cfg.model)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, cfg, checkpoint


def _as_board(board: "chess.Board | str") -> chess.Board:
    """Chấp nhận cả FEN (str) lẫn chess.Board, luôn trả về chess.Board."""

    return chess.Board(board) if isinstance(board, str) else board


@torch.no_grad()
def predict_top_moves(
    model: torch.nn.Module,
    board: "chess.Board | str",
    top_k: int = 3,
    device: Optional[torch.device] = None,
    last_move: Optional[chess.Move] = None,
    use_mask: bool = True,
) -> Tuple[List[Tuple[chess.Move, float]], float]:
    """Trả về ``([(move, prob), ...], value)`` cho thế cờ đã cho.

    Tham số:
        model:    mạng Policy–Value đã huấn luyện.
        board:    thế cờ (FEN hoặc chess.Board).
        top_k:    số nước đi muốn lấy.
        device:   thiết bị chạy (mặc định theo trọng số của model).
        last_move: nước đi trước đó (tô kênh 13/14), có thể None.
        use_mask: True = loại nước sai luật (gần như luôn nên bật).

    Trả về:
        moves: danh sách (chess.Move, xác suất) theo thứ tự giảm dần.
        value: đánh giá thế cờ trong [-1, 1] theo bên đang đi.
    """

    board = _as_board(board)
    # Lấy device từ chính tham số model nếu không được chỉ định.
    device = device or next(model.parameters()).device
    model.eval()

    # Thêm chiều batch: (15,8,8) -> (1,15,8,8).
    state = board_to_tensor(board, last_move).unsqueeze(0).to(device)

    # Forward: logits thô + value.
    logits, value = model(state)

    if use_mask:
        # mask (4096,) -> (1,4096) để broadcast với logits (1,4096).
        mask = legal_moves_mask(board, device=logits.device).unsqueeze(0)
        probs = masked_softmax(logits, mask, dim=1)
    else:
        # Không mask: có thể có xác suất rơi vào nước sai luật.
        probs = torch.softmax(logits, dim=1)

    # Lấy top-k theo xác suất.
    top_k = min(top_k, probs.size(1))
    top_probs, top_indices = torch.topk(probs, k=top_k, dim=1)

    # Giải mã index -> nước đi; bỏ nước không hợp lệ nếu có.
    moves = decode_top_moves(
        board, top_indices[0].tolist(), top_probs[0].tolist(), top_k=top_k
    )
    return moves, float(value.view(-1)[0].item())


class PolicyValueEngine:
    """Bộ chọn nước đi tối giản bọc quanh mạng Policy–Value.

    Khác ``predict_top_moves``: lớp này giữ model/device cố định và cung cấp
    :meth:`select_move` để chơi (greedy hoặc sampling).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: Optional[torch.device] = None,
        checkpoint_path: Optional[str | Path] = None,
        use_onnx: bool = True,
    ):
        self.model = model
        self.device = device or next(model.parameters()).device
        # Đưa model lên đúng device và tắt BatchNorm/Dropout động.
        self.model.to(self.device).eval()
        # Tăng tốc suy luận CPU 3–4× bằng ONNX Runtime nếu có sẵn checkpoint .pt trên CPU.
        self._ort_session = (
            _build_onnx_session(self.model, checkpoint_path)
            if (use_onnx and self.device.type == "cpu" and checkpoint_path is not None)
            else None
        )
        self.backend_name: str = "onnxruntime" if self._ort_session is not None else "pytorch"
        # Giữ bộ MCTS bền vững để tái sử dụng cây tìm kiếm (Tree Reuse) và LRU cache qua các nước đi.
        self._mcts_cache = None

    def _forward_logits_values(self, states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Chạy forward qua ONNX Runtime (CPU) nếu đã kích hoạt, ngược lại chạy PyTorch."""
        if self._ort_session is not None:
            arr = np.ascontiguousarray(states.numpy(), dtype=np.float32)
            ort_logits, ort_values = self._ort_session.run(None, {"state": arr})
            return torch.from_numpy(ort_logits), torch.from_numpy(ort_values)
        return self.model(states.to(self.device))

    def stop_pondering(self) -> None:
        """Dừng ngay luồng tính ngầm (Background Pondering) nếu đang chạy."""
        if self._mcts_cache is not None and hasattr(self._mcts_cache, "stop_pondering"):
            self._mcts_cache.stop_pondering()

    def start_pondering(
        self,
        board: chess.Board,
        last_move: Optional[chess.Move] = None,
        max_time_sec: float = 6.0,
        max_simulations: int = 1200,
    ) -> None:
        """Mở rộng trước cây MCTS ở chế độ nền trong lúc chờ người chơi suy nghĩ."""
        if self._mcts_cache is not None and hasattr(self._mcts_cache, "start_pondering"):
            self._mcts_cache.start_pondering(
                board,
                last_move=last_move,
                max_time_sec=max_time_sec,
                max_simulations=max_simulations,
            )

    @torch.no_grad()
    def evaluate(
        self,
        board: chess.Board,
        last_move: Optional[chess.Move] = None,
        use_mask: bool = True,
    ) -> Tuple[torch.Tensor, float]:
        """Trả về ``(probabilities (4096,), value)`` cho ``board``.

        Xác suất nằm trên CPU để dễ xử lý tiếp (argmax, multinomial).
        """

        state = board_to_tensor(board, last_move).unsqueeze(0)
        logits, value = self._forward_logits_values(state)

        if use_mask:
            mask = legal_moves_mask(board, device=logits.device).unsqueeze(0)
            probs = masked_softmax(logits, mask, dim=1)
        else:
            probs = torch.softmax(logits, dim=1)

        return probs[0].cpu(), float(value.view(-1)[0].item())

    @torch.no_grad()
    def evaluate_batch(
        self,
        boards: List[chess.Board],
        last_moves: Optional[List[Optional[chess.Move]]] = None,
        use_mask: bool = True,
    ) -> List[Tuple[torch.Tensor, float]]:
        """Đánh giá đồng thời nhiều thế cờ trong MỘT lượt forward GPU/CPU (Batched MCTS).

        Trả về danh sách ``[(probabilities (4096,) trên CPU, value), ...]`` cùng thứ tự
        với ``boards``.
        """

        if not boards:
            return []
        if len(boards) == 1:
            lm = last_moves[0] if last_moves is not None else None
            return [self.evaluate(boards[0], last_move=lm, use_mask=use_mask)]

        if last_moves is None:
            last_moves = [None] * len(boards)

        states = torch.stack(
            [board_to_tensor(b, lm) for b, lm in zip(boards, last_moves)], dim=0
        )

        logits, values = self._forward_logits_values(states)

        if use_mask:
            masks = torch.stack(
                [legal_moves_mask(b, device=logits.device) for b in boards], dim=0
            )
            probs = masked_softmax(logits, masks, dim=1)
        else:
            probs = torch.softmax(logits, dim=1)

        probs_cpu = probs.cpu()
        vals_list = values.view(-1).tolist()
        return [(probs_cpu[i], float(vals_list[i])) for i in range(len(boards))]

    def select_move(
        self,
        board: chess.Board,
        last_move: Optional[chess.Move] = None,
        temperature: float = 0.0,
        use_mask: bool = True,
        lookahead: int = 0,
        top_k: int = 10,
        mcts_simulations: int = 0,
        c_puct: float = 1.5,
    ) -> chess.Move:
        """Chọn một nước đi (bọc quanh :meth:`select_move_with_value`).

        - ``mcts_simulations > 0``: MCTS (PUCT) thuần Policy–Value (kiểu AlphaZero).
        - ``lookahead >= 1``: Smart Lookahead 1-ply (Policy + Value sau 1 nước).
        - Mặc định (``0``): chỉ dùng phân phối Policy ở thế cờ hiện tại.
        """

        move, _ = self.select_move_with_value(
            board,
            last_move=last_move,
            temperature=temperature,
            use_mask=use_mask,
            lookahead=lookahead,
            top_k=top_k,
            mcts_simulations=mcts_simulations,
            c_puct=c_puct,
        )
        return move

    @torch.no_grad()
    def select_move_with_value(
        self,
        board: chess.Board,
        last_move: Optional[chess.Move] = None,
        temperature: float = 0.0,
        use_mask: bool = True,
        lookahead: int = 0,
        top_k: int = 10,
        mcts_simulations: int = 0,
        c_puct: float = 1.5,
        max_time_sec: Optional[float] = None,
    ) -> Tuple[chess.Move, float]:
        """Chọn một nước đi VÀ trả về ``value`` ước lượng của thế cờ hiện tại."""

        if mcts_simulations > 0:
            from .mcts import PolicyValueMCTS

            mcts = self._mcts_cache
            if mcts is None or mcts.c_puct != float(c_puct):
                mcts = PolicyValueMCTS(
                    self, num_simulations=mcts_simulations, c_puct=c_puct
                )
                self._mcts_cache = mcts
            else:
                mcts.num_simulations = max(1, int(mcts_simulations))

            return mcts.select_move_with_value(
                board,
                last_move=last_move,
                temperature=temperature,
                max_time_sec=max_time_sec,
            )

        probs, root_value = self.evaluate(board, last_move=last_move, use_mask=use_mask)

        if lookahead <= 0:
            if temperature <= 0:
                index = int(torch.argmax(probs).item())
                return _index_to_legal_move(board, index), root_value

            adjusted = probs.pow(1.0 / max(temperature, 1e-6))
            total = float(adjusted.sum().item())
            if total <= 0:
                index = int(torch.argmax(probs).item())
                return _index_to_legal_move(board, index), root_value
            adjusted = adjusted / total
            index = int(torch.multinomial(adjusted, num_samples=1).item())
            return _index_to_legal_move(board, index), root_value

        # --- Smart Lookahead 1-ply -------------------------------------------
        # 1) Ưu tiên tuyệt đối nước chiếu hết ngay (Mate-in-1).
        mate_move = _find_mate_in_one(board)
        if mate_move is not None:
            return mate_move, 1.0

        # 2) Lấy top-k nước ứng viên hợp lệ theo xác suất Policy.
        k = min(max(1, top_k), probs.size(0))
        top_probs, top_indices = torch.topk(probs, k=k)
        candidates = decode_top_moves(board, top_indices.tolist(), top_probs.tolist(), top_k=k)
        if not candidates:
            index = int(torch.argmax(probs).item())
            return _index_to_legal_move(board, index), root_value
        if len(candidates) == 1:
            return candidates[0][0], root_value

        # 3) Đẩy thử từng ứng viên để đánh giá thế cờ kế tiếp bằng Value head (batch 1 lần).
        work = board.copy(stack=True)
        our_values: List[Optional[float]] = [None] * len(candidates)
        is_blunder: List[bool] = [False] * len(candidates)
        eval_indices: List[int] = []
        eval_tensors: List[torch.Tensor] = []

        for idx, (cand, _) in enumerate(candidates):
            work.push(cand)
            if work.is_game_over(claim_draw=True):
                # Mate-in-1 đã xử lý ở bước 1 -> đây là thế hoà.
                our_values[idx] = 0.0
            elif _find_mate_in_one(work) is not None:
                # Tránh nước cho đối phương chiếu hết ngay ở nước trả đũa.
                is_blunder[idx] = True
                our_values[idx] = -1.0
            else:
                eval_indices.append(idx)
                eval_tensors.append(board_to_tensor(work, last_move=cand))
            work.pop()

        if eval_tensors:
            batch = torch.stack(eval_tensors).to(self.device)
            _, next_vals = self.model(batch)
            # next_vals theo góc nhìn đối phương -> đảo dấu sang góc nhìn bên ta.
            for idx, v in zip(eval_indices, next_vals.view(-1).tolist()):
                our_values[idx] = -float(v)

        # 4) Gộp điểm Policy + Value; chỉ xét nước tự sát nếu mọi ứng viên đều tự sát.
        safe_indices = [i for i, b in enumerate(is_blunder) if not b]
        pool = safe_indices if safe_indices else list(range(len(candidates)))

        prob_sum = sum(candidates[i][1] for i in pool) or 1.0
        scores = torch.tensor(
            [
                0.55 * (((our_values[i] if our_values[i] is not None else 0.0) + 1.0) * 0.5)
                + 0.45 * (candidates[i][1] / prob_sum)
                for i in pool
            ],
            dtype=torch.float32,
        )

        if temperature <= 0:
            best_pos = int(torch.argmax(scores).item())
            return candidates[pool[best_pos]][0], root_value

        # Sampling có nhiệt độ trên điểm tổng hợp (giữ đa dạng nhưng tránh nước lỗi).
        weights = torch.softmax(scores / max(temperature * 0.35, 1e-4), dim=0)
        chosen_pos = int(torch.multinomial(weights, num_samples=1).item())
        return candidates[pool[chosen_pos]][0], root_value


def _find_mate_in_one(board: chess.Board) -> Optional[chess.Move]:
    """Trả về nước chiếu hết ngay trong 1 nước nếu tồn tại, ngược lại None."""

    for move in board.legal_moves:
        board.push(move)
        is_mate = board.is_checkmate()
        board.pop()
        if is_mate:
            return move
    return None


def _index_to_legal_move(board: chess.Board, index: int) -> chess.Move:
    """Giải mã ``index`` thành nước hợp lệ; nếu không, chọn nước gần nhất.

    "Gần nhất" ở đây là nước hợp lệ có index chênh lệch nhỏ nhất so với dự đoán.
    """

    from ..data.encoding import index_to_move

    move = index_to_move(index, board)
    if board.is_legal(move):
        return move

    # Fallback: chọn nước hợp lệ có index gần nhất với dự đoán.
    legal = list(board.legal_moves)
    if not legal:  # pragma: no cover - chỉ xảy ra khi ván đã kết thúc
        raise ValueError("No legal moves available.")
    from ..data.encoding import move_to_index

    return min(legal, key=lambda m: abs(move_to_index(m) - index))
