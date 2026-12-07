"""Smoke test cho backend FastAPI.

Các test này không cần model đã train:
    - endpoint health / dataset / checkpoints / model / history phải trả
      đúng kiểu dữ liệu cơ bản;
    - /api/analyze phải hoạt động nếu có model, hoặc trả 409 nếu chưa nạp;
    - FEN sai phải bị từ chối với 400 (hoặc 409 nếu chưa có model).
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from chess_ai.api.app import create_app

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def _client() -> TestClient:
    """Tạo app mới cho mỗi test (ModelService/TrainingManager độc lập)."""
    return TestClient(create_app())


def test_health_and_static_metadata():
    """Các endpoint "metadata" phải trả đúng kiểu, bất kể có model hay không."""
    client = _client()
    assert client.get("/api/health").json() == {"status": "ok"}

    dataset = client.get("/api/dataset").json()
    assert "pgn_path" in dataset and isinstance(dataset["exists"], bool)

    assert isinstance(client.get("/api/checkpoints").json(), list)
    assert isinstance(client.get("/api/model").json()["loaded"], bool)
    assert isinstance(client.get("/api/history").json(), list)


def test_analyze_endpoint():
    """Phân tích thế ban đầu: nếu có model thì kiểm tra cấu trúc kết quả.

    Trường hợp chưa train xong, backend trả 409 — đó cũng là hành vi hợp lệ,
    nên test dừng sớm thay vì fail.
    """
    client = _client()
    res = client.post("/api/analyze", json={"fen": START_FEN, "top_k": 3})

    # Nếu chưa có checkpoint, API trả 409 — chấp nhận được.
    if res.status_code == 409:
        return

    assert res.status_code == 200
    body = res.json()
    assert body["turn"] in ("white", "black")
    # Value luôn trong [-1, 1].
    assert -1.0 <= body["value"] <= 1.0
    # Có ít nhất 1 nước và không vượt quá top_k yêu cầu.
    assert 0 < len(body["moves"]) <= 3
    for move in body["moves"]:
        # Xác suất là phân phối đã chuẩn hoá trên các nước hợp lệ.
        assert 0.0 <= move["prob"] <= 1.0
        assert len(move["uci"]) >= 4


def test_analyze_rejects_bad_fen():
    """FEN rác phải bị từ chối: 400 nếu có model, 409 nếu chưa nạp model."""
    client = _client()
    res = client.post("/api/analyze", json={"fen": "not-a-fen", "top_k": 3})
    assert res.status_code in (400, 409)


def test_games_history_crud(tmp_path):
    """Lưu, liệt kê, xoá từng ván và xoá tất cả lịch sử ván đấu."""
    client = TestClient(create_app(games_history_path=tmp_path / "games.json"))

    assert client.get("/api/games").json() == []

    payload = {
        "player_color": "white",
        "result": "win",
        "termination": "Checkmate — White wins",
        "moves": ["e4", "e5", "Qh5", "Nc6", "Bc4", "Nf6", "Qxf7#"],
        "pgn": "1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7#",
        "final_fen": START_FEN,
        "checkpoint": "best.pt",
        "temperature": 0.15,
    }
    created = client.post("/api/games", json=payload)
    assert created.status_code == 201
    rec = created.json()
    assert rec["id"]
    assert rec["plies"] == 7
    assert rec["result"] == "win"

    listed = client.get("/api/games").json()
    assert len(listed) == 1
    assert listed[0]["id"] == rec["id"]

    deleted = client.delete(f"/api/games/{rec['id']}")
    assert deleted.status_code == 200
    assert client.get("/api/games").json() == []
    assert client.delete(f"/api/games/{rec['id']}").status_code == 404

    client.post("/api/games", json=payload)
    cleared = client.delete("/api/games")
    assert cleared.status_code == 200
    assert cleared.json()["deleted_count"] == 1
    assert client.get("/api/games").json() == []


def test_move_endpoint_with_last_move_and_lookahead():
    """POST /api/move hỗ trợ last_move (kênh 13-14) và lookahead=1 (giải Mate-in-1)."""
    client = _client()
    mate_fen = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"
    res = client.post(
        "/api/move",
        json={"fen": mate_fen, "temperature": 0.0, "last_move": "g7g6", "lookahead": 1},
    )
    if res.status_code == 409:
        return
    assert res.status_code == 200
    body = res.json()
    assert body["uci"] == "d1d8"
    assert body["san"] == "Rd8#"
    assert body["value"] == 1.0


def test_move_endpoint_with_mcts_simulations():
    """POST /api/move hỗ trợ mcts_simulations > 0 (MCTS PUCT thuần Policy-Value)."""
    client = _client()
    res = client.post(
        "/api/move",
        json={"fen": START_FEN, "temperature": 0.0, "mcts_simulations": 16},
    )
    if res.status_code == 409:
        return
    assert res.status_code == 200
    body = res.json()
    assert len(body["uci"]) >= 4
    assert -1.0 <= body["value"] <= 1.0


def test_learn_from_winning_games_endpoint(tmp_path):
    """POST /api/games/learn chỉ học các nước đi của bên thắng (bỏ qua ván hoà)."""
    client = TestClient(create_app(games_history_path=tmp_path / "games.json"))
    # Lưu 1 ván thắng (Trắng thắng sau 7 ply -> Trắng có 4 nước thắng) và 1 ván hoà (bị bỏ qua).
    client.post(
        "/api/games",
        json={
            "player_color": "white",
            "result": "win",
            "termination": "Checkmate — White wins",
            "moves": ["e4", "e5", "Qh5", "Nc6", "Bc4", "Nf6", "Qxf7#"],
            "pgn": "1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7#",
            "final_fen": START_FEN,
            "checkpoint": "best.pt",
            "temperature": 0.0,
        },
    )
    client.post(
        "/api/games",
        json={
            "player_color": "white",
            "result": "loss",
            "termination": "Checkmate — Black wins",
            "moves": ["f3", "e5", "g4", "Qh4#"],
            "pgn": "",
            "final_fen": START_FEN,
            "checkpoint": "best.pt",
            "temperature": 0.0,
        },
    )
    client.post(
        "/api/games",
        json={
            "player_color": "white",
            "result": "draw",
            "termination": "Draw — threefold repetition",
            "moves": ["Nf3", "Nf6", "Ng1", "Ng8"],
            "pgn": "",
            "final_fen": START_FEN,
            "checkpoint": "best.pt",
            "temperature": 0.0,
        },
    )
    res = client.post("/api/games/learn", json={"epochs": 1, "lr": 5e-5})
    if res.status_code == 409:
        return
    assert res.status_code == 200
    body = res.json()
    assert body["games_used"] == 1
    assert body["winning_moves"] == 4
    assert body["checkpoint"] == "history_finetuned.pt"
