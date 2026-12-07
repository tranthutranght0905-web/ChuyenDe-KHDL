// Trang "Play": người dùng đấu với model.
//
// ============================================================================
// LUỒNG CHƠI MỘT NƯỚC
// ============================================================================
//   Người chơi kéo quân trên bàn cờ
//        │ handleDrop(from, to)
//        │ tryMove() của chess.js kiểm tra luật
//        ▼
//   gameRef.current được cập nhật (thêm nước của người chơi)
//        │ sync() -> setFen(...)  (React re-render)
//        ▼
//   useEffect phát hiện đã đến lượt AI
//        │ POST /api/move { fen, temperature }
//        ▼
//   Backend: mask nước hợp lệ + chọn greedy/sampling
//        │ trả { uci, san, value }
//        ▼
//   applyUci() thêm nước AI vào bàn cờ client
//   setEvalState({ value, turn: aiColor })  -> cập nhật thanh đánh giá
//
// Lưu ý: `value` backend trả về là đánh giá thế cờ TRƯỚC khi AI đi,
// theo góc nhìn bên đang đi (chính là AI). Ta lưu kèm `turn` để EvalBar
// đổi đúng sang góc nhìn Trắng.
import { useCallback, useEffect, useRef, useState } from 'react'
import { Chess } from 'chess.js'
import { BookmarkCheck, Flag, RefreshCw, Save, Swords } from 'lucide-react'

import { api, type GameResult, type ModelInfo } from '../api'
import { BoardPanel } from '../components/BoardPanel'
import { EvalBar } from '../components/EvalBar'
import { MoveList } from '../components/MoveList'
import { Badge, Button, Card, SectionTitle, Spinner, Stat, cx } from '../components/ui'
import { applyUci, gameStatus, inCheckSquare, tryMove } from '../lib/chess'
import { describeValue, formatValue, whiteShare } from '../lib/format'

type Color = 'white' | 'black'
type SearchMode = 'policy' | 'lookahead' | 'mcts'

export function PlayPage({ model }: { model: ModelInfo | null }) {
  // gameRef giữ đối tượng Chess "sống" giữa các lần render.
  // Không đưa vào useState vì mỗi nước đi chess.js sửa nội bộ; ta chỉ cần
  // setFen(...) để báo React vẽ lại.
  const gameRef = useRef(new Chess())

  // Cờ chặn: true khi đang chờ backend trả nước AI.
  // Ngăn useEffect gửi trùng request (ví dụ re-render liên tiếp).
  const busyRef = useRef(false)
  // Đánh dấu ván hiện tại đã được lưu tự động chưa (tránh lưu trùng).
  const savedRef = useRef(false)

  // --- State hiển thị ------------------------------------------------------
  const [fen, setFen] = useState(gameRef.current.fen()) // FEN để vẽ bàn cờ
  const [playerColor, setPlayerColor] = useState<Color>('white') // người chơi cầm quân gì
  const [temperature, setTemperature] = useState(0) // 0 = mạnh nhất tuyệt đối (greedy)
  const [searchMode, setSearchMode] = useState<SearchMode>('mcts') // chế độ suy luận (mặc định Batched MCTS)
  const [mctsSims, setMctsSims] = useState(800) // mặc định mức cao nhất (800 simulations)
  const [tournamentMode, setTournamentMode] = useState(false) // false = Fast 0.04s, true = Full MCTS không giới hạn thời gian
  const [thinking, setThinking] = useState(false) // AI đang tính
  const [statusText, setStatusText] = useState(gameStatus(gameRef.current))
  const [evalState, setEvalState] = useState<{ value: number; turn: Color }>({ value: 0, turn: 'white' })
  const [lastMove, setLastMove] = useState<{ from: string; to: string } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [resigned, setResigned] = useState(false) // người chơi đã xin thua
  const [savedNotice, setSavedNotice] = useState(false) // đã lưu ván vào lịch sử

  const game = gameRef.current
  // AI luôn cầm màu ngược lại với người chơi.
  const aiColor: Color = playerColor === 'white' ? 'black' : 'white'

  const persistGame = useCallback(
    (result: GameResult, termination: string) => {
      const g = gameRef.current
      const moves = g.history()
      if (moves.length === 0) return
      savedRef.current = true
      api
        .saveGame({
          player_color: playerColor,
          result,
          termination,
          moves,
          pgn: g.pgn(),
          final_fen: g.fen(),
          checkpoint: model?.checkpoint ?? null,
          temperature,
        })
        .then(() => setSavedNotice(true))
        .catch(() => {
          savedRef.current = false
        })
    },
    [model?.checkpoint, playerColor, temperature],
  )

  // Đồng bộ state React từ trạng thái mới nhất của chess.js.
  // Gọi sau MỌI thay đổi bàn cờ (người chơi đi, AI đi, undo, ván mới).
  function sync() {
    const g = gameRef.current
    setFen(g.fen())
    setStatusText(gameStatus(g))

    // Lấy nước cuối cùng để tô màu ô đi/đến.
    const hist = g.history({ verbose: true })
    const last = hist[hist.length - 1]
    setLastMove(last ? { from: last.from, to: last.to } : null)
  }

  // Tự động lưu ván vào lịch sử khi ván kết thúc tự nhiên (chiếu bí / hoà).
  useEffect(() => {
    const g = gameRef.current
    if (savedRef.current || resigned || !g.isGameOver()) return
    let result: GameResult = 'draw'
    if (g.isCheckmate()) {
      const winner: Color = g.turn() === 'w' ? 'black' : 'white'
      result = winner === playerColor ? 'win' : 'loss'
    }
    persistGame(result, gameStatus(g))
  }, [fen, playerColor, resigned, persistGame])

  // Bắt đầu ván mới với màu người chơi chọn.
  function newGame(color: Color) {
    gameRef.current = new Chess() // reset về thế ban đầu
    busyRef.current = false
    savedRef.current = false
    setPlayerColor(color)
    setEvalState({ value: 0, turn: 'white' })
    setLastMove(null)
    setError(null)
    setThinking(false)
    setResigned(false)
    setSavedNotice(false)
    setFen(gameRef.current.fen())
    setStatusText(gameStatus(gameRef.current))
  }

  // Cho AI đi mỗi khi đến lượt nó.
  //
  // Effect chạy lại khi: fen đổi (có nước mới), đổi màu, đổi temperature,
  // hoặc trạng thái xin thua đổi. Các điều kiện đầu để thoát sớm:
  //   - đã xin thua / ván kết thúc,
  //   - chưa phải lượt AI,
  //   - đang có request AI khác bay.
  useEffect(() => {
    const g = gameRef.current
    if (resigned || g.isGameOver()) return
    if (g.turn() !== (aiColor === 'white' ? 'w' : 'b')) return
    if (busyRef.current) return

    busyRef.current = true
    setThinking(true)

    // Ghi lại FEN và nước đi liền trước tại thời điểm gửi request.
    const requestedFen = g.fen()
    const turnAtRequest: Color = aiColor
    const hist = g.history({ verbose: true })
    const prev = hist[hist.length - 1]
    const lastMoveUci = prev ? `${prev.from}${prev.to}${prev.promotion ?? ''}` : null

    api
      .move(requestedFen, temperature, {
        lastMove: lastMoveUci,
        lookahead: searchMode === 'lookahead' ? 1 : 0,
        mctsSimulations: searchMode === 'mcts' ? mctsSims : 0,
        maxTimeSec: tournamentMode ? 0 : 0.04,
      })
      .then((res) => {
        if (gameRef.current.fen() !== requestedFen) return
        applyUci(gameRef.current, res.uci)
        // value là đánh giá thế cờ trước nước đi, theo bên đang đi = AI.
        setEvalState({ value: res.value, turn: turnAtRequest })
        sync()
      })
      .catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)))
      .finally(() => {
        busyRef.current = false
        setThinking(false)
      })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fen, playerColor, temperature, searchMode, mctsSims, tournamentMode, resigned])

  // Xử lý khi người chơi kéo quân.
  // Trả true -> react-chessboard giữ nước đi; false -> quân trở về chỗ cũ.
  function handleDrop(from: string, to: string): boolean {
    const g = gameRef.current
    if (resigned || g.isGameOver()) return false
    // Không cho người chơi đi khi đang là lượt AI.
    if (g.turn() === (aiColor === 'white' ? 'w' : 'b')) return false

    const move = tryMove(g, from, to)
    if (!move) return false // nước sai luật
    if (savedNotice) {
      savedRef.current = false
      setSavedNotice(false)
    }
    sync()
    return true
  }

  // Các giá trị suy ra cho phần hiển thị.
  const evalInfo = describeValue(evalState.value)
  const checkedSquare = inCheckSquare(game)
  const gameOver = game.isGameOver()

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1fr)_360px]">
      {/* ---------------- Cột trái: bàn cờ + nút điều khiển ---------------- */}
      <div className="mx-auto w-full max-w-[640px]">
        <div className="flex gap-4">
          {/* Thanh đánh giá dọc bên trái bàn cờ. */}
          <div className="w-4 shrink-0 py-1">
            <EvalBar whiteShare={whiteShare(evalState.value, evalState.turn)} />
          </div>
          <div className="flex-1">
            <BoardPanel
              fen={fen}
              orientation={playerColor}
              onDrop={handleDrop}
              // Khoá kéo thả khi đã xin thua, ván kết thúc, hoặc AI đang nghĩ.
              interactive={!resigned && !gameOver && !thinking}
              lastMove={lastMove}
              checkSquare={checkedSquare}
            />
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            {/* Nhãn màu người chơi đang cầm. */}
            <Badge tone={model?.loaded ? 'brand' : 'red'}>
              <span className="font-mono">{playerColor === 'white' ? '♙ You are White' : '♟ You are Black'}</span>
            </Badge>
            {thinking && (
              <Badge tone="amber">
                <Spinner className="h-3 w-3" /> engine thinking
              </Badge>
            )}
            {gameOver && <Badge tone="amber">{statusText}</Badge>}
            {savedNotice && (
              <Badge tone="brand">
                <BookmarkCheck size={12} /> Saved to history
              </Badge>
            )}
          </div>
          <div className="flex items-center gap-2">
            <Button
              size="sm"
              variant="subtle"
              onClick={() => {
                if (gameOver) {
                  let result: GameResult = 'draw'
                  if (game.isCheckmate()) {
                    const winner: Color = game.turn() === 'w' ? 'black' : 'white'
                    result = winner === playerColor ? 'win' : 'loss'
                  }
                  persistGame(result, statusText)
                } else if (resigned) {
                  persistGame('loss', 'You resigned')
                } else {
                  persistGame('unfinished', 'Saved in progress')
                }
              }}
              disabled={thinking || game.history().length === 0 || savedNotice}
              title="Save game to History"
            >
              <Save size={14} /> Save
            </Button>
            <Button
              size="sm"
              variant="danger"
              onClick={() => {
                setResigned(true)
                setStatusText('You resigned')
                if (!savedRef.current) {
                  persistGame('loss', 'You resigned')
                }
              }}
              disabled={gameOver || resigned}
            >
              <Flag size={14} /> Resign
            </Button>
          </div>
        </div>
      </div>

      {/* ---------------- Cột phải: cấu hình + đánh giá + lịch sử ---------- */}
      <div className="flex flex-col gap-4">
        <Card>
          <SectionTitle icon={<Swords size={16} />} title="New game" subtitle="Choose your side and difficulty" />
          <div className="grid grid-cols-2 gap-2">
            <Button
              variant={playerColor === 'white' ? 'primary' : 'subtle'}
              onClick={() => newGame('white')}
            >
              ♙ Play as White
            </Button>
            <Button
              variant={playerColor === 'black' ? 'primary' : 'subtle'}
              onClick={() => newGame('black')}
            >
              ♟ Play as Black
            </Button>
          </div>
          <Button variant="subtle" className="mt-2 w-full" onClick={() => newGame(playerColor)}>
            <RefreshCw size={14} /> Restart
          </Button>

          {/* Thanh trượt temperature: 0 = chắc chắn, càng lớn càng khám phá. */}
          <div className="mt-4">
            <div className="mb-1.5 flex items-center justify-between text-xs">
              <span className="text-slate-300">Creativity (temperature)</span>
              <span className="font-mono text-brand-400">{temperature.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={temperature}
              onChange={(e) => setTemperature(Number(e.target.value))}
              className="w-full"
            />
            <div className="mt-1 flex justify-between text-[11px] text-slate-500">
              <span>Deterministic</span>
              <span>Exploratory</span>
            </div>
          </div>

          {/* Chọn chế độ suy luận thuần Policy–Value: Policy-only / 1-ply / MCTS (PUCT). */}
          <div className="mt-4 rounded-xl border border-white/10 bg-white/[0.02] p-3">
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="font-medium text-slate-200">Search mode</span>
              <span className="font-mono text-[11px] text-brand-400">
                {searchMode === 'mcts'
                  ? `MCTS · ${mctsSims} sims`
                  : searchMode === 'lookahead'
                    ? '1-ply Lookahead'
                    : 'Policy only'}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-1.5">
              {(
                [
                  { id: 'policy', label: 'Policy' },
                  { id: 'lookahead', label: '1-ply' },
                  { id: 'mcts', label: 'MCTS' },
                ] as { id: SearchMode; label: string }[]
              ).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setSearchMode(item.id)}
                  className={cx(
                    'rounded-lg px-2 py-1.5 text-xs font-medium transition-colors',
                    searchMode === item.id
                      ? 'bg-brand-500/20 text-brand-300 ring-1 ring-inset ring-brand-500/40'
                      : 'bg-white/5 text-slate-400 hover:bg-white/10 hover:text-slate-200',
                  )}
                >
                  {item.label}
                </button>
              ))}
            </div>
            <p className="mt-2 text-[11px] text-slate-500">
              {searchMode === 'mcts'
                ? 'Batched AlphaZero MCTS (PUCT + FPU + Mate Solver + Tree Reuse).'
                : searchMode === 'lookahead'
                  ? 'Evaluates top policy moves with Value head (1-ply) + mate-in-1.'
                  : 'Single forward pass using Policy head only.'}
            </p>
            {searchMode === 'mcts' && (
              <div className="mt-3">
                <div className="mb-1 flex items-center justify-between text-[11px]">
                  <span className="text-slate-400">MCTS simulations</span>
                  <span className="font-mono text-brand-400">{mctsSims}</span>
                </div>
                <input
                  type="range"
                  min={16}
                  max={800}
                  step={16}
                  value={mctsSims}
                  onChange={(e) => setMctsSims(Number(e.target.value))}
                  className="w-full"
                />
                <div className="mt-0.5 flex justify-between text-[10px] text-slate-500">
                  <span>16 (fast)</span>
                  <span>256 (strong)</span>
                  <span>800 (max)</span>
                </div>
                <div className="mt-3 grid grid-cols-2 gap-1.5">
                  <button
                    type="button"
                    onClick={() => setTournamentMode(false)}
                    className={`rounded-lg border px-2 py-1.5 text-[11px] font-medium transition ${
                      !tournamentMode
                        ? 'border-brand-500/60 bg-brand-500/15 text-brand-300'
                        : 'border-white/10 bg-white/[0.02] text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    ⚡ Fast (0.04s)
                  </button>
                  <button
                    type="button"
                    onClick={() => setTournamentMode(true)}
                    className={`rounded-lg border px-2 py-1.5 text-[11px] font-medium transition ${
                      tournamentMode
                        ? 'border-amber-500/60 bg-amber-500/15 text-amber-300'
                        : 'border-white/10 bg-white/[0.02] text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    🏆 Tournament (Full)
                  </button>
                </div>
              </div>
            )}
          </div>
        </Card>

        {/* Thẻ đánh giá thế cờ. */}
        <Card>
          <SectionTitle title="Engine evaluation" subtitle={`${evalInfo.label}`} />
          <div className="grid grid-cols-2 gap-3">
            <Stat label="Eval (side to move)" value={formatValue(evalState.value)} accent />
            <Stat label="Position" value={statusText.replace('to move', '').trim() || '—'} />
          </div>
        </Card>

        {/* Lịch sử nước đi dạng bảng Trắng/Đen. */}
        <Card className="flex min-h-[180px] flex-1 flex-col">
          <SectionTitle title="Moves" subtitle={`${game.history().length} plies played`} />
          <MoveList moves={game.history()} className="max-h-[280px] flex-1" />
        </Card>

        {/* Thông báo lỗi từ API (ví dụ backend chưa nạp model). */}
        {error && (
          <div className="rounded-xl border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-300">
            {error}
          </div>
        )}
        {!model?.loaded && (
          <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
            No model loaded — go to the <b>Train</b> tab or load a checkpoint in <b>Model</b>.
          </div>
        )}
      </div>
    </div>
  )
}
