// Trang "Analyze": xem top-k nước đi và đánh giá của model cho một thế cờ.
//
// ============================================================================
// LUỒNG PHÂN TÍCH
// ============================================================================
//   Người dùng kéo quân HOẶC dán FEN rồi bấm Load
//        │ fen thay đổi (state)
//        ▼
//   useEffect (debounce 120ms)
//        │ POST /api/analyze { fen, top_k }
//        ▼
//   Backend: board_to_tensor -> model -> mask nước hợp lệ -> top-k
//        │ trả { fen, turn, value, moves: [{uci, san, prob, ...}] }
//        ▼
//   Vẽ 2 mũi tên: nước tốt nhất (xanh), nước thứ hai (hổ phách)
//   + thanh đánh giá + danh sách xác suất từng nước
import { useEffect, useRef, useState } from 'react'
import { Chess, validateFen, type Square } from 'chess.js'
import { ClipboardCopy, RotateCcw, ScanSearch } from 'lucide-react'

import { api, type AnalyzeResponse, type ModelInfo } from '../api'
import { BoardPanel, type BoardArrow } from '../components/BoardPanel'
import { EvalBar } from '../components/EvalBar'
import { Badge, Button, Card, SectionTitle, Spinner, Stat, inputClass } from '../components/ui'
import { applyUci, inCheckSquare, tryMove } from '../lib/chess'
import { describeValue, formatValue, whiteShare } from '../lib/format'

export function AnalyzePage({
  model,
  initialFen,
}: {
  model: ModelInfo | null
  initialFen?: string | null
}) {
  // Bàn cờ client (giữ nguyên giữa các render, giống PlayPage).
  const gameRef = useRef(
    initialFen && validateFen(initialFen).ok ? new Chess(initialFen) : new Chess(),
  )

  const [fen, setFen] = useState(gameRef.current.fen()) // FEN đang phân tích
  const [fenInput, setFenInput] = useState(gameRef.current.fen()) // nội dung ô nhập FEN
  const [topK, setTopK] = useState(5) // số nước muốn xem (1..10)
  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [lastMove, setLastMove] = useState<{ from: string; to: string } | null>(null)
  const [copied, setCopied] = useState(false) // trạng thái nút Copy (hiện "Copied" 1,2 giây)

  useEffect(() => {
    if (!initialFen) return
    if (!validateFen(initialFen).ok) return
    gameRef.current = new Chess(initialFen)
    setFen(gameRef.current.fen())
    setFenInput(gameRef.current.fen())
    setLastMove(null)
    setError(null)
  }, [initialFen])

  const game = gameRef.current

  // Đồng bộ FEN + nước cuối từ chess.js vào state React.
  function sync() {
    const g = gameRef.current
    setFen(g.fen())
    setFenInput(g.fen())
    const hist = g.history({ verbose: true })
    const last = hist[hist.length - 1]
    setLastMove(last ? { from: last.from, to: last.to } : null)
  }

  // Phân tích (debounce) mỗi khi thế cờ hoặc top-k đổi.
  //
  // Debounce 120ms: nếu người dùng kéo quân liên tiếp, chỉ request cuối
  // được gửi -> giảm tải backend.
  //
  // Cờ `cancelled` + cleanup đảm bảo response của request cũ không ghi đè
  // kết quả mới (race condition khi mạng chậm).
  useEffect(() => {
    if (!model?.loaded) return
    let cancelled = false
    setLoading(true)
    setError(null)

    const timer = setTimeout(() => {
      api
        .analyze(fen, topK)
        .then((res) => {
          if (!cancelled) setAnalysis(res)
        })
        .catch((e: unknown) => {
          if (!cancelled) setError(e instanceof Error ? e.message : String(e))
        })
        .finally(() => {
          if (!cancelled) setLoading(false)
        })
    }, 120)

    // Cleanup chạy trước effect kế tiếp hoặc khi unmount.
    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [fen, topK, model?.loaded])

  // Người dùng kéo quân trên bàn -> cập nhật thế cờ rồi phân tích lại.
  function handleDrop(from: string, to: string): boolean {
    const move = tryMove(gameRef.current, from, to)
    if (!move) return false
    sync()
    return true
  }

  // Nạp thế cờ từ chuỗi FEN người dùng dán vào.
  function loadFen() {
    const check = validateFen(fenInput.trim())
    if (!check.ok) {
      setError(`Invalid FEN: ${check.error}`)
      return
    }
    gameRef.current = new Chess(fenInput.trim())
    setError(null)
    setLastMove(null) // FEN không chứa thông tin nước trước
    sync()
  }

  // Bấm vào một nước gợi ý -> đi nước đó trên bàn cờ.
  function playMove(uci: string) {
    applyUci(gameRef.current, uci)
    sync()
  }

  // Đặt lại bàn cờ về thế cờ ban đầu.
  function resetBoard() {
    gameRef.current = new Chess()
    setError(null)
    setLastMove(null)
    sync()
  }

  // Sao chép FEN hiện tại vào clipboard, hiện "Copied" trong 1,2 giây.
  function copyFen() {
    navigator.clipboard?.writeText(fen).then(() => {
      setCopied(true)
      setTimeout(() => setCopied(false), 1200)
    })
  }

  // Mũi tên gợi ý: nước xác suất cao nhất màu xanh, nước thứ hai màu hổ phách.
  const arrows: BoardArrow[] = []
  if (analysis && analysis.moves.length > 0) {
    arrows.push({ from: analysis.moves[0].from_square, to: analysis.moves[0].to_square, color: '#34d399' })
    if (analysis.moves[1]) {
      arrows.push({ from: analysis.moves[1].from_square, to: analysis.moves[1].to_square, color: '#f59e0b' })
    }
  }

  const checkSquare = inCheckSquare(game)
  // Xác suất lớn nhất, dùng để vẽ thanh bar tương đối cho từng nước.
  const maxProb = analysis && analysis.moves.length > 0 ? analysis.moves[0].prob : 1
  const evalInfo = analysis ? describeValue(analysis.value) : null

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1fr)_420px]">
      {/* ---------------- Cột trái: bàn cờ + ô nhập FEN ------------------- */}
      <div className="mx-auto w-full max-w-[640px]">
        <div className="flex gap-4">
          {/* Chưa có kết quả thì thanh đánh giá đứng giữa 50%. */}
          <div className="w-4 shrink-0 py-1">
            <EvalBar whiteShare={analysis ? whiteShare(analysis.value, analysis.turn) : 50} />
          </div>
          <div className="flex-1">
            <BoardPanel
              fen={fen}
              orientation="white"
              onDrop={handleDrop}
              interactive
              arrows={arrows}
              lastMove={lastMove}
              checkSquare={checkSquare}
            />
          </div>
        </div>

        {/* Ô nhập FEN + nút Load/Copy. Enter cũng kích hoạt Load. */}
        <div className="mt-4 flex flex-wrap items-center gap-2">
          <input
            className={`${inputClass} flex-1`}
            value={fenInput}
            onChange={(e) => setFenInput(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && loadFen()}
            placeholder="Paste a FEN…"
          />
          <Button onClick={loadFen}>Load</Button>
          <Button variant="ghost" onClick={copyFen}>
            <ClipboardCopy size={14} /> {copied ? 'Copied' : 'Copy'}
          </Button>
          <Button variant="ghost" onClick={resetBoard}>
            <RotateCcw size={14} /> Reset
          </Button>
        </div>
        {error && (
          <div className="mt-2 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-300">
            {error}
          </div>
        )}
      </div>

      {/* ---------------- Cột phải: đánh giá + danh sách nước ------------- */}
      <div className="flex flex-col gap-4">
        <Card>
          <SectionTitle
            icon={<ScanSearch size={16} />}
            title="Position analysis"
            subtitle={game.turn() === 'w' ? 'White to move' : 'Black to move'}
            right={loading ? <Spinner /> : analysis ? <Badge tone="brand">live</Badge> : null}
          />
          <div className="grid grid-cols-2 gap-3">
            <Stat label="Value (side to move)" value={analysis ? formatValue(analysis.value) : '—'} accent />
            <Stat label="Assessment" value={evalInfo?.label ?? '—'} />
          </div>

          {/* Thanh trượt chọn top-k (1..10). Đổi -> effect gọi lại API. */}
          <div className="mt-4">
            <div className="mb-1.5 flex items-center justify-between text-xs">
              <span className="text-slate-300">Top moves</span>
              <span className="font-mono text-brand-400">{topK}</span>
            </div>
            <input
              type="range"
              min={1}
              max={10}
              step={1}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="w-full"
            />
          </div>
        </Card>

        <Card className="flex-1">
          <SectionTitle title="Candidate moves" subtitle="Click a move to play it on the board" />
          {!model?.loaded ? (
            <p className="text-sm text-amber-300">Load a model to see predictions.</p>
          ) : (
            <div className="flex flex-col gap-2">
              {(analysis?.moves ?? []).map((m, i) => (
                <button
                  key={m.uci}
                  onClick={() => playMove(m.uci)}
                  className="group relative overflow-hidden rounded-lg border border-white/10 bg-white/[0.02] px-3 py-2 text-left transition-colors hover:border-brand-400/40 hover:bg-white/[0.05]"
                >
                  {/* Nền bar thể hiện xác suất tương đối so với nước tốt nhất.
                      Tối thiểu 4% để nước xác suất thấp vẫn thấy được. */}
                  <div
                    className="absolute inset-y-0 left-0 bg-brand-500/15"
                    style={{ width: `${Math.max(4, (m.prob / maxProb) * 100)}%` }}
                  />
                  <div className="relative flex items-center justify-between">
                    <span className="flex items-center gap-2">
                      <span className="w-5 text-xs text-slate-500">{i + 1}</span>
                      <span className="font-mono text-sm text-slate-100">{m.san}</span>
                      <span className="font-mono text-[11px] text-slate-500">{m.uci}</span>
                    </span>
                    <span className="font-mono text-sm text-brand-300">
                      {(m.prob * 100).toFixed(1)}%
                    </span>
                  </div>
                </button>
              ))}
              {analysis && analysis.moves.length === 0 && (
                <p className="text-sm text-slate-400">No legal moves (game over).</p>
              )}
            </div>
          )}
        </Card>
      </div>
    </div>
  )
}
