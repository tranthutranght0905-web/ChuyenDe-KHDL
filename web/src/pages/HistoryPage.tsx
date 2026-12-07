// Trang "History": xem lại danh sách các ván đấu đã chơi với AI và phát lại từng nước.
import { useCallback, useEffect, useMemo, useState } from 'react'
import { Chess } from 'chess.js'
import {
  Brain,
  ChevronLeft,
  ChevronRight,
  ChevronsLeft,
  ChevronsRight,
  ClipboardCopy,
  History as HistoryIcon,
  Pause,
  Play,
  RefreshCw,
  Repeat,
  ScanSearch,
  Trash2,
  Trophy,
} from 'lucide-react'

import { api, type GameRecord, type GameResult, type LearnHistoryResponse } from '../api'
import { BoardPanel } from '../components/BoardPanel'
import { Badge, Button, Card, SectionTitle, Spinner, Stat, cx } from '../components/ui'
import { inCheckSquare } from '../lib/chess'

type Filter = 'all' | GameResult

type ReplayStep = {
  fen: string
  lastMove: { from: string; to: string } | null
  checkSquare: string | null
  san: string | null
}

function buildReplaySteps(game: GameRecord): ReplayStep[] {
  const chess = new Chess()
  const steps: ReplayStep[] = [
    { fen: chess.fen(), lastMove: null, checkSquare: null, san: null },
  ]
  for (const san of game.moves) {
    try {
      const m = chess.move(san)
      if (!m) break
      steps.push({
        fen: chess.fen(),
        lastMove: { from: m.from, to: m.to },
        checkSquare: inCheckSquare(chess),
        san: m.san,
      })
    } catch {
      break
    }
  }
  return steps
}

function resultTone(result: GameResult): 'brand' | 'red' | 'amber' | 'default' {
  if (result === 'win') return 'brand'
  if (result === 'loss') return 'red'
  if (result === 'draw') return 'amber'
  return 'default'
}

function resultLabel(result: GameResult): string {
  if (result === 'win') return 'Win'
  if (result === 'loss') return 'Loss'
  if (result === 'draw') return 'Draw'
  return 'Saved'
}

function formatDate(iso: string): string {
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return iso
  return d.toLocaleString(undefined, {
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function HistoryPage({ onAnalyzeFen }: { onAnalyzeFen: (fen: string) => void }) {
  const [games, setGames] = useState<GameRecord[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [filter, setFilter] = useState<Filter>('all')
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [stepIndex, setStepIndex] = useState(0)
  const [orientation, setOrientation] = useState<'white' | 'black'>('white')
  const [autoPlay, setAutoPlay] = useState(false)
  const [copiedPgn, setCopiedPgn] = useState(false)
  const [confirmClear, setConfirmClear] = useState(false)
  const [learning, setLearning] = useState(false)
  const [learnResult, setLearnResult] = useState<LearnHistoryResponse | null>(null)

  const fetchGames = useCallback(() => {
    setLoading(true)
    setError(null)
    api
      .games()
      .then((list) => {
        setGames(list)
        setSelectedId((prev) => {
          if (prev && list.some((g) => g.id === prev)) return prev
          return list[0]?.id ?? null
        })
      })
      .catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)))
      .finally(() => setLoading(false))
  }, [])

  useEffect(() => {
    fetchGames()
  }, [fetchGames])

  const filtered = useMemo(
    () => (filter === 'all' ? games : games.filter((g) => g.result === filter)),
    [games, filter],
  )

  const selected = useMemo(
    () => filtered.find((g) => g.id === selectedId) ?? filtered[0] ?? null,
    [filtered, selectedId],
  )

  const steps = useMemo(() => (selected ? buildReplaySteps(selected) : []), [selected])

  // Khi đổi ván đang chọn -> nhảy về thế cờ cuối & quay bàn cờ đúng phía người chơi.
  useEffect(() => {
    setAutoPlay(false)
    if (!selected) {
      setStepIndex(0)
      return
    }
    setOrientation(selected.player_color)
    setStepIndex(Math.max(0, steps.length - 1))
  }, [selected?.id, steps.length])

  // Chế độ tự động phát lại từng nước.
  useEffect(() => {
    if (!autoPlay || steps.length <= 1) return
    const id = setInterval(() => {
      setStepIndex((cur) => {
        if (cur >= steps.length - 1) {
          setAutoPlay(false)
          return cur
        }
        return cur + 1
      })
    }, 700)
    return () => clearInterval(id)
  }, [autoPlay, steps.length])

  // Phím mũi tên trái/phải để tua nhanh nước đi.
  useEffect(() => {
    if (!selected) return
    function onKey(e: KeyboardEvent) {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return
      if (e.key === 'ArrowLeft') {
        setAutoPlay(false)
        setStepIndex((i) => Math.max(0, i - 1))
      } else if (e.key === 'ArrowRight') {
        setAutoPlay(false)
        setStepIndex((i) => Math.min(steps.length - 1, i + 1))
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [selected, steps.length])

  // Thống kê tổng quan trên toàn bộ ván đã lưu.
  const stats = useMemo(() => {
    let wins = 0
    let draws = 0
    let losses = 0
    for (const g of games) {
      if (g.result === 'win') wins++
      else if (g.result === 'draw') draws++
      else if (g.result === 'loss') losses++
    }
    const decided = wins + draws + losses
    const winRate = decided > 0 ? ((wins + 0.5 * draws) / decided) * 100 : 0
    return { total: games.length, wins, draws, losses, decided, winRate }
  }, [games])

  async function handleDelete(id: string) {
    try {
      await api.deleteGame(id)
      setGames((prev) => prev.filter((g) => g.id !== id))
      if (selectedId === id) setSelectedId(null)
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  async function handleClearAll() {
    try {
      await api.clearGames()
      setGames([])
      setSelectedId(null)
      setConfirmClear(false)
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  async function handleLearnFromWins() {
    setLearning(true)
    setError(null)
    setLearnResult(null)
    try {
      const res = await api.learnFromHistory(2, 5e-5)
      setLearnResult(res)
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setLearning(false)
    }
  }

  function copyPgn() {
    if (!selected) return
    const text = selected.pgn || selected.moves.join(' ')
    navigator.clipboard?.writeText(text).then(() => {
      setCopiedPgn(true)
      setTimeout(() => setCopiedPgn(false), 1200)
    })
  }

  function toggleAutoPlay() {
    if (steps.length <= 1) return
    if (!autoPlay && stepIndex >= steps.length - 1) {
      setStepIndex(0)
    }
    setAutoPlay((p) => !p)
  }

  const currentStep = steps[Math.min(stepIndex, Math.max(0, steps.length - 1))]

  // Gom nước đi thành từng cặp (Trắng / Đen) để click chọn từng ply.
  const moveRows = useMemo(() => {
    if (!selected) return []
    const rows: { n: number; w: string; wIdx: number; b?: string; bIdx?: number }[] = []
    for (let i = 0; i < selected.moves.length; i += 2) {
      rows.push({
        n: i / 2 + 1,
        w: selected.moves[i],
        wIdx: i + 1,
        b: selected.moves[i + 1],
        bIdx: selected.moves[i + 1] ? i + 2 : undefined,
      })
    }
    return rows
  }, [selected])

  return (
    <div className="flex flex-col gap-6">
      {/* Thống kê tổng quan */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <Stat label="Total games" value={stats.total} />
        <Stat label="Wins" value={stats.wins} accent />
        <Stat label="Draws" value={stats.draws} />
        <Stat label="Losses" value={stats.losses} />
        <Stat
          label="Score rate"
          value={stats.decided > 0 ? `${stats.winRate.toFixed(0)}%` : '—'}
          hint={stats.decided > 0 ? `${stats.decided} finished` : 'No finished games'}
          accent
        />
      </div>

      {/* Thanh học tăng cường từ các ván thắng (lưu ra history_finetuned.pt, không đè model gốc) */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-brand-500/20 bg-brand-500/[0.05] px-4 py-3">
        <div className="flex items-center gap-2.5 text-xs text-slate-300">
          <Brain size={16} className="shrink-0 text-brand-400" />
          <div className="font-medium text-slate-100">Learn from Winning Moves</div>
        </div>
        <Button
          size="sm"
          variant="primary"
          onClick={handleLearnFromWins}
          disabled={learning || stats.wins === 0}
        >
          {learning ? <Spinner className="h-3.5 w-3.5" /> : <Brain size={14} />}
          {learning ? 'Learning...' : 'Learn from Wins'}
        </Button>
      </div>

      {learnResult && (
        <div className="rounded-xl border border-brand-500/30 bg-brand-500/10 px-4 py-2.5 text-xs text-brand-200">
          Đã học xong từ <b>{learnResult.games_used}</b> ván ({learnResult.winning_moves} nước thắng) trong{' '}
          <b>{learnResult.elapsed_sec}s</b> · Loss: {learnResult.initial_loss.toFixed(3)} →{' '}
          <b>{learnResult.final_loss.toFixed(3)}</b> · Đã lưu &amp; nạp{' '}
          <span className="font-mono">{learnResult.checkpoint}</span>.
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-2.5 text-xs text-red-300">
          {error}
        </div>
      )}

      {/* Nội dung 2 cột: danh sách ván đấu + bàn cờ phát lại */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-[380px_minmax(0,1fr)]">
        {/* Cột trái: danh sách ván */}
        <Card className="flex flex-col">
          <SectionTitle
            icon={<HistoryIcon size={16} />}
            title="Match history"
            subtitle={`${filtered.length} of ${games.length} games`}
            right={
              <div className="flex items-center gap-1.5">
                <Button size="sm" variant="ghost" onClick={fetchGames} title="Refresh">
                  <RefreshCw size={13} />
                </Button>
                {games.length > 0 && !confirmClear && (
                  <Button size="sm" variant="danger" onClick={() => setConfirmClear(true)}>
                    Clear
                  </Button>
                )}
                {confirmClear && (
                  <>
                    <Button size="sm" variant="danger" onClick={handleClearAll}>
                      Confirm
                    </Button>
                    <Button size="sm" variant="ghost" onClick={() => setConfirmClear(false)}>
                      Cancel
                    </Button>
                  </>
                )}
              </div>
            }
          />

          {/* Bộ lọc kết quả */}
          <div className="mb-3 flex flex-wrap gap-1.5">
            {(['all', 'win', 'draw', 'loss', 'unfinished'] as Filter[]).map((f) => (
              <button
                key={f}
                onClick={() => setFilter(f)}
                className={cx(
                  'rounded-lg px-2.5 py-1 text-xs font-medium capitalize transition-colors',
                  filter === f
                    ? 'bg-brand-500/20 text-brand-300 ring-1 ring-inset ring-brand-500/40'
                    : 'bg-white/5 text-slate-400 hover:bg-white/10 hover:text-slate-200',
                )}
              >
                {f === 'unfinished' ? 'Saved' : f}
              </button>
            ))}
          </div>

          {loading ? (
            <div className="flex items-center justify-center py-14 text-slate-400">
              <Spinner />
            </div>
          ) : filtered.length === 0 ? (
            <div className="rounded-xl border border-dashed border-white/10 px-4 py-10 text-center">
              <Trophy size={24} className="mx-auto mb-2 text-slate-600" />
              <p className="text-sm font-medium text-slate-300">No games recorded yet</p>
              <p className="mt-1 text-xs text-slate-500">
                Finish a match in the <b>Play</b> tab or click <b>Save</b> during a game to see it here.
              </p>
            </div>
          ) : (
            <div className="scroll-thin flex max-h-[560px] flex-col gap-2 overflow-y-auto pr-1">
              {filtered.map((g) => {
                const active = selected?.id === g.id
                return (
                  <div
                    key={g.id}
                    onClick={() => setSelectedId(g.id)}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => e.key === 'Enter' && setSelectedId(g.id)}
                    className={cx(
                      'group cursor-pointer rounded-xl border px-3.5 py-3 transition-colors',
                      active
                        ? 'border-brand-500/40 bg-brand-500/10'
                        : 'border-white/10 bg-white/[0.02] hover:border-white/20 hover:bg-white/[0.05]',
                    )}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <Badge tone={resultTone(g.result)}>{resultLabel(g.result)}</Badge>
                        <span className="font-mono text-xs text-slate-300">
                          {g.player_color === 'white' ? '♙ White' : '♟ Black'}
                        </span>
                      </div>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation()
                          handleDelete(g.id)
                        }}
                        className="rounded-md p-1 text-slate-500 opacity-70 transition-colors hover:bg-red-500/15 hover:text-red-300 group-hover:opacity-100"
                        title="Delete game"
                      >
                        <Trash2 size={13} />
                      </button>
                    </div>
                    <div className="mt-2 flex items-center justify-between text-xs text-slate-400">
                      <span className="truncate">{g.termination}</span>
                      <span className="shrink-0 font-mono text-[11px] text-slate-500">
                        {g.plies} plies
                      </span>
                    </div>
                    <div className="mt-1 flex items-center justify-between text-[11px] text-slate-500">
                      <span className="truncate font-mono">
                        {g.checkpoint ?? 'unknown model'} · T={g.temperature.toFixed(2)}
                      </span>
                      <span className="shrink-0">{formatDate(g.created_at)}</span>
                    </div>
                  </div>
                )
              })}
            </div>
          )}
        </Card>

        {/* Cột phải: phát lại ván đấu */}
        <Card>
          {!selected || !currentStep ? (
            <div className="flex h-full min-h-[380px] flex-col items-center justify-center text-center text-slate-500">
              <HistoryIcon size={32} className="mb-3 text-slate-600" />
              <p className="text-sm text-slate-300">Select a game to replay</p>
              <p className="mt-1 text-xs text-slate-500">
                Step through moves with arrow keys or send any position to Analyze.
              </p>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,480px)_minmax(0,1fr)]">
              {/* Bàn cờ + điều khiển phát lại */}
              <div>
                <BoardPanel
                  fen={currentStep.fen}
                  orientation={orientation}
                  interactive={false}
                  lastMove={currentStep.lastMove}
                  checkSquare={currentStep.checkSquare}
                />

                <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-1">
                    <Button
                      size="sm"
                      variant="subtle"
                      onClick={() => {
                        setAutoPlay(false)
                        setStepIndex(0)
                      }}
                      disabled={stepIndex === 0}
                      title="Start"
                    >
                      <ChevronsLeft size={14} />
                    </Button>
                    <Button
                      size="sm"
                      variant="subtle"
                      onClick={() => {
                        setAutoPlay(false)
                        setStepIndex((i) => Math.max(0, i - 1))
                      }}
                      disabled={stepIndex === 0}
                      title="Previous move"
                    >
                      <ChevronLeft size={14} />
                    </Button>
                    <Button
                      size="sm"
                      variant="primary"
                      onClick={toggleAutoPlay}
                      disabled={steps.length <= 1}
                      title={autoPlay ? 'Pause' : 'Auto replay'}
                    >
                      {autoPlay ? <Pause size={14} /> : <Play size={14} />}
                    </Button>
                    <Button
                      size="sm"
                      variant="subtle"
                      onClick={() => {
                        setAutoPlay(false)
                        setStepIndex((i) => Math.min(steps.length - 1, i + 1))
                      }}
                      disabled={stepIndex >= steps.length - 1}
                      title="Next move"
                    >
                      <ChevronRight size={14} />
                    </Button>
                    <Button
                      size="sm"
                      variant="subtle"
                      onClick={() => {
                        setAutoPlay(false)
                        setStepIndex(steps.length - 1)
                      }}
                      disabled={stepIndex >= steps.length - 1}
                      title="End"
                    >
                      <ChevronsRight size={14} />
                    </Button>
                  </div>

                  <span className="font-mono text-xs text-slate-400">
                    Ply {stepIndex} / {Math.max(0, steps.length - 1)}
                  </span>

                  <Button
                    size="sm"
                    variant="subtle"
                    onClick={() => setOrientation((o) => (o === 'white' ? 'black' : 'white'))}
                  >
                    <Repeat size={14} /> Flip
                  </Button>
                </div>
              </div>

              {/* Thông tin ván + bảng nước đi clickable */}
              <div className="flex min-w-0 flex-col gap-3">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 pb-3">
                  <div>
                    <div className="flex items-center gap-2">
                      <Badge tone={resultTone(selected.result)}>{resultLabel(selected.result)}</Badge>
                      <span className="text-sm font-medium text-slate-100">{selected.termination}</span>
                    </div>
                    <p className="mt-1 text-xs text-slate-500">
                      You played <b>{selected.player_color}</b> vs{' '}
                      <span className="font-mono">{selected.checkpoint ?? 'AI'}</span> ·{' '}
                      {formatDate(selected.created_at)}
                    </p>
                  </div>
                </div>

                <div className="flex flex-wrap gap-2">
                  <Button size="sm" variant="primary" onClick={() => onAnalyzeFen(currentStep.fen)}>
                    <ScanSearch size={14} /> Analyze position
                  </Button>
                  <Button size="sm" variant="subtle" onClick={copyPgn}>
                    <ClipboardCopy size={14} /> {copiedPgn ? 'Copied PGN' : 'Copy PGN'}
                  </Button>
                </div>

                <div className="scroll-thin max-h-[360px] flex-1 overflow-y-auto rounded-xl border border-white/10 bg-white/[0.02] font-mono text-sm">
                  {moveRows.length === 0 ? (
                    <p className="px-3 py-4 text-xs text-slate-500">No moves recorded.</p>
                  ) : (
                    moveRows.map((row) => (
                      <div
                        key={row.n}
                        className="flex items-center gap-1 border-b border-white/5 px-2.5 py-1 last:border-0"
                      >
                        <span className="w-7 shrink-0 text-right text-[11px] text-slate-500">
                          {row.n}.
                        </span>
                        <button
                          type="button"
                          onClick={() => {
                            setAutoPlay(false)
                            setStepIndex(row.wIdx)
                          }}
                          className={cx(
                            'w-20 rounded px-2 py-0.5 text-left transition-colors',
                            stepIndex === row.wIdx
                              ? 'bg-brand-500/25 text-brand-200'
                              : 'text-slate-100 hover:bg-white/10',
                          )}
                        >
                          {row.w}
                        </button>
                        {row.b && row.bIdx !== undefined ? (
                          <button
                            type="button"
                            onClick={() => {
                              setAutoPlay(false)
                              setStepIndex(row.bIdx!)
                            }}
                            className={cx(
                              'w-20 rounded px-2 py-0.5 text-left transition-colors',
                              stepIndex === row.bIdx
                                ? 'bg-brand-500/25 text-brand-200'
                                : 'text-slate-400 hover:bg-white/10 hover:text-slate-200',
                            )}
                          >
                            {row.b}
                          </button>
                        ) : (
                          <span className="w-20" />
                        )}
                      </div>
                    ))
                  )}
                </div>
              </div>
            </div>
          )}
        </Card>
      </div>
    </div>
  )
}
