// Trang "Train": cấu hình và theo dõi huấn luyện.
//
// ============================================================================
// LUỒNG HUẤN LUYỆN QUA WEB
// ============================================================================
//   Người dùng chỉnh form (đường dẫn PGN, số ván, epoch, channels...)
//        │ bấm "Start training"
//        ▼
//   POST /api/train { overrides: { data: {...}, model: {...}, train: {...} } }
//        │ Backend tạo thread nền, trả ngay trạng thái "starting"
//        ▼
//   TrainPage poll GET /api/train/status mỗi 2,5 giây
//        │ trả { running, epoch, total_epochs, latest, history, error }
//        ▼
//   Cập nhật thanh tiến độ, các ô số liệu và biểu đồ học
//
// Lưu ý: backend nạp configs/default.yaml rồi TRỘN overrides lên. Vì vậy
// các field không có trong form (num_workers, value_loss_weight, patience...)
// vẫn lấy giá trị từ default.yaml.
import { useEffect, useMemo, useState } from 'react'
import { Activity, Play, Square, TrendingUp } from 'lucide-react'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import { api, type DatasetInfo, type EpochEntry, type TrainStatus } from '../api'
import { Badge, Button, Card, Field, SectionTitle, Spinner, Stat, inputClass } from '../components/ui'
import { formatPercent } from '../lib/format'

export function TrainPage() {
  const [dataset, setDataset] = useState<DatasetInfo | null>(null)
  const [status, setStatus] = useState<TrainStatus | null>(null)

  // History đọc từ outputs/history.json — dùng khi chưa có job đang chạy
  // (ví dụ mở lại web sau khi đã train xong từ CLI).
  const [fileHistory, setFileHistory] = useState<EpochEntry[]>([])

  const [starting, setStarting] = useState(false)
  const [error, setError] = useState<string | null>(null)

  // --- Giá trị mặc định của form (khớp cấu hình grandmaster mới nhất) -----
  const [pgnPath, setPgnPath] = useState('data/raw/lichess_2015-01.pgn.zst')
  const [maxGames, setMaxGames] = useState(150000)
  const [minElo, setMinElo] = useState(2000)
  const [valSplit, setValSplit] = useState(0.05)
  const [augment, setAugment] = useState(true)
  const [useSe, setUseSe] = useState(true)
  const [epochs, setEpochs] = useState(10)
  const [batchSize, setBatchSize] = useState(512)
  const [lr, setLr] = useState(0.001)
  const [channels, setChannels] = useState(192)
  const [resBlocks, setResBlocks] = useState(12)

  // Lần đầu mở trang: lấy thông tin dataset + history trên đĩa.
  useEffect(() => {
    api.dataset().then(setDataset).catch(() => undefined)
    api.history().then(setFileHistory).catch(() => undefined)
  }, [])

  // Poll trạng thái job mỗi 2,5 giây.
  // `active` tránh setState sau khi component đã unmount.
  useEffect(() => {
    let active = true
    const tick = async () => {
      try {
        const s = await api.trainStatus()
        if (active) setStatus(s)
      } catch {
        /* server có thể đang bận huấn luyện -> bỏ qua lần poll này */
      }
    }
    tick()
    const id = setInterval(tick, 2500)
    return () => {
      active = false
      clearInterval(id)
    }
  }, [])

  // Ưu tiên history của job đang chạy; nếu rỗng thì dùng history trên đĩa.
  const history = useMemo<EpochEntry[]>(
    () => (status && status.history.length > 0 ? status.history : fileHistory),
    [status, fileHistory],
  )

  // Chuyển history thành dữ liệu cho recharts.
  // top1 được nhân 100 để vẽ cùng trục % bên phải.
  const chartData = useMemo(
    () =>
      history.map((h) => ({
        epoch: h.epoch,
        trainLoss: Number(h.train.loss.toFixed(4)),
        valLoss: Number(h.val.loss.toFixed(4)),
        top1: Number((h.val.top1 * 100).toFixed(2)),
      })),
    [history],
  )

  // Metrics mới nhất: ưu tiên status.latest, không có thì lấy epoch cuối history.
  const latest = status?.latest ?? (history.length ? history[history.length - 1].val : null)
  const running = status?.running ?? false

  // Gửi yêu cầu bắt đầu huấn luyện.
  async function start() {
    setError(null)
    setStarting(true)
    try {
      // Cấu trúc overrides giống hệt file YAML (data/model/train).
      const s = await api.train({
        data: {
          pgn_path: pgnPath,
          max_games: Number(maxGames),
          min_elo: Number(minElo),
          val_split: Number(valSplit),
          augment,
        },
        model: { channels: Number(channels), num_res_blocks: Number(resBlocks), use_se: useSe },
        train: { epochs: Number(epochs), batch_size: Number(batchSize), lr: Number(lr) },
      })
      setStatus(s) // trạng thái "starting"
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setStarting(false)
    }
  }

  // Yêu cầu dừng job hiện tại.
  async function stop() {
    try {
      setStatus(await api.stopTrain())
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  // Phần trăm tiến độ = epoch đã xong / tổng epoch.
  const progress = status && status.total_epochs ? (status.epoch / status.total_epochs) * 100 : 0

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-[380px_minmax(0,1fr)]">
      {/* ---------------- Cột trái: form cấu hình ------------------------- */}
      <Card>
        <SectionTitle
          icon={<Activity size={16} />}
          title="Training configuration"
          subtitle="Values map to the YAML config sections"
        />

        <div className="flex flex-col gap-3">
          {/* Đường dẫn PGN; hint cho biết file có tồn tại không. */}
          <Field label="data.pgn_path" hint={dataset ? (dataset.exists ? 'found' : 'missing') : ''}>
            <input className={inputClass} value={pgnPath} onChange={(e) => setPgnPath(e.target.value)} />
          </Field>
          <div className="flex gap-2">
            <Button size="sm" variant="subtle" onClick={() => setPgnPath('data/raw/lichess_2015-01.pgn.zst')}>
              Lichess 2015-01
            </Button>
            <Button size="sm" variant="subtle" onClick={() => setPgnPath('data/sample_games.pgn')}>
              Bundled sample
            </Button>
          </div>

          {/* Các tham số số, mỗi ô gắn với một key trong config YAML. */}
          <div className="grid grid-cols-2 gap-3">
            <Field label="data.max_games">
              <input type="number" className={inputClass} value={maxGames} onChange={(e) => setMaxGames(Number(e.target.value))} />
            </Field>
            <Field label="data.min_elo">
              <input type="number" className={inputClass} value={minElo} onChange={(e) => setMinElo(Number(e.target.value))} />
            </Field>
            <Field label="data.val_split">
              <input type="number" step="0.01" className={inputClass} value={valSplit} onChange={(e) => setValSplit(Number(e.target.value))} />
            </Field>
            <Field label="train.epochs">
              <input type="number" className={inputClass} value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} />
            </Field>
            <Field label="train.batch_size">
              <input type="number" className={inputClass} value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value))} />
            </Field>
            <Field label="train.lr">
              <input type="number" step="0.0001" className={inputClass} value={lr} onChange={(e) => setLr(Number(e.target.value))} />
            </Field>
            <Field label="model.channels">
              <input type="number" className={inputClass} value={channels} onChange={(e) => setChannels(Number(e.target.value))} />
            </Field>
            <Field label="model.num_res_blocks">
              <input type="number" className={inputClass} value={resBlocks} onChange={(e) => setResBlocks(Number(e.target.value))} />
            </Field>
          </div>

          {/* Bật/tắt lật bàn + đổi màu & kiến trúc SE-ResNet (Lc0). */}
          <label className="flex cursor-pointer items-center gap-2 text-sm text-slate-300">
            <input type="checkbox" checked={augment} onChange={(e) => setAugment(e.target.checked)} className="h-4 w-4 accent-brand-500" />
            data.augment (colour-mirror augmentation)
          </label>
          <label className="flex cursor-pointer items-center gap-2 text-sm text-slate-300">
            <input type="checkbox" checked={useSe} onChange={(e) => setUseSe(e.target.checked)} className="h-4 w-4 accent-brand-500" />
            model.use_se (SE-ResNet — Squeeze-and-Excitation)
          </label>

          {/* Nút bắt đầu / dừng. */}
          <div className="mt-1 flex gap-2">
            <Button variant="primary" className="flex-1" onClick={start} disabled={running || starting}>
              {starting ? <Spinner className="h-4 w-4" /> : <Play size={15} />} Start training
            </Button>
            <Button variant="danger" onClick={stop} disabled={!running}>
              <Square size={14} /> Stop
            </Button>
          </div>

          {error && (
            <div className="rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-300">{error}</div>
          )}
          <p className="text-[11px] leading-relaxed text-slate-500">
            Cấu hình mặc định khớp bản grandmaster (150.000 ván Elo ≥ 2000, SE-ResNet 192×12, ~8,7M tham số).
            Khuyên dùng Google Colab GPU (train_colab.ipynb) cho cấu hình lớn; trên CPU máy cá nhân chỉ nên dùng Bundled sample để test nhanh.
          </p>
        </div>
      </Card>

      {/* ---------------- Cột phải: tiến độ + biểu đồ --------------------- */}
      <div className="flex flex-col gap-6">
        <Card>
          <SectionTitle
            icon={<TrendingUp size={16} />}
            title="Progress"
            subtitle={status?.message ?? 'idle'}
            right={
              running ? (
                <Badge tone="amber">
                  <span className="animate-pulse-dot">●</span> running
                </Badge>
              ) : (
                <Badge tone="brand">idle</Badge>
              )
            }
          />

          {/* Thanh tiến độ theo epoch. */}
          <div className="mb-4 h-2 w-full overflow-hidden rounded-full bg-white/5">
            <div className="h-full rounded-full bg-gradient-to-r from-brand-500 to-brand-300 transition-[width] duration-500" style={{ width: `${progress}%` }} />
          </div>

          {/* 4 chỉ số quan trọng của epoch gần nhất. */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <Stat label="Epoch" value={`${status?.epoch ?? 0} / ${status?.total_epochs ?? 0}`} />
            <Stat label="Val top-1" value={latest ? formatPercent(latest.top1) : '—'} accent />
            <Stat label="Val top-3" value={latest ? formatPercent(latest.top3) : '—'} />
            <Stat label="Val loss" value={latest ? latest.loss.toFixed(3) : '—'} />
          </div>
          {status?.error && (
            <div className="mt-3 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-300">
              {status.error}
            </div>
          )}
        </Card>

        {/* Biểu đồ: trục trái = loss, trục phải = top-1 (%). */}
        <Card className="flex-1">
          <SectionTitle title="Learning curves" subtitle="Loss (left) and validation top-1 (right)" />
          <div className="h-[320px] w-full">
            {chartData.length === 0 ? (
              <div className="grid h-full place-items-center text-sm text-slate-500">
                No training history yet — start a run.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData} margin={{ top: 8, right: 8, bottom: 8, left: -12 }}>
                  <CartesianGrid stroke="rgba(148,163,184,0.12)" strokeDasharray="3 3" />
                  <XAxis dataKey="epoch" stroke="#64748b" fontSize={12} tickLine={false} />
                  {/* Trục loss bên trái. */}
                  <YAxis yAxisId="loss" stroke="#64748b" fontSize={12} tickLine={false} width={48} />
                  {/* Trục accuracy bên phải, cố định 0..100%. */}
                  <YAxis yAxisId="acc" orientation="right" stroke="#64748b" fontSize={12} tickLine={false} width={48} domain={[0, 100]} unit="%" />
                  <Tooltip
                    contentStyle={{
                      background: 'rgba(11,17,26,0.95)',
                      border: '1px solid rgba(148,163,184,0.2)',
                      borderRadius: 12,
                      fontSize: 12,
                    }}
                    labelStyle={{ color: '#94a3b8' }}
                  />
                  <Legend wrapperStyle={{ fontSize: 12, color: '#94a3b8' }} />
                  {/* 3 đường: train loss, val loss (trục loss) và val top-1 (trục acc). */}
                  <Line yAxisId="loss" type="monotone" dataKey="trainLoss" name="train loss" stroke="#34d399" strokeWidth={2} dot={{ r: 2 }} />
                  <Line yAxisId="loss" type="monotone" dataKey="valLoss" name="val loss" stroke="#f59e0b" strokeWidth={2} dot={{ r: 2 }} />
                  <Line yAxisId="acc" type="monotone" dataKey="top1" name="val top-1 %" stroke="#38bdf8" strokeWidth={2} dot={{ r: 2 }} />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </Card>
      </div>
    </div>
  )
}
