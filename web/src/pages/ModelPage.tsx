// Trang "Model": xem model đang nạp, kiến trúc, danh sách checkpoint và dataset.
//
// ============================================================================
// LUỒNG NẠP CHECKPOINT
// ============================================================================
//   Bấm "Load" ở một checkpoint
//        │ POST /api/model/load { checkpoint: "checkpoints/best.pt" }
//        ▼
//   Backend: torch.load -> dựng lại kiến trúc từ config đã lưu
//            -> nạp trọng số -> tạo PolicyValueEngine mới
//        ▼
//   onRefresh() -> App.tsx gọi lại GET /api/model -> header cập nhật
import { useCallback, useEffect, useState } from 'react'
import { Boxes, Cpu, Database, Download, Layers, RefreshCw } from 'lucide-react'

import { api, type CheckpointInfo, type DatasetInfo, type ModelInfo } from '../api'
import { Badge, Button, Card, SectionTitle, Spinner, Stat } from '../components/ui'
import { formatBytes, formatNumber, formatPercent } from '../lib/format'

export function ModelPage({
  model,
  onRefresh,
}: {
  model: ModelInfo | null // model hiện tại do App.tsx truyền xuống
  onRefresh: () => void // gọi lại /api/model sau khi nạp checkpoint
}) {
  const [checkpoints, setCheckpoints] = useState<CheckpointInfo[]>([])
  const [dataset, setDataset] = useState<DatasetInfo | null>(null)
  const [loadingId, setLoadingId] = useState<string | null>(null) // checkpoint đang nạp
  const [error, setError] = useState<string | null>(null)

  // Tải lại danh sách checkpoint + thông tin dataset.
  const reload = useCallback(() => {
    api.checkpoints().then(setCheckpoints).catch(() => undefined)
    api.dataset().then(setDataset).catch(() => undefined)
  }, [])

  // Lần đầu mount thì tải; `reload` ổn định nhờ useCallback nên chỉ chạy 1 lần.
  useEffect(() => {
    reload()
  }, [reload])

  // Nạp một checkpoint vào bộ nhớ backend rồi báo App cập nhật header.
  async function loadCheckpoint(path: string) {
    setLoadingId(path)
    setError(null)
    try {
      await api.loadModel(path)
      onRefresh()
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setLoadingId(null)
    }
  }

  // Thông tin kiến trúc backend trả về (in_channels, channels, ...).
  const arch = model?.architecture ?? {}
  // Hỗ trợ cả checkpoint Supervised Learning (metrics.loss/top1/top3) lẫn AlphaZero (metrics.train.*).
  const m = model?.metrics as Record<string, any> | undefined
  const mTrain = (m && typeof m.train === 'object' ? m.train : null) as Record<string, any> | null
  const valTop1 = typeof m?.top1 === 'number' ? m.top1 : typeof mTrain?.policy_top1_agreement === 'number' ? mTrain.policy_top1_agreement : null
  const valTop3 = typeof m?.top3 === 'number' ? m.top3 : null
  const valLoss = typeof m?.loss === 'number' ? m.loss : typeof mTrain?.loss === 'number' ? mTrain.loss : null

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
      {/* ---------------- Thẻ trái: model đang nạp + kiến trúc ------------ */}
      <Card>
        <SectionTitle
          icon={<Cpu size={16} />}
          title="Loaded model"
          subtitle={model?.loaded ? model.checkpoint ?? 'checkpoint' : 'No model loaded'}
          right={
            <Button size="sm" variant="ghost" onClick={onRefresh}>
              <RefreshCw size={14} /> Refresh
            </Button>
          }
        />
        {model?.loaded ? (
          <>
            {/* Các chỉ số chính: số tham số, device, epoch, chất lượng. */}
            <div className="grid grid-cols-2 gap-3">
              <Stat label="Parameters" value={formatNumber(model.parameters)} accent />
              <Stat label="Device" value={model.device.toUpperCase()} />
              <Stat label="Trained epoch" value={model.epoch ?? '—'} />
              <Stat label="Val top-1" value={valTop1 !== null ? formatPercent(valTop1) : '—'} />
              <Stat label="Val top-3" value={valTop3 !== null ? formatPercent(valTop3) : '—'} />
              <Stat label="Val loss" value={valLoss !== null ? valLoss.toFixed(3) : '—'} />
            </div>

            {/* Bảng kiến trúc: key -> value (ví dụ channels -> 64). */}
            <div className="mt-5">
              <div className="mb-2 flex items-center gap-2 text-xs font-medium text-slate-300">
                <Layers size={14} className="text-brand-400" /> Architecture
              </div>
              <div className="overflow-hidden rounded-xl border border-white/10">
                {Object.entries(arch).map(([key, value]) => (
                  <div key={key} className="flex items-center justify-between border-b border-white/5 px-3 py-2 text-sm last:border-0">
                    <span className="font-mono text-xs text-slate-400">{key}</span>
                    <span className="font-mono text-slate-100">{String(value)}</span>
                  </div>
                ))}
              </div>
            </div>
          </>
        ) : (
          <p className="text-sm text-amber-300">
            No checkpoint is loaded. Train a model or load one from the list below.
          </p>
        )}
      </Card>

      {/* ---------------- Thẻ phải: danh sách checkpoint + dataset -------- */}
      <Card>
        <SectionTitle
          icon={<Boxes size={16} />}
          title="Checkpoints"
          subtitle={`${checkpoints.length} file(s) in checkpoints/`}
          right={
            <Button size="sm" variant="ghost" onClick={reload}>
              <RefreshCw size={14} />
            </Button>
          }
        />
        {error && (
          <div className="mb-3 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-300">{error}</div>
        )}
        {checkpoints.length === 0 ? (
          <p className="text-sm text-slate-500">No checkpoints found.</p>
        ) : (
          <div className="flex flex-col gap-2">
            {checkpoints.map((c) => {
              // Checkpoint đang được nạp (so theo tên file).
              const isLoaded = model?.checkpoint === c.name
              return (
                <div
                  key={c.path}
                  className="flex items-center justify-between rounded-xl border border-white/10 bg-white/[0.02] px-3 py-2.5"
                >
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-sm text-slate-100">{c.name}</span>
                      {isLoaded && <Badge tone="brand">loaded</Badge>}
                    </div>
                    {/* Metadata nhẹ đọc từ *.meta.json: epoch, val loss, kích thước, top-1. */}
                    {(() => {
                      const cm = c.metrics as Record<string, any> | undefined
                      const cmTrain = (cm && typeof cm.train === 'object' ? cm.train : null) as Record<string, any> | null
                      const cLoss = typeof c.best_val_loss === 'number' ? c.best_val_loss : typeof cmTrain?.loss === 'number' ? cmTrain.loss : null
                      const cTop1 = typeof cm?.top1 === 'number' ? cm.top1 : typeof cmTrain?.policy_top1_agreement === 'number' ? cmTrain.policy_top1_agreement : null
                      return (
                        <div className="mt-0.5 text-[11px] text-slate-500">
                          epoch {c.epoch ?? '—'} · loss {cLoss !== null ? cLoss.toFixed(3) : '—'} · {formatBytes(c.size_bytes)}
                          {cTop1 !== null ? ` · top-1 ${formatPercent(cTop1)}` : ''}
                        </div>
                      )
                    })()}
                  </div>
                  <Button
                    size="sm"
                    variant={isLoaded ? 'ghost' : 'subtle'}
                    onClick={() => loadCheckpoint(c.path)}
                    // Khoá mọi nút trong lúc một checkpoint đang nạp.
                    disabled={loadingId !== null}
                  >
                    {loadingId === c.path ? <Spinner className="h-3.5 w-3.5" /> : <Download size={13} />}
                    Load
                  </Button>
                </div>
              )
            })}
          </div>
        )}

        {/* Thông tin file dữ liệu PGN mà backend phát hiện được. */}
        <div className="mt-5">
          <div className="mb-2 flex items-center gap-2 text-xs font-medium text-slate-300">
            <Database size={14} className="text-brand-400" /> Dataset
          </div>
          <div className="rounded-xl border border-white/10 bg-white/[0.02] px-3 py-2 text-sm">
            <div className="flex items-center justify-between">
              <span className="font-mono text-xs text-slate-300">{dataset?.pgn_path ?? '—'}</span>
              <Badge tone={dataset?.exists ? 'brand' : 'red'}>{dataset?.exists ? 'available' : 'missing'}</Badge>
            </div>
            {dataset?.exists && (
              <div className="mt-1 text-[11px] text-slate-500">{formatBytes(dataset.size_bytes)}</div>
            )}
          </div>
        </div>
      </Card>
    </div>
  )
}
