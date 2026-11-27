import { useCallback, useEffect, useState } from 'react'
import { Server, WifiOff } from 'lucide-react'

import { api, type ModelInfo } from './api'
import { Sidebar, type Tab } from './components/Sidebar'
import { Badge, Button } from './components/ui'
import { AnalyzePage } from './pages/AnalyzePage'
import { HistoryPage } from './pages/HistoryPage'
import { ModelPage } from './pages/ModelPage'
import { PlayPage } from './pages/PlayPage'
import { TrainPage } from './pages/TrainPage'

// Tiêu đề + mô tả hiển thị ở header cho từng tab.
const TITLES: Record<Tab, { title: string; subtitle: string }> = {
  play: { title: 'Play', subtitle: 'Challenge the Policy–Value engine' },
  analyze: { title: 'Analyze', subtitle: 'Inspect move predictions and evaluations' },
  history: { title: 'History', subtitle: 'Review past matches and replay moves' },
  train: { title: 'Train', subtitle: 'Supervised learning from human games' },
  model: { title: 'Model', subtitle: 'Checkpoints, architecture and dataset' },
}

// Thành phần gốc của ứng dụng.
//
// Nhiệm vụ:
//   1. Giữ tab đang chọn (play / analyze / train / model).
//   2. Poll GET /api/model mỗi 6 giây để biết backend còn sống và model nào
//      đang nạp. Nhờ vậy header luôn phản ánh trạng thái mới nhất (ví dụ sau
//      khi train xong, backend tự nạp best.pt).
//   3. Hiển thị trang tương ứng; nếu mất kết nối thì hiện OfflineNotice.
export default function App() {
  // Tab hiện tại, mặc định là "play".
  const [tab, setTab] = useState<Tab>('play')
  // FEN được gửi từ trang History sang Analyze.
  const [analyzeFen, setAnalyzeFen] = useState<string | null>(null)

  // Thông tin model đang nạp (null = chưa gọi API lần nào).
  const [model, setModel] = useState<ModelInfo | null>(null)

  // Trạng thái kết nối: null = chưa biết, true = API sống, false = mất kết nối.
  const [online, setOnline] = useState<boolean | null>(null)

  // Gọi /api/model; thành công -> cập nhật model + online=true.
  // Thất bại -> online=false (header hiện "API offline").
  const refreshModel = useCallback(() => {
    api
      .model()
      .then((m) => {
        setModel(m)
        setOnline(true)
      })
      .catch(() => setOnline(false))
  }, [])

  // Lần đầu mount: gọi ngay; sau đó lặp mỗi 6 giây.
  // Hàm cleanup clearInterval để không poll tiếp khi component bị gỡ.
  useEffect(() => {
    refreshModel()
    const id = setInterval(refreshModel, 6000)
    return () => clearInterval(id)
  }, [refreshModel])

  return (
    <div className="flex h-screen overflow-hidden">
      {/* Thanh điều hướng bên trái; chấm xanh/đỏ cho biết model đã nạp chưa. */}
      <Sidebar tab={tab} onTab={setTab} modelLoaded={Boolean(model?.loaded)} />

      <div className="flex min-w-0 flex-1 flex-col">
        {/* Header: tiêu đề tab + badge trạng thái API/model. */}
        <header className="flex items-center justify-between gap-4 border-b border-white/10 bg-surface-900/40 px-6 py-4 backdrop-blur">
          <div>
            <h1 className="text-lg font-semibold text-white">{TITLES[tab].title}</h1>
            <p className="text-xs text-slate-400">{TITLES[tab].subtitle}</p>
          </div>
          <div className="flex items-center gap-2">
            {/* Mất kết nối backend. */}
            {online === false && (
              <Badge tone="red">
                <WifiOff size={12} /> API offline
              </Badge>
            )}
            {/* API sống + đã nạp model: hiện tên checkpoint và epoch. */}
            {online && model?.loaded && (
              <Badge tone="brand">
                <Server size={12} /> {model.checkpoint} · epoch {model.epoch ?? '—'}
              </Badge>
            )}
            {/* API sống nhưng chưa nạp checkpoint nào. */}
            {online && model && !model.loaded && <Badge tone="amber">no model loaded</Badge>}
          </div>
        </header>

        {/* Nội dung tab. Nếu offline thì thay bằng hướng dẫn khởi động server. */}
        <main className="scroll-thin min-h-0 flex-1 overflow-y-auto p-6">
          {online === false ? (
            <OfflineNotice onRetry={refreshModel} />
          ) : (
            <>
              {tab === 'play' && <PlayPage model={model} />}
              {tab === 'analyze' && <AnalyzePage model={model} initialFen={analyzeFen} />}
              {tab === 'history' && (
                <HistoryPage
                  onAnalyzeFen={(fen) => {
                    setAnalyzeFen(fen)
                    setTab('analyze')
                  }}
                />
              )}
              {tab === 'train' && <TrainPage />}
              {tab === 'model' && <ModelPage model={model} onRefresh={refreshModel} />}
            </>
          )}
        </main>
      </div>
    </div>
  )
}

// Màn hình hiển thị khi không gọi được backend.
// Nhắc người dùng chạy server rồi bấm Retry.
function OfflineNotice({ onRetry }: { onRetry: () => void }) {
  return (
    <div className="mx-auto mt-24 max-w-md text-center">
      <div className="mx-auto mb-4 grid h-14 w-14 place-items-center rounded-2xl border border-red-500/30 bg-red-500/10 text-red-300">
        <WifiOff size={24} />
      </div>
      <h2 className="text-lg font-semibold text-white">Backend not reachable</h2>
      <p className="mt-2 text-sm text-slate-400">
        Start the API server, then retry:
      </p>
      {/* Lệnh khởi động backend (mặc định cổng 8001). */}
      <pre className="mt-3 rounded-xl border border-white/10 bg-surface-900/70 px-4 py-3 text-left font-mono text-xs text-brand-300">
        python scripts/serve.py
      </pre>
      <Button variant="primary" className="mt-5" onClick={onRetry}>
        Retry connection
      </Button>
    </div>
  )
}
