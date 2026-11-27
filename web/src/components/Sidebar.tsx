// Thanh điều hướng bên trái: logo, 5 tab và trạng thái model.
import { Activity, Cpu, History, ScanSearch, Swords, type LucideIcon } from 'lucide-react'
import { cx } from './ui'

// 5 tab của ứng dụng. Type này được App.tsx dùng để đảm bảo chỉ chọn tab hợp lệ.
export type Tab = 'play' | 'analyze' | 'history' | 'train' | 'model'

// Cấu hình hiển thị từng mục menu: id tab, nhãn, icon, mô tả ngắn.
const NAV: { id: Tab; label: string; icon: LucideIcon; hint: string }[] = [
  { id: 'play', label: 'Play', icon: Swords, hint: 'Play against the model' },
  { id: 'analyze', label: 'Analyze', icon: ScanSearch, hint: 'Top moves & evaluation' },
  { id: 'history', label: 'History', icon: History, hint: 'Past games & replay' },
  { id: 'train', label: 'Train', icon: Activity, hint: 'Train from PGN data' },
  { id: 'model', label: 'Model', icon: Cpu, hint: 'Checkpoints & info' },
]

export function Sidebar({
  tab,
  onTab,
  modelLoaded,
}: {
  tab: Tab // tab đang chọn
  onTab: (t: Tab) => void // callback khi người dùng bấm tab khác
  modelLoaded: boolean // backend đã nạp checkpoint chưa
}) {
  return (
    <aside className="flex w-64 shrink-0 flex-col border-r border-white/10 bg-surface-900/60 backdrop-blur-xl">
      {/* Logo + tên ứng dụng. */}
      <div className="flex items-center gap-3 px-5 py-5">
        <div className="grid h-10 w-10 place-items-center rounded-xl bg-gradient-to-br from-brand-400 to-brand-600 text-xl shadow-lg shadow-brand-500/20">
          ♞
        </div>
        <div>
          <div className="text-sm font-semibold tracking-tight text-white">
            Deep<span className="text-brand-400">Chess</span>
          </div>
          <div className="text-[11px] text-slate-500">Policy &amp; Value · PyTorch</div>
        </div>
      </div>

      {/* Danh sách tab. Tab đang chọn có nền + viền phát sáng. */}
      <nav className="mt-2 flex flex-1 flex-col gap-1 px-3">
        {NAV.map((item) => {
          const Icon = item.icon
          const active = tab === item.id
          return (
            <button
              key={item.id}
              onClick={() => onTab(item.id)}
              className={cx(
                'group flex items-center gap-3 rounded-xl px-3 py-2.5 text-left text-sm transition-colors',
                active
                  ? 'bg-brand-500/15 text-white ring-1 ring-inset ring-brand-500/30'
                  : 'text-slate-400 hover:bg-white/5 hover:text-slate-100',
              )}
            >
              <Icon
                className={active ? 'text-brand-400' : 'text-slate-500 group-hover:text-slate-300'}
                size={18}
              />
              <span className="flex-1">
                <span className="block font-medium">{item.label}</span>
                <span className="block text-[11px] text-slate-500">{item.hint}</span>
              </span>
            </button>
          )
        })}
      </nav>

      {/* Chân trang: chấm xanh nếu model sẵn sàng, vàng nếu chưa nạp. */}
      <div className="border-t border-white/10 p-4">
        <div className="flex items-center gap-2 text-xs">
          <span
            className={cx(
              'h-2 w-2 rounded-full',
              modelLoaded ? 'bg-brand-400' : 'bg-amber-400',
            )}
          />
          <span className="text-slate-400">
            {modelLoaded ? 'Model ready' : 'No model loaded'}
          </span>
        </div>
      </div>
    </aside>
  )
}
