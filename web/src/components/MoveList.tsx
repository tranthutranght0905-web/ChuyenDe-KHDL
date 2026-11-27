// Danh sách nước đi dạng bảng 2 cột: Trắng | Đen, kèm số thứ tự nước.
//
// Đầu vào `moves` là mảng SAN theo đúng thứ tự đã đi:
//   ["e4", "e5", "Nf3", "Nc6", ...]
// Mỗi phần tử lẻ là nước của Trắng, phần tử chẵn kế tiếp là nước của Đen.
import { cx } from './ui'

export function MoveList({ moves, className }: { moves: string[]; className?: string }) {
  // Gom từng cặp (Trắng, Đen) thành một dòng có số nước.
  // i = 0 -> nước 1 (Trắng), i = 1 -> nước 1 (Đen), i = 2 -> nước 2 (Trắng)...
  const rows: { n: number; w: string; b?: string }[] = []
  for (let i = 0; i < moves.length; i += 2) {
    rows.push({ n: i / 2 + 1, w: moves[i], b: moves[i + 1] })
  }

  return (
    <div className={cx('scroll-thin overflow-y-auto font-mono text-sm', className)}>
      {/* Chưa có nước nào. */}
      {rows.length === 0 && (
        <p className="px-3 py-4 text-xs text-slate-500">No moves yet.</p>
      )}

      {/* Mỗi dòng: số nước, nước Trắng, nước Đen (có thể trống nếu Trắng vừa đi). */}
      {rows.map((row) => (
        <div
          key={row.n}
          className="flex items-center gap-2 border-b border-white/5 px-3 py-1.5 last:border-0"
        >
          <span className="w-6 shrink-0 text-right text-[11px] text-slate-500">{row.n}.</span>
          <span className="w-16 text-slate-100">{row.w}</span>
          <span className="w-16 text-slate-400">{row.b ?? ''}</span>
        </div>
      ))}
    </div>
  )
}
