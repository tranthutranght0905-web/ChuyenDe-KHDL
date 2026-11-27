// Thanh đánh giá dọc (evaluation bar) kiểu các trang cờ chuyên nghiệp.
//
// whiteShare = phần trăm (0..100) dành cho Trắng, do hàm whiteShare() tính từ
// value [-1, 1] theo góc nhìn bên đang đi.
//
// Cách vẽ: nền tối; một khối trắng neo ở đáy với chiều cao = whiteShare%.
// Trắng càng chiếm nhiều thanh -> thế cờ càng có lợi cho Trắng.
import { cx } from './ui'

/** Thanh đánh giá dọc: phần trắng dâng từ đáy lên theo `whiteShare`. */
export function EvalBar({ whiteShare, className }: { whiteShare: number; className?: string }) {
  // Kẹp trong [3, 97] để dù thắng/thua tuyệt đối vẫn còn thấy một phần
  // của bên kia (tránh thanh bị đầy 0% hoặc 100% trông như lỗi).
  const clamped = Math.max(3, Math.min(97, whiteShare))
  return (
    <div
      className={cx(
        'relative h-full w-4 overflow-hidden rounded-full border border-white/10 bg-slate-950',
        className,
      )}
      title={`White: ${clamped.toFixed(0)}%`}
    >
      {/* Khối trắng: neo đáy, chiều cao thay đổi có animation 500ms. */}
      <div
        className="absolute bottom-0 left-0 w-full bg-slate-100 transition-[height] duration-500 ease-out"
        style={{ height: `${clamped}%` }}
      />
      {/* Vạch chia giữa thanh (mốc 50%). */}
      <div className="absolute left-0 top-1/2 h-px w-full bg-brand-400/60" />
    </div>
  )
}
