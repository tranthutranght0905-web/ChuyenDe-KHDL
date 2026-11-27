// Bộ component UI nhỏ, dùng lại ở mọi trang.
//
// Các component ở đây chỉ lo hiển thị (presentational): nhận props và render
// Tailwind classes, không gọi API. Nhờ vậy giao diện nhất quán và dễ sửa.
import type { ButtonHTMLAttributes, ReactNode } from 'react'

/**
 * Ghép nhiều class name có điều kiện.
 * Ví dụ: cx('px-3', isActive && 'bg-brand-500', undefined) -> "px-3 bg-brand-500".
 * Giá trị false/null/undefined bị bỏ qua.
 */
export function cx(...parts: Array<string | false | null | undefined>): string {
  return parts.filter(Boolean).join(' ')
}

/** Khung nội dung dạng thẻ kính mờ (class .card định nghĩa trong index.css). */
export function Card({ className, children }: { className?: string; children: ReactNode }) {
  return <div className={cx('card p-5', className)}>{children}</div>
}

/**
 * Tiêu đề của một khu vực: icon (tuỳ chọn) + title + subtitle + phần tử bên phải.
 * Dùng đầu mỗi Card để thống nhất khoảng cách và kiểu chữ.
 */
export function SectionTitle({
  icon,
  title,
  subtitle,
  right,
}: {
  icon?: ReactNode
  title: string
  subtitle?: string
  right?: ReactNode
}) {
  return (
    <div className="mb-4 flex items-start justify-between gap-3">
      <div className="flex items-center gap-2.5">
        {icon && <span className="text-brand-400">{icon}</span>}
        <div>
          <h2 className="text-sm font-semibold tracking-wide text-slate-100">{title}</h2>
          {subtitle && <p className="mt-0.5 text-xs text-slate-400">{subtitle}</p>}
        </div>
      </div>
      {right}
    </div>
  )
}

// Nút bấm với 4 kiểu màu và 2 kích thước.
type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: 'primary' | 'ghost' | 'danger' | 'subtle'
  size?: 'sm' | 'md'
}

export function Button({ variant = 'subtle', size = 'md', className, ...props }: ButtonProps) {
  // Class nền dùng chung cho mọi biến thể.
  const base =
    'inline-flex items-center justify-center gap-2 rounded-lg font-medium transition-colors disabled:opacity-40 disabled:cursor-not-allowed focus:outline-none focus-visible:ring-2 focus-visible:ring-brand-400/60'
  const sizes = { sm: 'px-2.5 py-1.5 text-xs', md: 'px-3.5 py-2 text-sm' }
  const variants = {
    primary: 'bg-brand-500 text-emerald-950 hover:bg-brand-400 shadow-lg shadow-brand-500/20',
    ghost: 'text-slate-300 hover:bg-white/5 hover:text-white',
    subtle: 'border border-white/10 bg-white/5 text-slate-200 hover:bg-white/10',
    danger: 'border border-red-500/30 bg-red-500/10 text-red-300 hover:bg-red-500/20',
  }
  // className từ nơi gọi được ghép CUỐI CÙNG để có thể ghi đè khi cần.
  return <button className={cx(base, sizes[size], variants[variant], className)} {...props} />
}

/**
 * Một ô số liệu: nhãn nhỏ phía trên, giá trị lớn ở giữa, gợi ý nhỏ phía dưới.
 * `accent` tô giá trị bằng màu thương hiệu (dùng cho chỉ số quan trọng).
 */
export function Stat({
  label,
  value,
  hint,
  accent,
}: {
  label: string
  value: ReactNode
  hint?: string
  accent?: boolean
}) {
  return (
    <div className="rounded-xl border border-white/10 bg-white/[0.02] px-3 py-2.5">
      <div className="text-[11px] uppercase tracking-wider text-slate-500">{label}</div>
      <div className={cx('mt-1 font-mono text-lg', accent ? 'text-brand-400' : 'text-slate-100')}>
        {value}
      </div>
      {hint && <div className="mt-0.5 text-[11px] text-slate-500">{hint}</div>}
    </div>
  )
}

/** Nhãn trạng thái nhỏ (bo tròn) với 4 tông màu. */
export function Badge({
  children,
  tone = 'default',
}: {
  children: ReactNode
  tone?: 'default' | 'brand' | 'amber' | 'red'
}) {
  const tones = {
    default: 'border-white/10 bg-white/5 text-slate-300',
    brand: 'border-brand-500/30 bg-brand-500/10 text-brand-300',
    amber: 'border-amber-500/30 bg-amber-500/10 text-amber-300',
    red: 'border-red-500/30 bg-red-500/10 text-red-300',
  }
  return (
    <span
      className={cx(
        'inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium',
        tones[tone],
      )}
    >
      {children}
    </span>
  )
}

/** Vòng xoay loading (dùng animation spin của Tailwind). */
export function Spinner({ className }: { className?: string }) {
  return (
    <span
      className={cx(
        'inline-block h-4 w-4 animate-spin rounded-full border-2 border-white/25 border-t-brand-400',
        className,
      )}
    />
  )
}

/**
 * Nhãn + gợi ý bọc quanh một input/control.
 * Dùng <label> nên click vào nhãn cũng focus được control bên trong.
 */
export function Field({
  label,
  hint,
  children,
}: {
  label: string
  hint?: string
  children: ReactNode
}) {
  return (
    <label className="block">
      <span className="mb-1.5 flex items-baseline justify-between">
        <span className="text-xs font-medium text-slate-300">{label}</span>
        {hint && <span className="text-[11px] text-slate-500">{hint}</span>}
      </span>
      {children}
    </label>
  )
}

// Class dùng chung cho input text/number để các form trông giống nhau.
export const inputClass =
  'w-full rounded-lg border border-white/10 bg-surface-900/70 px-3 py-2 font-mono text-sm text-slate-100 placeholder:text-slate-600 focus:border-brand-400/60 focus:outline-none focus:ring-1 focus:ring-brand-400/40'
