// Các hàm định dạng nhỏ dùng chung giữa các trang.
//
// Quy ước quan trọng: mọi "value" trong dự án là đánh giá của MÔ HÌNH
// trong khoảng [-1, 1], theo góc nhìn BÊN ĐANG ĐI:
//     +1  = bên đang đi thắng
//      0  = cân bằng / hoà
//     -1  = bên đang đi thua

/** Định dạng value [-1, 1] kèm dấu, ví dụ "+0.42", "-0.30", "0.00". */
export function formatValue(value: number): string {
  const sign = value > 0 ? '+' : ''
  return `${sign}${value.toFixed(2)}`
}

export type EvalColor = 'white' | 'black' | 'equal'

/**
 * Mô tả value thành nhãn dễ đọc + màu gợi ý.
 *
 * Ngưỡng đang dùng:
 *   |value| < 0.15  -> "Balanced position"
 *   value >  0.6    -> "Winning for the side to move"
 *   0.15..0.6       -> "Better for the side to move"
 *   value < -0.6    -> "Losing for the side to move"
 *   -0.6..-0.15     -> "Worse for the side to move"
 *
 * Lưu ý: "white"/"black" ở đây chỉ là màu hiển thị, KHÔNG phải bên nào
 * đang thắng — nhãn luôn nói rõ "side to move".
 */
export function describeValue(value: number): { label: string; color: EvalColor } {
  if (Math.abs(value) < 0.15) return { label: 'Balanced position', color: 'equal' }
  if (value > 0) {
    return { label: value > 0.6 ? 'Winning for the side to move' : 'Better for the side to move', color: 'white' }
  }
  return { label: value < -0.6 ? 'Losing for the side to move' : 'Worse for the side to move', color: 'black' }
}

/**
 * Đổi value (góc nhìn bên đang đi) thành phần trăm thanh đánh giá dành cho Trắng.
 *
 * Công thức:
 *   whiteValue = value            nếu lượt đi là Trắng
 *   whiteValue = -value           nếu lượt đi là Đen (đảo dấu)
 *   whiteShare = 50 + whiteValue * 50     -> 0..100
 *
 * Ví dụ: value = +0.4, Trắng đi -> 50 + 0.4*50 = 70% (Trắng chiếm 70% thanh).
 * EvalBar sẽ clamp trong 3..97 để luôn còn thấy phần đối phương.
 */
export function whiteShare(value: number, turn: 'white' | 'black'): number {
  const whiteValue = turn === 'white' ? value : -value
  return 50 + whiteValue * 50
}

/**
 * Đổi số byte thành chuỗi dễ đọc: "512 B", "1.5 KB", "17.8 MB", "2.1 GB".
 *
 * Cách làm: tìm luỹ thừa của 1024 lớn nhất không vượt quá `bytes`
 * (Math.log(bytes) / Math.log(1024)), rồi chia tương ứng.
 * Số byte lẻ (đơn vị B) hiển thị 0 chữ số thập phân, đơn vị lớn hơn 1 chữ số.
 */
export function formatBytes(bytes: number): string {
  if (!bytes) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB']
  const i = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)))
  return `${(bytes / 1024 ** i).toFixed(i === 0 ? 0 : 1)} ${units[i]}`
}

/** Định dạng số nguyên có dấu phẩy ngăn cách, ví dụ 985479 -> "985,479". */
export function formatNumber(n: number | null | undefined): string {
  if (n === null || n === undefined) return '—'
  return n.toLocaleString('en-US')
}

/** Đổi tỉ lệ 0..1 thành phần trăm, ví dụ 0.262 -> "26.2%". */
export function formatPercent(x: number, digits = 1): string {
  return `${(x * 100).toFixed(digits)}%`
}
