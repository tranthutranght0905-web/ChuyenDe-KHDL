// Các hàm bọc thư viện chess.js dùng chung.
//
// chess.js giữ luật cờ ở phía client: kiểm tra nước hợp lệ, chiếu tướng,
// kết thúc ván, lịch sử nước đi... Nhờ vậy UI phản hồi tức thì mà không cần
// gọi backend cho mỗi thao tác kéo thả.
import { Chess, type Move, type Square } from 'chess.js'

/**
 * Thử đi nước from→to trên `game`. Tự động phong Hậu nếu là tốt đi đến hàng cuối.
 *
 * Trả về đối tượng Move nếu hợp lệ, null nếu nước sai luật.
 * Hàm KHÔNG ném lỗi ra ngoài: chess.js ném exception khi nước không hợp lệ,
 * ta bắt lại và trả null để nơi gọi chỉ cần kiểm tra truthy.
 */
export function tryMove(game: Chess, from: string, to: string): Move | null {
  // Quân đang đứng ở ô xuất phát (có thể undefined nếu ô trống).
  const piece = game.get(from as Square)

  // Ô đích nằm ở hàng 1 hoặc hàng 8 -> có thể là phong cấp.
  const toLastRank = to[1] === '8' || to[1] === '1'

  // Chỉ phong cấp khi quân đi là Tốt ('p') và đến hàng cuối; UI luôn chọn Hậu.
  const promotion = piece?.type === 'p' && toLastRank ? 'q' : undefined
  try {
    return game.move({ from, to, promotion })
  } catch {
    return null // nước sai luật
  }
}

/**
 * Áp một nước dạng UCI (do backend trả về) lên bàn cờ client.
 *
 * UCI có dạng "e2e4" hoặc "e7e8q" (5 ký tự khi phong cấp):
 *   ký tự 0-1 = ô đi, 2-3 = ô đến, 4 = quân phong cấp (nếu có).
 *
 * Trả Move nếu hợp lệ, null nếu không.
 */
export function applyUci(game: Chess, uci: string): Move | null {
  try {
    return game.move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] })
  } catch {
    return null
  }
}

/**
 * Sinh câu mô tả trạng thái ván cờ bằng tiếng Anh để hiển thị trên UI.
 *
 * Thứ tự kiểm tra quan trọng: các điều kiện kết thúc ván phải xét trước
 * "đang chiếu tướng" / "lượt ai đi".
 */
export function gameStatus(game: Chess): string {
  if (game.isCheckmate()) {
    // Chiếu bí: bên ĐANG ĐI là bên bị chiếu bí -> bên kia thắng.
    return game.turn() === 'w' ? 'Checkmate — Black wins' : 'Checkmate — White wins'
  }
  if (game.isStalemate()) return 'Draw — stalemate' // hết nước đi nhưng không bị chiếu
  if (game.isInsufficientMaterial()) return 'Draw — insufficient material' // không đủ quân để chiếu bí
  if (game.isThreefoldRepetition()) return 'Draw — threefold repetition' // lặp thế 3 lần
  if (game.isDrawByFiftyMoves()) return 'Draw — fifty-move rule' // 50 nước không ăn quân/không đi tốt
  if (game.isDraw()) return 'Draw'
  if (game.inCheck()) return game.turn() === 'w' ? 'White is in check' : 'Black is in check'
  return game.turn() === 'w' ? 'White to move' : 'Black to move'
}

/** Tìm ô đang đứng của Vua màu `color` ('w' hoặc 'b'); null nếu không thấy. */
export function kingSquare(game: Chess, color: 'w' | 'b'): string | null {
  // game.board() trả ma trận 8x8 (hàng 0 = hàng 8), mỗi ô là quân hoặc null.
  for (const row of game.board()) {
    for (const cell of row) {
      if (cell && cell.type === 'k' && cell.color === color) return cell.square
    }
  }
  return null
}

/**
 * Nếu bên đang đi đang bị chiếu, trả về ô của Vua bị chiếu (để tô đỏ trên bàn).
 * Ngược lại trả null.
 */
export function inCheckSquare(game: Chess): string | null {
  if (!game.inCheck()) return null
  return kingSquare(game, game.turn())
}
