// Bàn cờ hiển thị (và cho phép kéo thả quân) dựa trên react-chessboard.
//
// Component này KHÔNG giữ luật cờ; nó chỉ:
//   - vẽ thế cờ từ FEN,
//   - tô màu nước đi gần nhất và ô Vua đang bị chiếu,
//   - vẽ mũi tên gợi ý (top nước đi),
//   - báo sự kiện kéo thả lên component cha qua onDrop.
import type { CSSProperties } from 'react'
import { Chessboard } from 'react-chessboard'

// Mũi tên trên bàn: from/to là tên ô ("e2"), color là mã CSS.
export type BoardArrow = { from: string; to: string; color: string }

type BoardPanelProps = {
  fen: string // thế cờ hiện tại
  orientation?: 'white' | 'black' // hướng nhìn bàn cờ
  onDrop?: (from: string, to: string) => boolean // trả true nếu nước đi được chấp nhận
  interactive?: boolean // false = khoá kéo thả (đang suy nghĩ / ván kết thúc)
  arrows?: BoardArrow[]
  lastMove?: { from: string; to: string } | null
  checkSquare?: string | null // ô Vua đang bị chiếu (tô đỏ)
}

export function BoardPanel({
  fen,
  orientation = 'white',
  onDrop,
  interactive = true,
  arrows = [],
  lastMove = null,
  checkSquare = null,
}: BoardPanelProps) {
  // squareStyles: map tên ô -> CSS tuỳ chỉnh cho ô đó.
  const squareStyles: Record<string, CSSProperties> = {}

  // Tô xanh lá nhạt cho nước đi gần nhất: ô đi đậm nhạt hơn ô đến.
  if (lastMove) {
    squareStyles[lastMove.from] = { background: 'rgba(52, 211, 153, 0.26)' }
    squareStyles[lastMove.to] = { background: 'rgba(52, 211, 153, 0.4)' }
  }

  // Tô đỏ hình tròn mờ cho ô Vua đang bị chiếu.
  if (checkSquare) {
    squareStyles[checkSquare] = {
      background:
        'radial-gradient(circle, rgba(248,113,113,0.95) 0%, rgba(248,113,113,0.4) 55%, transparent 74%)',
    }
  }

  return (
    <div className="w-full">
      <Chessboard
        options={{
          id: 'chess-ai-board',
          position: fen,
          boardOrientation: orientation,

          // Chỉ cho kéo khi component cha cho phép.
          allowDragging: interactive,

          // Khi thả quân: chuyển (from, to) lên cha.
          // targetSquare = null nếu thả ra ngoài bàn -> trả false (huỷ nước).
          onPieceDrop: ({ sourceSquare, targetSquare }) =>
            targetSquare && onDrop ? onDrop(sourceSquare, targetSquare) : false,

          squareStyles,

          // react-chessboard dùng {startSquare, endSquare, color},
          // còn BoardArrow của ta dùng {from, to, color} -> đổi tên tại đây.
          arrows: arrows.map((a) => ({ startSquare: a.from, endSquare: a.to, color: a.color })),

          animationDurationInMs: 180,

          // Bo góc + đổ bóng cho bàn cờ.
          boardStyle: {
            borderRadius: '14px',
            overflow: 'hidden',
            boxShadow:
              '0 24px 60px -24px rgba(0,0,0,0.85), 0 0 0 1px rgba(255,255,255,0.06)',
          },

          // Bảng màu bàn cờ (xanh rêu / kem).
          darkSquareStyle: { backgroundColor: '#4a6f43' },
          lightSquareStyle: { backgroundColor: '#e9edd2' },
          darkSquareNotationStyle: { color: '#e9edd2' },
          lightSquareNotationStyle: { color: '#4a6f43' },

          // Khi kéo quân qua một ô, viền sáng ô đó lên.
          dropSquareStyle: { boxShadow: 'inset 0 0 0 3px rgba(52,211,153,0.7)' },
        }}
      />
    </div>
  )
}
