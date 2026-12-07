// Bàn cờ hiển thị (hỗ trợ cả kéo thả lẫn ấn chọn quân hiện nước đi hợp lệ)
// dựa trên react-chessboard + chess.js.
import { Chess, type Square } from 'chess.js'
import { type CSSProperties, useEffect, useMemo, useState } from 'react'
import { Chessboard } from 'react-chessboard'

// Mũi tên trên bàn: from/to là tên ô ("e2"), color là mã CSS.
export type BoardArrow = { from: string; to: string; color: string }

type BoardPanelProps = {
  fen: string // thế cờ hiện tại
  orientation?: 'white' | 'black' // hướng nhìn bàn cờ
  onDrop?: (from: string, to: string) => boolean // trả true nếu nước đi được chấp nhận
  interactive?: boolean // false = khoá tương tác (đang suy nghĩ / ván kết thúc)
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
  // Ô quân cờ đang được người chơi bấm chọn để xem các nước đi hợp lệ.
  const [selectedSquare, setSelectedSquare] = useState<string | null>(null)

  // Xoá ô đang chọn mỗi khi thế cờ thay đổi hoặc bàn cờ bị khoá.
  useEffect(() => {
    setSelectedSquare(null)
  }, [fen, interactive])

  // Dựng đối tượng Chess tạm từ FEN để tra cứu danh sách nước đi hợp lệ.
  const chess = useMemo(() => {
    try {
      return new Chess(fen)
    } catch {
      return null
    }
  }, [fen])

  // Danh sách nước đi hợp lệ xuất phát từ `selectedSquare`.
  const legalMoves = useMemo(() => {
    if (!interactive || !chess || !selectedSquare) return []
    try {
      return chess.moves({ square: selectedSquare as Square, verbose: true })
    } catch {
      return []
    }
  }, [interactive, chess, selectedSquare])

  const legalTargetSet = useMemo(() => new Set(legalMoves.map((m) => m.to as string)), [legalMoves])

  function handleSquareClick(square: string) {
    if (!interactive || !onDrop || !chess) return

    // Nếu đang chọn một quân và bấm đúng ô đích hợp lệ -> đi nước đó ngay!
    if (selectedSquare) {
      if (square === selectedSquare) {
        setSelectedSquare(null)
        return
      }
      if (legalTargetSet.has(square)) {
        const moved = onDrop(selectedSquare, square)
        if (moved) {
          setSelectedSquare(null)
          return
        }
      }
    }

    // Nếu bấm vào quân cờ thuộc phe đang tới lượt đi -> chọn quân đó để hiện nước đi hợp lệ.
    const piece = chess.get(square as Square)
    if (piece && piece.color === chess.turn()) {
      setSelectedSquare(square)
    } else {
      setSelectedSquare(null)
    }
  }

  // squareStyles: map tên ô -> CSS tuỳ chỉnh cho ô đó.
  const squareStyles: Record<string, CSSProperties> = {}

  // Tô xanh lá nhạt cho nước đi gần nhất: ô đi nhạt hơn ô đến.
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

  // Tô sáng ô quân cờ đang được bấm chọn.
  if (selectedSquare && interactive) {
    squareStyles[selectedSquare] = {
      ...squareStyles[selectedSquare],
      background: 'rgba(250, 204, 21, 0.45)',
      boxShadow: 'inset 0 0 0 2px rgba(250, 204, 21, 0.9)',
    }

    // Vẽ chấm tròn (ô trống) hoặc vòng đỏ (ô có quân địch có thể ăn) cho từng nước đi hợp lệ.
    for (const move of legalMoves) {
      const target = move.to as string
      const isCapture = Boolean(move.captured)
      squareStyles[target] = {
        ...squareStyles[target],
        background: isCapture
          ? 'radial-gradient(circle, transparent 58%, rgba(239, 68, 68, 0.72) 60%, rgba(239, 68, 68, 0.72) 76%, transparent 78%)'
          : 'radial-gradient(circle, rgba(15, 23, 42, 0.36) 22%, transparent 25%)',
        cursor: 'pointer',
      }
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

          // Bấm vào ô / quân cờ: hiện nước đi hợp lệ hoặc đi quân tới ô hợp lệ vừa bấm.
          onSquareClick: ({ square }) => handleSquareClick(square),

          // Khi bắt đầu kéo quân: cũng tự hiện các ô nước đi hợp lệ cho trực quan.
          onPieceDrag: ({ square }) => {
            if (interactive && square) setSelectedSquare(square)
          },
          onPieceDragCancel: () => setSelectedSquare(null),

          // Khi thả quân: chuyển (from, to) lên cha.
          // targetSquare = null nếu thả ra ngoài bàn -> trả false (huỷ nước).
          onPieceDrop: ({ sourceSquare, targetSquare }) => {
            setSelectedSquare(null)
            return targetSquare && onDrop ? onDrop(sourceSquare, targetSquare) : false
          },

          squareStyles,

          // react-chessboard dùng {startSquare, endSquare, color},
          // còn BoardArrow của ta dùng {from, to, color} -> đổi tên tại đây.
          arrows: arrows.map((a) => ({ startSquare: a.from, endSquare: a.to, color: a.color })),

          animationDurationInMs: 60,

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
