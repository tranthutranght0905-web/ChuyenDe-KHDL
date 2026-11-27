// Điểm khởi động của ứng dụng React.
//
// Luồng:
//   index.html (có <div id="root">)
//        │
//        ▼
//   main.tsx  (file này)  -> createRoot(container).render(<App />)
//        │
//        ▼
//   App.tsx  -> Sidebar + các trang Play / Analyze / Train / Model
//
// index.css import Tailwind + theme màu của dự án.
import { createRoot } from 'react-dom/client'
import App from './App'
import './index.css'

// Tìm phần tử gốc trong index.html; báo lỗi rõ ràng nếu thiếu.
const container = document.getElementById('root')
if (!container) throw new Error('Root element #root not found')

// Lưu ý: cố ý KHÔNG bọc <StrictMode>.
// Ở chế độ dev, StrictMode gọi effect 2 lần; điều này sẽ khiến PlayPage gửi
// 2 request /api/move trùng nhau cho cùng một thế cờ (tốn thời gian + log rối).
createRoot(container).render(<App />)
