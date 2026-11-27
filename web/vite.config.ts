// Cấu hình Vite cho frontend React.
//
// ============================================================================
// HAI CHẾ ĐỘ CHẠY
// ============================================================================
// 1) Dev:   cd web && npm run dev
//      - Vite chạy ở http://localhost:5173
//      - Mọi request "/api/..." được PROXY sang backend FastAPI ở cổng 8001
//        (xem mục server.proxy bên dưới). Nhờ vậy frontend chỉ cần fetch
//        đường dẫn tương đối, không lo CORS.
//
// 2) Build: cd web && npm run build
//      - Kết quả tĩnh nằm trong web/dist/
//      - Chạy `python scripts/serve.py`: FastAPI phục vụ luôn web/dist tại "/"
//        nên chỉ cần một cổng 8001 cho cả API và giao diện.
// ============================================================================
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// Dev server proxy /api sang FastAPI để frontend dùng request same-origin
// trong cả lúc phát triển và lúc đã build.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173, // cổng dev server của Vite
    proxy: {
      // Chuyển tiếp /api/* tới backend (scripts/serve.py mặc định cổng 8001).
      '/api': { target: 'http://127.0.0.1:8001', changeOrigin: true },
    },
  },
  build: {
    outDir: 'dist', // thư mục FastAPI sẽ mount làm giao diện tĩnh
    sourcemap: false, // không tạo source map cho bản production
  },
})
