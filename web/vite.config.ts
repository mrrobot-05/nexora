import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The SPA talks only to the FastAPI service. In development Vite proxies the
// two public paths to the backend so the browser sees a single origin and no
// CORS configuration is needed.
const proxy = {
  '/api': {
    target: 'http://127.0.0.1:8000',
    changeOrigin: true,
  },
  '/health': {
    target: 'http://127.0.0.1:8000',
    changeOrigin: true,
  },
}

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy,
  },
  preview: {
    port: 4173,
    proxy,
  },
})
