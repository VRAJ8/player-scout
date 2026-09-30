import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// In dev, /api goes to FastAPI (uvicorn api.main:app on :8000). In production
// FastAPI serves the built app from web/dist, so the paths are the same.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { '/api': 'http://127.0.0.1:8000' },
  },
})
