import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  // Relative asset paths so the build works under https://<user>.github.io/<repo>/
  base: './',
  server: {
    // Forward /api calls to the FastAPI backend (uvicorn api.main:app --port 8000)
    proxy: { '/api': 'http://127.0.0.1:8000' },
  },
})
