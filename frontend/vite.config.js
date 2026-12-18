import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  devtools: {
    apply: 'serve',
  },
  plugins: [react()],
  build: {
    rollupOptions: {
      // Two pages: the Syneca studio + image search (index.html) and LedgerLens (ledgerlens.html).
      // Separate pages keep their stylesheets from overriding each other.
      input: { main: 'index.html', ledgerlens: 'ledgerlens.html' },
    },
  },
  server: {
    proxy: {
      '/api': {
        // Backend address; override with API_URL=http://127.0.0.1:8010 npm run dev
        target: process.env.API_URL || 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
})
