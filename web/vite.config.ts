import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The site is static: it loads /data/*.json (scripts/export_site.py writes
// them into public/) and searches in the browser. No API.
export default defineConfig({
  plugins: [react()],
  // The write-up page renders docs/player-or-team.md, outside web/.
  server: { fs: { allow: ['.', '../docs'] } },
})
