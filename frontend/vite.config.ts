import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: 'dist',
    rollupOptions: {
      output: {
        entryFileNames: `copilot-widget.js`,
        chunkFileNames: `copilot-widget.js`,
        assetFileNames: `copilot-widget.[ext]`,
      },
    },
  },
});
