import { defineConfig } from 'vite';
import vue from '@vitejs/plugin-vue';

const dataMode = process.env.VITE_DATA_MODE === 'fixtures' ? 'fixtures' : 'live';

export default defineConfig({
  define: { __DATA_MODE__: JSON.stringify(dataMode) },
  resolve: {
    alias: dataMode === 'live'
      ? [
          { find: /\.\/fixtures$/, replacement: './fixtures.noop' },
          { find: /\.\/instagram-fixtures$/, replacement: './instagram-fixtures.noop' },
        ]
      : [],
  },
  plugins: [vue()],
  server: {
    port: 5173,
    proxy: { '/api': 'http://localhost:8000' },
  },
  build: { outDir: 'dist', sourcemap: false },
});
