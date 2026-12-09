import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { defineConfig, type Plugin } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

/**
 * Copies AlphaTab's Bravura SMuFL font files into `public/alphatab/font/`
 * so both Vite dev server and production builds serve `/alphatab/font/*`
 * without missing-glyph boxes.
 */
function copyAlphaTabFontsPlugin(): Plugin {
  const copyFonts = () => {
    const srcDir = path.resolve(__dirname, 'node_modules/@coderline/alphatab/dist/font');
    const destDir = path.resolve(__dirname, 'public/alphatab/font');
    if (!fs.existsSync(srcDir)) return;
    fs.mkdirSync(destDir, { recursive: true });
    for (const file of fs.readdirSync(srcDir)) {
      const src = path.join(srcDir, file);
      const dest = path.join(destDir, file);
      if (!fs.statSync(src).isFile()) continue;
      if (!fs.existsSync(dest) || fs.statSync(src).size !== fs.statSync(dest).size) {
        fs.copyFileSync(src, dest);
      }
    }
  };

  return {
    name: 'tab-studio-copy-alphatab-fonts',
    buildStart() {
      copyFonts();
    },
    configureServer() {
      copyFonts();
    },
  };
}

export default defineConfig({
  plugins: [react(), tailwindcss(), copyAlphaTabFontsPlugin()],
  server: {
    host: '127.0.0.1',
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./src/test/setup.ts'],
    css: false,
  },
});
