// SPDX-License-Identifier: Apache-2.0
// Library build: ESM bundle of src/ with three left external (the host
// supplies it — two copies of three in one page break `instanceof` checks and
// double the download). Type declarations come from `tsc -p tsconfig.build.json`.
import { defineConfig } from 'vite';

export default defineConfig({
  publicDir: false,
  build: {
    lib: {
      entry: 'src/index.ts',
      formats: ['es'],
      fileName: () => 'ai3dskin-viewer.js',
    },
    rollupOptions: { external: [/^three(\/.*)?$/] },
    outDir: 'dist',
    emptyOutDir: true,
    sourcemap: true,
  },
});
