// SPDX-License-Identifier: Apache-2.0
// Demo app. Run outputs are served at /sample/ from either
//   - viewer/public/sample/ (git-ignored), or
//   - the folder named by VIEWER_SAMPLE_DIR, e.g.
//       VIEWER_SAMPLE_DIR=/path/to/run-output npm run demo
//     then open  /?manifest=/sample/viewer_manifest.json
// The env var exists so a run output never has to be copied into this repo:
// it is a picture of a real person's face.
import fs from 'node:fs';
import path from 'node:path';
import type { IncomingMessage, ServerResponse } from 'node:http';
import { defineConfig, type Plugin } from 'vite';

const MIME: Record<string, string> = {
  '.json': 'application/json',
  '.glb': 'model/gltf-binary',
  '.gltf': 'model/gltf+json',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.webp': 'image/webp',
  '.ktx2': 'image/ktx2',
  '.bin': 'application/octet-stream',
};

function serveSampleDir(): Plugin {
  const dir = process.env.VIEWER_SAMPLE_DIR ? path.resolve(process.env.VIEWER_SAMPLE_DIR) : null;
  const handler = (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    if (!dir || !req.url) return next();
    const rel = decodeURIComponent(req.url.split('?')[0]);
    const file = path.resolve(dir, '.' + rel);
    // Never serve outside the named folder.
    if (!file.startsWith(dir + path.sep) || !fs.existsSync(file) || !fs.statSync(file).isFile()) {
      return next();
    }
    res.setHeader('Content-Type', MIME[path.extname(file).toLowerCase()] ?? 'application/octet-stream');
    fs.createReadStream(file).pipe(res);
  };
  return {
    name: 'ai3dskin-sample-dir',
    configureServer(server) { server.middlewares.use('/sample', handler); },
    configurePreviewServer(server) { server.middlewares.use('/sample', handler); },
  };
}

export default defineConfig({
  root: 'demo',
  publicDir: path.resolve(__dirname, 'public'),
  plugins: [serveSampleDir()],
  build: {
    outDir: path.resolve(__dirname, 'dist-demo'),
    emptyOutDir: true,
    // The demo bundles all of three (~600 kB); splitting it buys nothing here.
    chunkSizeWarningLimit: 1000,
  },
});
