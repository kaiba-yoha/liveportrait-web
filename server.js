const http = require('http');
const fs = require('fs');
const path = require('path');

const PORT = 8080;
const MIME = {
  '.html': 'text/html',
  '.js':   'application/javascript',
  '.css':  'text/css',
  '.onnx': 'application/octet-stream',
  '.png':  'image/png',
  '.jpg':  'image/jpeg',
  '.wasm': 'application/wasm',
};

const server = http.createServer((req, res) => {
  // Required for SharedArrayBuffer / ort-web WASM threads
  res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
  res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');

  let urlPath = req.url.split('?')[0];
  if (urlPath === '/') urlPath = '/web/index.html';

  const fullPath = path.join(__dirname, urlPath);
  const ext = path.extname(fullPath).toLowerCase();

  fs.stat(fullPath, (err, stat) => {
    if (err || !stat.isFile()) {
      res.writeHead(404); res.end('Not found'); return;
    }
    res.writeHead(200, {
      'Content-Type': MIME[ext] || 'application/octet-stream',
      'Content-Length': stat.size,
      'Cache-Control': 'public, max-age=3600',
    });
    fs.createReadStream(fullPath).pipe(res);
  });
});

server.listen(PORT, () => {
  console.log(`LivePortrait Web running at http://localhost:${PORT}`);
  console.log('Open in a WebGPU-enabled browser (Chrome 113+ / Edge 113+)');
});
