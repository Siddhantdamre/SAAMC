// Minimal static server for docs/ (the demo page loads ES modules and results/bench.json).
// Usage: npm run demo   (PORT=xxxx to change the port)
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(fileURLToPath(new URL('../docs/', import.meta.url)));
const types = { '.html': 'text/html', '.mjs': 'text/javascript', '.js': 'text/javascript', '.json': 'application/json', '.css': 'text/css' };
const port = +process.env.PORT || 8080;

createServer(async (req, res) => {
  const rel = decodeURIComponent(new URL(req.url, 'http://localhost').pathname);
  let file = resolve(join(root, rel));
  if (file !== root && !file.startsWith(root + sep)) { res.writeHead(403).end(); return; }
  if (rel.endsWith('/')) file = join(file, 'index.html');
  try {
    const body = await readFile(file);
    res.writeHead(200, { 'content-type': types[extname(file)] || 'application/octet-stream' }).end(body);
  } catch { res.writeHead(404).end('not found'); }
}).listen(port, () => console.log(`SAAMC demo on http://localhost:${port}`));
