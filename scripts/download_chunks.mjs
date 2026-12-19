import fs from 'node:fs';
import path from 'node:path';

const url = process.argv[2];
const out = process.argv[3];
const chunkSize = Number(process.argv[4] || 1048576);
const concurrency = Number(process.argv[5] || 8);
if (!url || !out) { console.error('usage: node download_chunks.mjs <url> <out> [chunkSize] [concurrency]'); process.exit(2); }

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function fetchRange(start, end) {
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), 120000);
  try {
    const r = await fetch(url, { headers: { Range: `bytes=${start}-${end}`, 'Accept-Encoding': 'identity', 'User-Agent': 'Mozilla/5.0' }, signal: ac.signal });
    if (r.status !== 206) {
      await r.arrayBuffer().catch(() => {});
      throw new Error(`status ${r.status}`);
    }
    const cr = r.headers.get('content-range') || '';
    const total = Number((cr.match(/\/(\d+)$/) || [])[1] || 0);
    const b = Buffer.from(await r.arrayBuffer());
    if (b.length !== end - start + 1) throw new Error(`length ${b.length} != ${end - start + 1}`);
    return { b, total };
  } finally {
    clearTimeout(timer);
  }
}

async function main() {
  // Probe total and verify range support.
  let probe = null;
  for (let i = 0; i < 10; i++) {
    try { probe = await fetchRange(0, 0); break; } catch (e) { console.error('probe attempt', i + 1, String(e.message || e)); await sleep(2000); }
  }
  if (!probe) throw new Error('probe failed');
  const total = probe.total;
  console.log('total', total, 'chunk', chunkSize, 'concurrency', concurrency);
  fs.mkdirSync(path.dirname(out), { recursive: true });
  const tmp = out + '.part';
  const fd = fs.openSync(tmp, 'w');
  fs.ftruncateSync(fd, total);
  fs.writeSync(fd, probe.b, 0, probe.b.length, 0);
  const chunks = [];
  for (let start = 0; start < total; start += chunkSize) chunks.push({ start, end: Math.min(total - 1, start + chunkSize - 1), done: start === 0 });
  let next = 0, completed = 1, failed = 0;
  const started = Date.now();
  async function worker() {
    while (true) {
      const idx = next++;
      if (idx >= chunks.length) return;
      const c = chunks[idx];
      for (let attempt = 1; attempt <= 12; attempt++) {
        try {
          const { b } = await fetchRange(c.start, c.end);
          fs.writeSync(fd, b, 0, b.length, c.start);
          completed++;
          if (completed % 5 === 0 || completed === chunks.length) console.log('chunks', completed, '/', chunks.length, 'elapsed_s', Math.round((Date.now() - started) / 1000));
          break;
        } catch (e) {
          if (attempt === 12) { failed++; console.error('chunk FAILED', c.start, c.end, String(e.message || e)); return; }
          console.error('chunk retry', c.start, attempt, String(e.message || e));
          await sleep(1000 * attempt);
        }
      }
    }
  }
  await Promise.all(Array.from({ length: concurrency }, worker));
  fs.closeSync(fd);
  if (failed) { console.error('failed chunks', failed); process.exit(1); }
  fs.renameSync(tmp, out);
  console.log('DONE', total, '->', out);
}
main().catch((e) => { console.error('ERR', e); process.exit(1); });
