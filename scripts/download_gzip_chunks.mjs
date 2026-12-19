import fs from 'node:fs';
import path from 'node:path';
import https from 'node:https';
import zlib from 'node:zlib';

const url = process.argv[2];
const out = process.argv[3];
const chunkSize = Number(process.argv[4] || 524288);
const concurrency = Number(process.argv[5] || 6);
if (!url || !out) { console.error('usage: node download_gzip_chunks.mjs <url> <out> [chunkSize] [concurrency]'); process.exit(2); }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function rangeRequest(currentUrl, start, end, redirects = 0) {
  return new Promise((resolve, reject) => {
    const req = https.get(currentUrl, {
      headers: {
        Range: `bytes=${start}-${end}`,
        'Accept-Encoding': 'gzip',
        'User-Agent': 'Mozilla/5.0'
      }
    }, (res) => {
      if (res.statusCode >= 300 && res.statusCode < 400 && res.headers.location) {
        res.resume();
        if (redirects > 5) return reject(new Error('too many redirects'));
        return rangeRequest(new URL(res.headers.location, currentUrl).href, start, end, redirects + 1).then(resolve, reject);
      }
      if (res.statusCode !== 206) {
        res.resume();
        return reject(new Error(`status ${res.statusCode}`));
      }
      const cr = res.headers['content-range'] || '';
      const total = Number((cr.match(/\/(\d+)$/) || [])[1] || 0);
      const expected = end - start + 1;
      const bufs = [];
      let n = 0;
      res.on('data', (c) => {
        bufs.push(c);
        n += c.length;
        if (n > expected + 16) {
          req.destroy(new Error(`overflow ${n} > ${expected}`));
        }
      });
      res.on('error', reject);
      res.on('aborted', () => reject(new Error('aborted')));
      res.on('end', () => {
        if (n !== expected) return reject(new Error(`length ${n} != ${expected}`));
        resolve({ b: Buffer.concat(bufs, n), total });
      });
    });
    req.on('error', reject);
    req.setTimeout(90000, () => req.destroy(new Error('timeout')));
  });
}

async function main() {
  let probe = null;
  for (let i = 0; i < 10; i++) {
    try { probe = await rangeRequest(url, 0, 0); break; }
    catch (e) { console.error('probe attempt', i + 1, String(e.message || e)); await sleep(2000); }
  }
  if (!probe) throw new Error('probe failed');
  const total = probe.total;
  console.log('compressed total', total, 'chunk', chunkSize, 'concurrency', concurrency);
  fs.mkdirSync(path.dirname(out), { recursive: true });
  const tmp = out + '.gz.part';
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
      for (let attempt = 1; attempt <= 10; attempt++) {
        try {
          const { b } = await rangeRequest(url, c.start, c.end);
          fs.writeSync(fd, b, 0, b.length, c.start);
          completed++;
          if (completed % 3 === 0 || completed === chunks.length) console.log('chunks', completed, '/', chunks.length, 'elapsed_s', Math.round((Date.now() - started) / 1000));
          break;
        } catch (e) {
          if (attempt === 10) { failed++; console.error('chunk FAILED', c.start, String(e.message || e)); return; }
          console.error('chunk retry', c.start, attempt, String(e.message || e));
          await sleep(1000 * Math.min(attempt, 5));
        }
      }
    }
  }
  await Promise.all(Array.from({ length: concurrency }, worker));
  fs.closeSync(fd);
  if (failed) { console.error('failed chunks', failed); process.exit(1); }
  const gz = fs.readFileSync(tmp);
  const json = zlib.gunzipSync(gz);
  fs.writeFileSync(out, json);
  console.log('DONE compressed', total, 'uncompressed', json.length, '->', out);
}
main().catch((e) => { console.error('ERR', e); process.exit(1); });
