import fs from 'node:fs';
import path from 'node:path';
import https from 'node:https';

const url = process.argv[2];
const out = process.argv[3];
const workers = Number(process.argv[4] || 8);
if (!url || !out) { console.error('usage: node download_ranges.mjs <url> <out> [workers]'); process.exit(2); }

function request(u, headers) {
  return new Promise((resolve, reject) => {
    const req = https.get(u, { headers }, (res) => {
      if (res.statusCode >= 300 && res.statusCode < 400 && res.headers.location) {
        res.resume();
        request(new URL(res.headers.location, u).href, headers).then(resolve, reject);
        return;
      }
      resolve(res);
    });
    req.on('error', reject);
  });
}

function head(u) {
  return new Promise((resolve, reject) => {
    const req = https.request(u, { method: 'HEAD', headers: { 'User-Agent': 'Mozilla/5.0', 'Accept-Encoding': 'identity' } }, (res) => {
      res.resume();
      resolve(res);
    });
    req.on('error', reject);
    req.end();
  });
}

async function main() {
  const h = await head(url);
  if (h.statusCode !== 200) throw new Error('HEAD status ' + h.statusCode);
  const total = Number(h.headers['content-length']);
  console.log('total', total, 'accept-ranges', h.headers['accept-ranges']);
  if (!total) throw new Error('no content-length');
  fs.mkdirSync(path.dirname(out), { recursive: true });
  const tmp = out + '.part';
  const fd = fs.openSync(tmp, 'w');
  fs.ftruncateSync(fd, total);
  const jobs = [];
  const ranges = [];
  for (let i = 0; i < workers; i++) {
    const start = Math.floor(total * i / workers);
    const end = Math.floor(total * (i + 1) / workers) - 1;
    ranges.push({ i, start, end, done: 0 });
  }
  let finished = 0;
  const started = Date.now();
  await Promise.all(ranges.map(async (r) => {
    for (let tries = 0; tries < 5; tries++) {
      let got = 0;
      try {
        await new Promise((resolve, reject) => {
          const req = https.get(url, { headers: { Range: `bytes=${r.start + r.done}-${r.end}`, 'Accept-Encoding': 'identity', 'User-Agent': 'Mozilla/5.0' } }, (res) => {
            if (res.statusCode !== 206) {
              res.resume();
              return reject(new Error('range status ' + res.statusCode));
            }
            res.on('data', (chunk) => {
              if (got + chunk.length > r.end - r.start - r.done + 1) {
                reject(new Error('range overflow'));
                req.destroy();
                return;
              }
              fs.writeSync(fd, chunk, 0, chunk.length, r.start + r.done);
              r.done += chunk.length;
              got += chunk.length;
            });
            res.on('end', () => resolve());
            res.on('error', reject);
            res.on('aborted', () => reject(new Error('aborted')));
          });
          req.on('error', reject);
          req.setTimeout(120000, () => req.destroy(new Error('timeout')));
        });
        if (r.done >= r.end - r.start + 1) break;
        // retry only remaining bytes
      } catch (e) {
        console.error('range', r.i, 'try', tries + 1, String(e.message || e), 'done', r.done, '/', r.end - r.start + 1);
        if (tries === 4) throw e;
        await new Promise((res) => setTimeout(res, 2000));
      }
    }
    finished++;
    console.log('range done', finished, '/', workers, 'slot', r.i, 'bytes', r.done, 'elapsed_s', Math.round((Date.now() - started) / 1000));
  }));
  fs.closeSync(fd);
  fs.renameSync(tmp, out);
  console.log('DONE', total, '->', out);
}
main().catch((e) => { console.error('ERR', e); process.exit(1); });
