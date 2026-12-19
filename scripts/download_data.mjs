import fs from 'node:fs';
import path from 'node:path';
import https from 'node:https';

const url = process.argv[2];
const out = process.argv[3];
if (!url || !out) {
  console.error('usage: node download_data.mjs <url> <outfile>');
  process.exit(2);
}
const tmp = out + '.part';
fs.mkdirSync(path.dirname(out), { recursive: true });
const file = fs.createWriteStream(tmp);
let bytes = 0, lastLog = Date.now(), headers = null;

function get(currentUrl, redirects = 0) {
  https.get(currentUrl, { headers: { 'Accept-Encoding': 'identity', 'User-Agent': 'Mozilla/5.0' } }, (res) => {
    headers = res.headers;
    if (res.statusCode >= 300 && res.statusCode < 400 && res.headers.location) {
      res.resume();
      if (redirects > 5) { console.error('too many redirects'); process.exit(1); }
      return get(new URL(res.headers.location, currentUrl).href, redirects + 1);
    }
    if (res.statusCode !== 200) { console.error('HTTP', res.statusCode, res.headers); process.exit(1); }
    console.log('HTTP 200', 'content-length', res.headers['content-length'], 'encoding', res.headers['content-encoding']);
    res.on('data', (chunk) => {
      bytes += chunk.length;
      file.write(chunk);
      if (Date.now() - lastLog > 10000) {
        console.log('downloaded', bytes, 'bytes');
        lastLog = Date.now();
      }
    });
    res.on('end', () => {
      file.end(() => {
        fs.renameSync(tmp, out);
        console.log('DONE', bytes, 'bytes ->', out);
      });
    });
    res.on('error', (e) => { console.error('stream error', e); process.exit(1); });
    res.on('aborted', () => { console.error('stream aborted'); process.exit(1); });
  }).on('error', (e) => { console.error('request error', e); process.exit(1); });
}
get(url);
