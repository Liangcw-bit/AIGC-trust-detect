import fs from 'node:fs';

function loadConfig() {
  let key = process.env.TEACHER_API_KEY;
  let base = process.env.TEACHER_BASE_URL || 'https://maas.bit.edu.cn/v1';
  if (!key) {
    const src = fs.readFileSync('try_api.py', 'utf8');
    const m = src.match(/API_KEY\s*=\s*["']([^"']+)["']/);
    if (m) key = m[1];
  }
  if (!key) throw new Error('TEACHER_API_KEY not set and try_api.py key not found');
  return { key, base: base.replace(/\/$/, '') };
}

async function main() {
  const { key, base } = loadConfig();
  console.log('base', base, 'key_len', key.length);
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), 60000);
  const r = await fetch(base + '/models', { headers: { Authorization: 'Bearer ' + key }, signal: ac.signal });
  clearTimeout(timer);
  console.log('status', r.status);
  const text = await r.text();
  console.log(text.slice(0, 20000));
}
main().catch((e) => { console.error('ERR', e); process.exit(1); });
