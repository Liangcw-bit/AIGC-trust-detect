import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';

const ROOT = process.cwd();
const D = path.join(ROOT, 'p6', 'data');
const OUT = path.join(ROOT, 'p6', 'data', 'samples');
fs.mkdirSync(OUT, { recursive: true });
const sha = (s) => crypto.createHash('sha256').update(s).digest('hex');
const key = (salt, id) => sha(`p6-sample-v1:${salt}:${id}`);

const texts = fs.readFileSync(path.join(D, 'texts.jsonl'), 'utf8').trim().split('\n').map(JSON.parse);
const groups = fs.readFileSync(path.join(D, 'groups.jsonl'), 'utf8').trim().split('\n').map(JSON.parse);
const byId = new Map(texts.map((t) => [t.text_id, t]));
const byGroupLang = new Map();
for (const t of texts) {
  const k = `${t.language}|${t.split}|${t.group_id}`;
  if (!byGroupLang.has(k)) byGroupLang.set(k, []);
  byGroupLang.get(k).push(t);
}
const langs = [...new Set(groups.map((g) => g.language))].sort();

function lgtFor(group, salt) {
  const arr = byGroupLang.get(`${group.language}|${group.split}|${group.group_id}`).filter((t) => t.side === 'LGT')
    .sort((a, b) => key(salt, a.text_id).localeCompare(key(salt, b.text_id)));
  return arr[0];
}

const used = new Set();
function pickGroups(lang, split, salt, n) {
  const gl = groups.filter((g) => g.language === lang && g.split === split && !used.has(g.group_id))
    .sort((a, b) => key(salt, a.group_id).localeCompare(key(salt, b.group_id)));
  if (gl.length < n) throw new Error(`not enough groups ${lang} ${split}: ${gl.length} < ${n}`);
  const chosen = gl.slice(0, n);
  chosen.forEach((g) => used.add(g.group_id));
  return chosen;
}
function takePair(g, salt, sample) {
  const h = byId.get(g.hwt_text_id);
  const l = lgtFor(g, salt);
  sample.push(h, l);
}

// E1 pilot: 25 groups/lang, HWT+one LGT = 50 texts/lang.
const e1 = [];
for (const lang of langs) {
  for (const g of pickGroups(lang, 'train', 'E1', 25)) takePair(g, 'E1-lgt', e1);
}

// E2 prompt/model dev: 50 disjoint groups/lang.
const e2 = [];
for (const lang of langs) {
  for (const g of pickGroups(lang, 'train', 'E2', 50)) takePair(g, 'E2-lgt', e2);
}

// E5 attribute subset: 150 disjoint groups/lang (HWT+one LGT) = 300/lang.
const e5 = [];
for (const lang of langs) {
  for (const g of pickGroups(lang, 'train', 'E5', 150)) takePair(g, 'E5-lgt', e5);
}

// E3 validation: all 150 val groups/lang; one LGT per HWT group = 300/lang.
const e3 = [];
for (const lang of langs) {
  for (const g of groups.filter((x) => x.language === lang && x.split === 'val').sort((a, b) => key('E3', a.group_id).localeCompare(key('E3', b.group_id)))) {
    takePair(g, 'E3-lgt', e3);
  }
}

function save(name, sample, meta) {
  const rows = sample.map((t) => ({
    text_id: t.text_id, group_id: t.group_id, language: t.language, split: t.split,
    side: t.side, y_true: t.y_true, n_chars: t.n_chars,
    record_ids: t.record_ids, text: t.text
  }));
  fs.writeFileSync(path.join(OUT, name), JSON.stringify({ ...meta, n: rows.length, rows }, null, 2) + '\n');
  console.log(name, rows.length, meta.counts);
}
function counts(rows) {
  const c = {};
  for (const t of rows) {
    c[t.language] ??= { HWT: 0, LGT: 0 };
    c[t.language][t.side]++;
  }
  return c;
}

save('sample_e1.json', e1, { phase: 'E1_pilot', seed: 2026, sampling: '25 train groups/lang; one HWT + one LGT per group', counts: counts(e1) });
save('sample_e2.json', e2, { phase: 'E2_dev', seed: 2027, sampling: '50 train groups/lang disjoint from E1; one HWT + one LGT per group', counts: counts(e2) });
save('sample_e3.json', e3, { phase: 'E3_teacher_val', seed: 2026, sampling: 'all 150 val groups/lang; one HWT + one LGT per group', counts: counts(e3) });
save('sample_e5.json', e5, { phase: 'E5_attrs', seed: 2028, sampling: '150 train groups/lang disjoint from E1/E2; one HWT + one LGT per group', counts: counts(e5) });

// Ensure E1/E2/E5 group disjointness.
const g1 = new Set(e1.map((t) => t.group_id)), g2 = new Set(e2.map((t) => t.group_id)), g5 = new Set(e5.map((t) => t.group_id));
const inter = (a, b) => [...a].filter((x) => b.has(x)).length;
console.log('group overlap E1-E2', inter(g1, g2), 'E1-E5', inter(g1, g5), 'E2-E5', inter(g2, g5));
console.log('val/HWT counts E3', counts(e3));
