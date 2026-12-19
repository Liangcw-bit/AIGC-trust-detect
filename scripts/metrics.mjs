export function quantile(arr, q) {
  if (!arr.length) return null;
  const a = [...arr].sort((x, y) => x - y);
  const pos = (a.length - 1) * q;
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  if (lo === hi) return a[lo];
  return a[lo] * (hi - pos) + a[hi] * (pos - lo);
}
export function mean(arr) { return arr.length ? arr.reduce((s, x) => s + x, 0) / arr.length : null; }
export function round(x, n = 4) { return x == null || !Number.isFinite(x) ? null : Number(x.toFixed(n)); }

export function binaryMetrics(yTrue, yPred) {
  let tp = 0, fp = 0, tn = 0, fn = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const y = Number(yTrue[i]), p = Number(yPred[i]);
    if (y === 1 && p === 1) tp++;
    else if (y === 0 && p === 1) fp++;
    else if (y === 0 && p === 0) tn++;
    else if (y === 1 && p === 0) fn++;
  }
  const pr = (a, b) => (a + b) ? a / (a + b) : 0;
  const f1 = (a, b) => (2 * a * b) ? (2 * a * b) / (a + b) : 0;
  const p1 = pr(tp, fp), r1 = pr(tp, fn), f1_1 = f1(p1, r1);
  const p0 = pr(tn, fn), r0 = pr(tn, fp), f1_0 = f1(p0, r0);
  const n = yTrue.length;
  return {
    n, tp, fp, tn, fn,
    precision_1: round(p1), recall_1: round(r1), f1_1: round(f1_1),
    precision_0: round(p0), recall_0: round(r0), f1_0: round(f1_0),
    macro_f1: round((f1_1 + f1_0) / 2),
    accuracy: round(n ? (tp + tn) / n : 0),
    balanced_accuracy: round((r1 + r0) / 2)
  };
}

export function rocAuc(yTrue, scores) {
  const pairs = yTrue.map((y, i) => ({ y: Number(y), s: Number(scores[i]) }));
  const pos = pairs.filter((p) => p.y === 1), neg = pairs.filter((p) => p.y === 0);
  if (!pos.length || !neg.length) return null;
  let wins = 0;
  for (const p of pos) for (const n of neg) wins += p.s > n.s ? 1 : p.s === n.s ? 0.5 : 0;
  return round(wins / (pos.length * neg.length));
}

export function brierScore(yTrue, probs) {
  let s = 0;
  for (let i = 0; i < yTrue.length; i++) s += (Number(probs[i]) - Number(yTrue[i])) ** 2;
  return yTrue.length ? round(s / yTrue.length) : null;
}

export function ece(yTrue, probs, bins = 10) {
  const buckets = Array.from({ length: bins }, () => ({ n: 0, conf: 0, acc: 0 }));
  for (let i = 0; i < yTrue.length; i++) {
    const p = Math.min(1, Math.max(0, Number(probs[i])));
    const b = Math.min(bins - 1, Math.floor(p * bins));
    buckets[b].n++; buckets[b].conf += p; buckets[b].acc += Number(yTrue[i]);
  }
  let e = 0, n = 0;
  for (const b of buckets) {
    if (!b.n) continue;
    e += Math.abs((b.acc / b.n) - (b.conf / b.n)) * b.n;
    n += b.n;
  }
  return n ? round(e / n) : null;
}

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function clusterBootstrapMacroF1(rows, reps = 1000, seed = 42) {
  // rows: {group_id, y_true, y_pred}
  const groups = new Map();
  for (const r of rows) {
    if (!groups.has(r.group_id)) groups.set(r.group_id, []);
    groups.get(r.group_id).push(r);
  }
  const gs = [...groups.values()];
  const rng = mulberry32(seed);
  const vals = [];
  for (let b = 0; b < reps; b++) {
    const yy = [], pp = [];
    for (let i = 0; i < gs.length; i++) {
      const g = gs[Math.floor(rng() * gs.length)];
      for (const r of g) { yy.push(r.y_true); pp.push(r.y_pred); }
    }
    if (new Set(yy).size < 2) continue;
    vals.push(binaryMetrics(yy, pp).macro_f1);
  }
  vals.sort((a, b) => a - b);
  return {
    reps: vals.length,
    mean: round(mean(vals)),
    ci95_low: vals.length ? round(vals[Math.floor(0.025 * vals.length)]) : null,
    ci95_high: vals.length ? round(vals[Math.floor(0.975 * vals.length)]) : null
  };
}

export function labelsToTextAgg(rows, { labelFn } = {}) {
  const by = new Map();
  for (const r of rows) {
    if (!by.has(r.text_id)) by.set(r.text_id, {
      text_id: r.text_id, group_id: r.group_id, language: r.language, split: r.split,
      side: r.side, y_true: r.y_true, n_requested: 0, n_attempts: 0, n_valid: 0, n_ai: 0, labels: []
    });
    const t = by.get(r.text_id);
    t.n_attempts++;
    if (r.parsed?.ok) {
      const label = labelFn ? labelFn(r) : r.parsed.label;
      if (label === 0 || label === 1) { t.n_valid++; t.labels.push(label); t.n_ai += label; }
    }
  }
  for (const t of by.values()) {
    t.p_ai_raw = t.n_valid ? t.n_ai / t.n_valid : null;
    t.p_ai_smooth = t.n_valid ? (t.n_ai + 0.5) / (t.n_valid + 1) : null;
    t.p_human_smooth = t.p_ai_smooth == null ? null : 1 - t.p_ai_smooth;
    t.majority = t.n_valid && t.n_ai / t.n_valid >= 0.5 ? 1 : 0;
    t.majority_frac = t.n_valid ? Math.max(t.n_ai, t.n_valid - t.n_ai) / t.n_valid : 0;
    const p = t.p_ai_raw ?? 0;
    t.entropy = t.n_valid ? -([p, 1 - p].filter((x) => x > 0).reduce((s, x) => s + x * Math.log2(x), 0)) : null;
  }
  return by;
}

export function csvEscape(v) {
  if (v == null) return '';
  const s = Array.isArray(v) ? v.join(';') : String(v);
  return /[",\n]/.test(s) ? '"' + s.replaceAll('"', '""') + '"' : s;
}
export function toCsv(rows, cols) {
  const lines = [cols.join(',')];
  for (const r of rows) lines.push(cols.map((c) => csvEscape(r[c])).join(','));
  return lines.join('\n') + '\n';
}
