import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';

export const ROOT = process.cwd();
export const P6 = path.join(ROOT, 'p6');
export const CACHE_DIR = path.join(P6, 'cache');
export const PROGRESS_DIR = path.join(P6, 'progress');
export const ANALYSIS_DIR = path.join(P6, 'analysis');
export const AUDIT_DIR = path.join(P6, 'audit');
export const PROMPTS = JSON.parse(fs.readFileSync(path.join(P6, 'config', 'prompts.json'), 'utf8'));

export function ensureDirs() {
  for (const d of [CACHE_DIR, PROGRESS_DIR, ANALYSIS_DIR, AUDIT_DIR, path.join(P6, 'data'), path.join(P6, 'logs')]) fs.mkdirSync(d, { recursive: true });
}
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
export const sha256 = (s) => crypto.createHash('sha256').update(s).digest('hex');

export function loadApiConfig() {
  let key = process.env.TEACHER_API_KEY;
  let base = process.env.TEACHER_BASE_URL || 'https://maas.bit.edu.cn/v1';
  if (!key) {
    const src = fs.readFileSync(path.join(ROOT, 'try_api.py'), 'utf8');
    const m = src.match(/API_KEY\s*=\s*["']([^"']+)["']/);
    if (m) key = m[1];
  }
  if (!key) throw new Error('TEACHER_API_KEY not set and key not found in try_api.py');
  return { key, base: base.replace(/\/$/, '') };
}

export function promptPayload(promptId, text, language) {
  const p = PROMPTS[promptId];
  if (!p) throw new Error('unknown prompt ' + promptId);
  const user = p.user_template.replaceAll('{text}', text).replaceAll('{language}', language);
  const messages = [{ role: 'system', content: p.system }, { role: 'user', content: user }];
  const promptTemplate = {
    prompt_id: promptId,
    system: p.system,
    user_template: p.user_template,
    language: p.user_template.includes('{language}') ? language : null
  };
  return {
    prompt_id: promptId,
    prompt_sha: sha256(JSON.stringify(promptTemplate)),
    request_sha: sha256(JSON.stringify(messages)),
    messages,
    max_tokens: p.max_tokens,
    parse: p.parse
  };
}

function extractBalancedJsonObjects(text) {
  const out = [];
  for (let i = 0; i < text.length; i++) {
    if (text[i] !== '{') continue;
    let depth = 0, inString = false, esc = false, end = -1;
    for (let j = i; j < text.length; j++) {
      const ch = text[j];
      if (inString) {
        if (esc) esc = false;
        else if (ch === '\\') esc = true;
        else if (ch === '"') inString = false;
      } else {
        if (ch === '"') inString = true;
        else if (ch === '{') depth++;
        else if (ch === '}') { depth--; if (depth === 0) { end = j; break; } }
      }
    }
    if (end > i) {
      const raw = text.slice(i, end + 1);
      try { out.push({ raw, value: JSON.parse(raw) }); } catch { /* ignore non-JSON braces */ }
      i = end;
    }
  }
  return out;
}

export function parseResponse(parseType, responseText) {
  if (typeof responseText !== 'string' || !responseText.trim()) return { ok: false, reason: 'empty_content' };
  const objects = extractBalancedJsonObjects(responseText);
  if (parseType === 'label') {
    const labels = objects.filter((o) => o.value && Object.prototype.hasOwnProperty.call(o.value, 'label'));
    if (labels.length === 0) return { ok: false, reason: 'no_json_object_with_label' };
    const vals = [];
    for (const o of labels) {
      const v = o.value.label;
      if (!Number.isInteger(v) || (v !== 0 && v !== 1)) return { ok: false, reason: 'label_not_0_or_1', label_raw: v };
      vals.push(v);
    }
    if (new Set(vals).size !== 1) return { ok: false, reason: 'conflicting_labels', labels: vals };
    return { ok: true, label: vals[0] };
  }
  if (parseType === 'attrs') {
    const keys = ['classical_naturalness', 'modern_trace', 'syntactic_regularity', 'repetition', 'rhetorical_naturalness', 'stylistic_consistency'];
    const objs = objects.filter((o) => o.value && keys.every((k) => Object.prototype.hasOwnProperty.call(o.value, k)));
    if (objs.length !== 1) return { ok: false, reason: objs.length ? 'multiple_attr_objects' : 'no_full_attr_object' };
    const o = objs[0].value;
    for (const k of keys) {
      if (!Number.isInteger(o[k]) || o[k] < 0 || o[k] > 100) return { ok: false, reason: 'invalid_attr_value', key: k, value: o[k] };
    }
    const attrs = {};
    for (const k of keys) attrs[k] = o[k];
    return { ok: true, attrs };
  }
  return { ok: false, reason: 'unknown_parse_type' };
}

export function classifyCallOutcome(httpOk, parsed) {
  if (!httpOk) return 'http_error';
  if (parsed?.ok) return 'ok';
  return 'parse_failed';
}

// Single chat-completions request. Retries only transport/5xx/429; parse retries are handled by runner.
export async function requestChat(api, { model, messages, temperature, top_p, max_tokens, timeoutMs = 120000, maxTransportAttempts = 7 }) {
  const body = { model, messages, temperature, top_p, max_tokens, n: 1, stream: false, chat_template_kwargs: { enable_thinking: false } };
  let lastError = null;
  for (let attempt = 1; attempt <= maxTransportAttempts; attempt++) {
    const ac = new AbortController();
    const timer = setTimeout(() => ac.abort(), timeoutMs);
    const started = Date.now();
    let httpStatus = null, rawText = '', rawJson = null;
    try {
      const r = await fetch(api.base + '/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + api.key },
        body: JSON.stringify(body),
        signal: ac.signal
      });
      httpStatus = r.status;
      rawText = await r.text();
      if (r.ok) {
        try { rawJson = JSON.parse(rawText); } catch { throw Object.assign(new Error('invalid JSON envelope'), { httpStatus }); }
        clearTimeout(timer);
        return { ok: true, httpStatus, rawJson, rawText, latencyMs: Date.now() - started, transportAttempts: attempt };
      }
      try { rawJson = JSON.parse(rawText); } catch { /* keep text */ }
      lastError = new Error(`HTTP ${r.status}: ${rawText.slice(0, 500)}`);
      lastError.httpStatus = r.status;
      lastError.rawText = rawText;
    } catch (e) {
      lastError = e;
      lastError.httpStatus = httpStatus;
      if (e.name === 'AbortError') lastError.message = 'timeout';
    } finally {
      clearTimeout(timer);
    }
    const retryable = lastError?.httpStatus === 429 || (lastError?.httpStatus >= 500) || lastError?.httpStatus == null;
    if (!retryable || attempt === maxTransportAttempts) break;
    await sleep(Math.min(30000, 1000 * 2 ** (attempt - 1)) + Math.floor(Math.random() * 500));
  }
  return {
    ok: false,
    httpStatus: lastError?.httpStatus ?? null,
    rawJson: lastError?.rawJson ?? null,
    rawText: lastError?.rawText ?? '',
    error: String(lastError?.message || lastError),
    transportAttempts: maxTransportAttempts,
    latencyMs: null
  };
}

export function extractResponseFields(apiResult) {
  const j = apiResult.rawJson;
  const choice = j?.choices?.[0];
  const message = choice?.message || {};
  const responseText = typeof message.content === 'string' ? message.content : '';
  const reasoningText = typeof message.reasoning_content === 'string' ? message.reasoning_content : (typeof message.reasoning === 'string' ? message.reasoning : '');
  return {
    response_text: responseText,
    reasoning_text: reasoningText,
    raw_response_id: j?.id ?? null,
    finish_reason: choice?.finish_reason ?? null,
    usage: j?.usage ?? null,
    raw_response: apiResult.rawJson,
    http_status: apiResult.httpStatus,
    latency_ms: apiResult.latencyMs,
    error: apiResult.error ?? null
  };
}

export function loadPhaseCache(phase, shards = null) {
  const dir = path.join(CACHE_DIR, phase);
  if (!fs.existsSync(dir)) return [];
  const rows = [];
  for (const f of fs.readdirSync(dir).filter((x) => x.endsWith('.jsonl')).sort()) {
    if (shards && !shards.includes(f)) continue;
    const text = fs.readFileSync(path.join(dir, f), 'utf8');
    for (const line of text.split('\n')) {
      if (!line.trim()) continue;
      try { rows.push(JSON.parse(line)); } catch { /* skip malformed tail line, keep file for audit */ }
    }
  }
  return rows;
}

export function scanAllCaches() {
  if (!fs.existsSync(CACHE_DIR)) return { totalTokens: 0, calls: 0, byPhase: {} };
  let totalTokens = 0, calls = 0;
  const byPhase = {};
  for (const phase of fs.readdirSync(CACHE_DIR)) {
    const dir = path.join(CACHE_DIR, phase);
    if (!fs.statSync(dir).isDirectory()) continue;
    byPhase[phase] ??= { tokens: 0, calls: 0 };
    for (const f of fs.readdirSync(dir).filter((x) => x.endsWith('.jsonl'))) {
      const text = fs.readFileSync(path.join(dir, f), 'utf8');
      for (const line of text.split('\n')) {
        if (!line.trim()) continue;
        try {
          const r = JSON.parse(line);
          const t = Number(r.usage?.total_tokens || 0);
          totalTokens += t; calls++; byPhase[phase].tokens += t; byPhase[phase].calls++;
          const p = r.phase || phase;
          if (p !== phase) { byPhase[p] ??= { tokens: 0, calls: 0 }; byPhase[p].tokens += t; byPhase[p].calls++; }
        } catch { /* ignore */ }
      }
    }
  }
  return { totalTokens, calls, byPhase };
}

export function findCacheKeys(rows) {
  const set = new Set();
  for (const r of rows) set.add(`${r.text_id}|${r.sample_idx}`);
  return set;
}

export function canonicalLanguage(lang) {
  // Keep official data-field spelling in artifacts.
  return lang;
}
