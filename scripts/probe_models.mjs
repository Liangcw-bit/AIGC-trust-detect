import fs from 'node:fs';
import path from 'node:path';
import { P6, CACHE_DIR, loadApiConfig, promptPayload, requestChat, extractResponseFields, parseResponse, ensureDirs, sha256 } from './lib.mjs';
ensureDirs();

const models = process.argv.slice(2);
if (!models.length) {
  console.error('usage: node probe_models.mjs model1 model2 ...');
  process.exit(2);
}
const sample = JSON.parse(fs.readFileSync(path.join(P6, 'data', 'samples', 'sample_e1.json'), 'utf8'));
const chosen = [];
for (const lang of [...new Set(sample.rows.map((r) => r.language))]) {
  chosen.push(sample.rows.find((r) => r.language === lang && r.side === 'HWT'));
  chosen.push(sample.rows.find((r) => r.language === lang && r.side === 'LGT'));
}
const dir = path.join(CACHE_DIR, 'E1_model_probe');
fs.mkdirSync(dir, { recursive: true });
const api = loadApiConfig();
const promptId = 'TP0';
const maxTokens = 64;
const useMaxTokens = process.env.PROBE_MAX_TOKENS ? Number(process.env.PROBE_MAX_TOKENS) : maxTokens;
const extraParamsRaw = process.env.PROBE_EXTRA_PARAMS || '';
const extraParams = extraParamsRaw ? JSON.parse(extraParamsRaw) : null;

for (const model of models) {
  let ok = 0, parseOk = 0, empty = 0, reasoningCalls = 0, tokens = 0;
  for (const t of chosen) {
    const payload = promptPayload(promptId, t.text, t.language);
    const messages = payload.messages;
    // Call through lib's requestChat, using a temporary prompt max override not available: build manually.
    const body = { model, messages, temperature: 0.7, top_p: 0.95, max_tokens: useMaxTokens, n: 1, stream: false, ...(extraParams || {}) };
    let resp;
    try {
      const r = await fetch(api.base + '/chat/completions', {
        method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + api.key },
        body: JSON.stringify(body)
      });
      const rawText = await r.text();
      let rawJson = null; try { rawJson = JSON.parse(rawText); } catch {}
      resp = { ok: r.ok, httpStatus: r.status, rawJson, rawText, latencyMs: null, transportAttempts: 1 };
    } catch (e) {
      resp = { ok: false, httpStatus: null, rawJson: null, rawText: '', error: String(e), transportAttempts: 1 };
    }
    const fields = extractResponseFields(resp);
    const parsed = resp.ok ? parseResponse('label', fields.response_text) : { ok: false, reason: fields.error || 'http_error' };
    if (resp.ok) ok++;
    if (parsed.ok) parseOk++;
    if (!fields.response_text) empty++;
    if (fields.reasoning_text) reasoningCalls++;
    const usage = fields.usage || {};
    tokens += Number(usage.total_tokens || 0);
    const acct = Number(usage.total_tokens || 0) || Math.ceil(JSON.stringify(messages).length / 3) + useMaxTokens;
    const row = {
      schema: 'p6-call-v1', run_id: 'p6-model-probe', phase: 'E1_model_probe', purpose: 'model_probe',
      task_kind: 'classification', text_id: t.text_id, group_id: t.group_id, record_id: t.record_ids?.[0], side: t.side,
      language: t.language, split: t.split, prompt_id: promptId, prompt_sha: payload.prompt_sha, model,
      requested_model: model, returned_model: fields.raw_response?.model ?? null, sample_idx: 0, attempt_kind: 'probe',
      temperature: 0.7, top_p: 0.95, request: { model, messages, temperature: 0.7, top_p: 0.95, max_tokens: useMaxTokens, ...(extraParams || {}) },
      response_text: fields.response_text, reasoning_text: fields.reasoning_text, raw_response_id: fields.raw_response_id,
      finish_reason: fields.finish_reason, usage: fields.usage, accounted_tokens: acct, usage_estimated: !usage.total_tokens,
      parsed, http_status: fields.http_status, latency_ms: fields.latency_ms, transport_attempts: 1, error: fields.error ?? null,
      max_tokens: useMaxTokens, created_at: new Date().toISOString(), raw_response: fields.raw_response, extra_params: extraParams
    };
    fs.appendFileSync(path.join(dir, 'calls.jsonl'), JSON.stringify(row) + '\n');
    console.log(JSON.stringify({ model, lang: t.language, side: t.side, http: fields.http_status, finish: fields.finish_reason, content: (fields.response_text || '').slice(0, 80), reasoning: (fields.reasoning_text || '').slice(0, 100), parse: parsed.ok ? parsed.label : parsed.reason, usage: usage.total_tokens, rt: usage.completion_tokens_details?.reasoning_tokens }));
  }
  console.log('SUMMARY', JSON.stringify({ model, n: chosen.length, ok, parseOk, empty, reasoningCalls, tokens }));
}
