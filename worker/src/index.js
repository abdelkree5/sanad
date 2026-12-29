import { BM25, denseRank, rrf } from '../../web/retrieval.js';
import { ARTICLES } from './corpus.js';
import { EMB } from './embeddings.js';

const bm25 = new BM25(ARTICLES);
const dim = EMB.dim;
const scale = EMB.scale;
const matrix = (() => {
  const bin = Uint8Array.from(atob(EMB.data), c => c.charCodeAt(0));
  return new Int8Array(bin.buffer);
})();

const json = (obj, status = 200) =>
  new Response(JSON.stringify(obj), { status, headers: { 'content-type': 'application/json; charset=utf-8' } });

const SYSTEM = `أنت مساعد قانوني يعمل على دستور جمهورية مصر العربية الصادر سنة ٢٠١٤.
قواعد صارمة:
1. استخدم فقط المقاطع المعطاة لك. لا تعتمد على أي معرفة خارجها.
2. بعد كل معلومة ضع رقم المادة بين قوسين هكذا (مادة ١٢).
3. إذا لم يوجد الجواب في المقاطع فقل فقط: «الدستور لا يذكر ذلك» ثم اذكر أقرب مادة إن وجدت.
4. أجب بالعربية الفصحى، في ثلاثة أسطر كحد أقصى، بلا مقدمات.`;

async function handleAsk(request, env) {
  let body;
  try { body = await request.json(); } catch { return json({ error: 'bad json' }, 400); }
  const q = String(body.q || '').slice(0, 400).trim();
  if (q.length < 3) return json({ error: 'سؤال قصير جداً' }, 400);

  const lexical = bm25.search(q, 12);
  let fused = lexical;
  try {
    const emb = await env.AI.run('@cf/baai/bge-m3', { text: [q] });
    const qv = Float32Array.from(emb.data[0]);
    const qint = Int8Array.from(qv, x => Math.max(-127, Math.min(127, Math.round(x * scale))));
    const dense = denseRank(qint, matrix, dim);
    fused = rrf([lexical, dense], 8, [1, 1]);
  } catch (e) {
    // dense retrieval is optional; lexical results still answer the question
  }

  const picked = fused.slice(0, 6).map(h => ({ n: ARTICLES[h.i].n, text: ARTICLES[h.i].text, score: h.score }));
  const context = picked.map(p => `[مادة ${p.n}] ${p.text}`).join('\n\n');

  const model = env.AI_MODEL || '@cf/meta/llama-3.3-70b-instruct-fp8-fast';
  let answer = '';
  try {
    const out = await env.AI.run(model, {
      messages: [
        { role: 'system', content: SYSTEM },
        { role: 'user', content: `السؤال: ${q}\n\nالمقاطع:\n${context}` }
      ],
      max_tokens: 400,
      temperature: 0.2
    });
    answer = (out.response || '').trim();
  } catch (e) {
    answer = '';
  }
  if (!answer) {
    answer = `تعذر توليد إجابة الآن. أقرب مادة لسؤالك هي المادة ${picked[0]?.n ?? '-'}، ونصها في المصادر.`;
  }
  return json({ answer, sources: picked, mode: answer.startsWith('تعذر') ? 'extractive' : 'llm' });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === '/api/ask' && request.method === 'POST') return handleAsk(request, env);
    if (url.pathname === '/api/health') return json({ ok: true, articles: ARTICLES.length });
    return env.ASSETS.fetch(request);
  }
};
