// sanad API: BM25 retrieval -> LLM reranking -> grounded answer with citations (Gemini).
// Deployed on Deno Deploy; the static site on GitHub Pages calls it with CORS.
import corpus from "./web/data/articles.json" with { type: "json" };

const ARTICLES: { n: number; text: string }[] = corpus.articles;
const KEY = Deno.env.get("GEMINI_API_KEY") ?? "";
const MODEL = Deno.env.get("GEMINI_MODEL") ?? "gemini-2.5-flash";

const DIAC = /[\u064B-\u0652\u0670\u0640]/g;
const STOP = new Set("من في على عن الى إلى ان أن إن ما لا هل هو هي هم كان كانت هذا هذه ذلك تلك التي الذي الذين مع او أو ثم قد كل بعض بين عند حتى اي أي كما لكن بل غير سوف لم لن انه أنه يكون تكون به بها له لها فيه فيها عليها عليه منه منها".split(" "));

function norm(s: string): string {
  return (s || "")
    .replace(DIAC, "")
    .replace(/[\u0623\u0625\u0622\u0671]/g, "\u0627")
    .replace(/\u0649/g, "\u064A").replace(/\u0629/g, "\u0647")
    .replace(/\u0624/g, "\u0648").replace(/\u0626/g, "\u064A")
    .replace(/[^\p{L}\p{N}\s]/gu, " ").replace(/\s+/g, " ").trim();
}
function stem(t: string): string {
  if (t.length > 5 && /^(وال|بال|كال|فال)/.test(t)) t = t.slice(3);
  else if (t.length > 4 && /^(ال|لل)/.test(t)) t = t.replace(/^(ال|لل)/, "");
  if (t.length > 4) t = t.replace(/(ات|ون|ين|ها|هم|كم|نا|ه|ي)$/, "");
  return t || "x";
}
function toks(s: string): string[] {
  return norm(s).split(" ").filter((w) => w.length > 1 && !STOP.has(w)).map(stem);
}

type Doc = { n: number; text: string; tf: Map<string, number>; dl: number };
const DOCS: Doc[] = ARTICLES.map((a) => {
  const tf = new Map<string, number>();
  const t = toks(a.text);
  for (const w of t) tf.set(w, (tf.get(w) || 0) + 1);
  return { n: a.n, text: a.text, tf, dl: t.length };
});
const DF = new Map<string, number>();
for (const d of DOCS) for (const k of d.tf.keys()) DF.set(k, (DF.get(k) || 0) + 1);
const AVG = DOCS.reduce((s, d) => s + d.dl, 0) / DOCS.length;
const N = DOCS.length;

function bm25(query: string, k = 12) {
  const q = toks(query);
  const k1 = 1.5, b = 0.75;
  const scored = DOCS.map((d) => {
    let s = 0;
    for (const t of q) {
      const f = d.tf.get(t);
      if (!f) continue;
      const df = DF.get(t) || 0;
      const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
      s += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * d.dl / AVG));
    }
    return { n: d.n, text: d.text, score: s };
  });
  return scored.filter((x) => x.score > 0).sort((a, b) => b.score - a.score).slice(0, k);
}

async function gemini(prompt: string, maxTokens = 800, temperature = 0.2): Promise<string> {
  const r = await fetch(
    `https://generativelanguage.googleapis.com/v1beta/models/${MODEL}:generateContent`,
    {
      method: "POST",
      headers: { "content-type": "application/json", "x-goog-api-key": KEY },
      body: JSON.stringify({
        contents: [{ parts: [{ text: prompt }] }],
        generationConfig: { temperature, maxOutputTokens: maxTokens },
      }),
    },
  );
  if (!r.ok) throw new Error("gemini " + r.status + " " + (await r.text()).slice(0, 200));
  const d = await r.json();
  return (d?.candidates?.[0]?.content?.parts?.[0]?.text ?? "").trim();
}

const ctxOf = (hits: { n: number; text: string }[]) =>
  hits.map((h) => `[مادة ${h.n}] ${h.text.slice(0, 900)}`).join("\n\n");

const RERANK = (q: string, ctx: string) => `أنت مُرتِّب نتائج. لديك سؤال ومقاطع مرقّمة من الدستور المصري ٢٠١٤.
اختر أرقام المقاطع التي تحتوي فعلاً على ما يجيب السؤال، الأقرب أولاً.
أخرج أرقام المقاطع فقط مفصولة بفواصل، بلا كلام آخر. إن لم يكن فيها جواب أخرج: لا شيء
السؤال: ${q}
المقاطع:
${ctx}`;

const ANSWER = (q: string, ctx: string) => `أنت مساعد يعمل على دستور جمهورية مصر العربية ٢٠١٤ فقط.
القواعد:
- استخدم المقاطع المعطاة وحدها. لا تعتمد على أي معرفة من خارجها.
- بعد كل معلومة اكتب رقم المادة بين قوسين هكذا (مادة ١٤٠).
- إن لم يوجد الجواب في المقاطع اكتب فقط: الدستور لا يذكر ذلك.
- عربية فصحى، ثلاثة أسطر كحد أقصى، بلا مقدمات ولا تكرار للسؤال.
السؤال: ${q}
المقاطع:
${ctx}`;

const REWRITE = (q: string) => `أعد صياغة هذا السؤال كمصطلحات بحث قانونية قصيرة تفيد في البحث داخل نص الدستور.
أخرج الاستعلام فقط في سطر واحد بلا شرح.
السؤال: ${q}`;

const CORS = {
  "access-control-allow-origin": "*",
  "access-control-allow-headers": "content-type",
  "access-control-allow-methods": "POST, GET, OPTIONS",
};
const json = (o: unknown, status = 200) =>
  new Response(JSON.stringify(o), { status, headers: { "content-type": "application/json; charset=utf-8", ...CORS } });

async function ask(q: string) {
  const trace: unknown[] = [];
  let hits = bm25(q, 12);
  trace.push({ step: "retrieve", query: q, kept: hits.map((h) => h.n) });
  let answer = "";
  for (let round = 0; round < 2; round++) {
    let kept = hits.slice(0, 6);
    try {
      const picks = await gemini(RERANK(q, ctxOf(hits)), 120, 0);
      const nums = [...picks.matchAll(/\d{1,3}/g)].map((m) => parseInt(m[0], 10));
      const reranked = nums.map((n) => hits.find((h) => h.n === n)).filter(Boolean) as typeof hits;
      if (reranked.length) kept = reranked.slice(0, 6);
      trace.push({ step: "rerank", kept: kept.map((h) => h.n) });
    } catch (e) {
      trace.push({ step: "rerank_failed", error: String(e).slice(0, 120) });
    }
    answer = await gemini(ANSWER(q, ctxOf(kept)), 500, 0.2);
    if (answer && !answer.includes("لا يذكر ذلك")) {
      return { answer, sources: kept, trace };
    }
    if (round === 0) {
      try {
        const q2 = await gemini(REWRITE(q), 80, 0.3);
        if (q2) {
          hits = bm25(q2, 12);
          trace.push({ step: "retry_retrieve", query: q2, kept: hits.map((h) => h.n) });
        }
      } catch { /* keep the first pass */ }
    }
  }
  return { answer: answer || "الدستور لا يذكر ذلك.", sources: hits.slice(0, 6), trace };
}

Deno.serve(async (req) => {
  const url = new URL(req.url);
  if (req.method === "OPTIONS") return new Response(null, { status: 204, headers: CORS });
  if (url.pathname === "/api/health") return json({ ok: true, articles: ARTICLES.length, model: MODEL, key: KEY ? "set" : "missing" });
  if (url.pathname === "/api/ask" && req.method === "POST") {
    if (!KEY) return json({ error: "GEMINI_API_KEY is not set" }, 500);
    let body: { q?: string };
    try { body = await req.json(); } catch { return json({ error: "bad json" }, 400); }
    const q = String(body.q || "").slice(0, 400).trim();
    if (q.length < 3) return json({ error: "سؤال قصير جداً" }, 400);
    try {
      return json(await ask(q));
    } catch (e) {
      return json({ error: String(e).slice(0, 300) }, 502);
    }
  }
  return json({ error: "not found" }, 404);
});
