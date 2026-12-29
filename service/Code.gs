// sanad API on Google Apps Script: BM25 retrieval -> LLM reranking -> grounded answer with citations.
// POST {q} -> {answer, sources[{n,text,score}], trace}. The corpus is fetched from the repo and cached.
var CORPUS_URL = 'https://raw.githubusercontent.com/abdelkree5/sanad/main/web/data/articles.json';
var MODEL = 'gemini-2.5-flash';
var STOP = 'من في على عن الى إلى ان أن إن ما لا هل هو هي هم كان كانت هذا هذه ذلك تلك التي الذي الذين مع او أو ثم قد كل بعض بين عند حتى اي أي كما لكن بل غير سوف لم لن انه أنه يكون تكون به بها له لها فيه فيها عليها عليه منه منها'.split(' ');

function norm(s) {
  return (s || '').replace(/[\u064B-\u0652\u0670\u0640]/g, '')
    .replace(/[\u0623\u0625\u0622\u0671]/g, '\u0627')
    .replace(/\u0649/g, '\u064A').replace(/\u0629/g, '\u0647')
    .replace(/\u0624/g, '\u0648').replace(/\u0626/g, '\u064A')
    .replace(/[^\p{L}\p{N}\s]/gu, ' ').replace(/\s+/g, ' ').trim();
}
function stem(t) {
  if (t.length > 5 && /^(وال|بال|كال|فال)/.test(t)) t = t.slice(3);
  else if (t.length > 4 && /^(ال|لل)/.test(t)) t = t.replace(/^(ال|لل)/, '');
  if (t.length > 4) t = t.replace(/(ات|ون|ين|ها|هم|كم|نا|ه|ي)$/, '');
  return t || 'x';
}
function toks(s) {
  return norm(s).split(' ').filter(function (w) { return w.length > 1 && STOP.indexOf(w) < 0; }).map(stem);
}
function corpus() {
  var cache = CacheService.getScriptCache();
  var hit = cache.get('articles');
  if (hit) return JSON.parse(hit);
  var res = UrlFetchApp.fetch(CORPUS_URL, { muteHttpExceptions: true });
  var data = JSON.parse(res.getContentText()).articles;
  try { cache.put('articles', JSON.stringify(data), 21600); } catch (e) {}
  return data;
}
function bm25(query, k) {
  var docs = corpus();
  var qt = toks(query);
  var tfs = [], dls = [], df = {}, i, t;
  for (i = 0; i < docs.length; i++) {
    var tk = toks(docs[i].text), tf = {};
    for (var j = 0; j < tk.length; j++) { t = tk[j]; tf[t] = (tf[t] || 0) + 1; }
    tfs.push(tf); dls.push(tk.length);
    for (t in tf) df[t] = (df[t] || 0) + 1;
  }
  var N = docs.length, avg = dls.reduce(function (a, b) { return a + b; }, 0) / N, k1 = 1.5, b = 0.75, out = [];
  for (i = 0; i < N; i++) {
    var s = 0;
    for (var qi = 0; qi < qt.length; qi++) {
      t = qt[qi];
      var f = tfs[i][t];
      if (!f) continue;
      var idf = Math.log(1 + (N - (df[t] || 0) + 0.5) / ((df[t] || 0) + 0.5));
      s += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dls[i] / avg));
    }
    if (s > 0) out.push({ n: docs[i].n, text: docs[i].text, score: s });
  }
  out.sort(function (x, y) { return y.score - x.score; });
  return out.slice(0, k || 12);
}
function gemini(prompt, maxTokens, temp) {
  var key = PropertiesService.getScriptProperties().getProperty('GEMINI_API_KEY');
  var res = UrlFetchApp.fetch('https://generativelanguage.googleapis.com/v1beta/models/' + MODEL + ':generateContent', {
    method: 'post', contentType: 'application/json',
    headers: { 'x-goog-api-key': key },
    payload: JSON.stringify({ contents: [{ parts: [{ text: prompt }] }], generationConfig: { temperature: temp, maxOutputTokens: maxTokens } }),
    muteHttpExceptions: true
  });
  var d = JSON.parse(res.getContentText());
  try { return (d.candidates[0].content.parts[0].text || '').trim(); } catch (e) { return ''; }
}
function ctxOf(hits) {
  return hits.map(function (h) { return '[مادة ' + h.n + '] ' + h.text.slice(0, 900); }).join('\n\n');
}
function ask(q) {
  var trace = [], hits = bm25(q, 12);
  trace.push({ step: 'retrieve', query: q, kept: hits.map(function (h) { return h.n; }) });
  var answer = '';
  for (var round = 0; round < 2; round++) {
    var kept = hits.slice(0, 6);
    var picks = gemini('أنت مُرتِّب نتائج. لديك سؤال ومقاطع مرقّمة من الدستور المصري ٢٠١٤.\n' +
      'اختر أرقام المقاطع التي تحتوي فعلاً على ما يجيب السؤال، الأقرب أولاً.\n' +
      'أخرج أرقام المقاطع فقط مفصولة بفواصل، بلا كلام آخر. إن لم يكن فيها جواب أخرج: لا شيء\n' +
      'السؤال: ' + q + '\nالمقاطع:\n' + ctxOf(hits), 120, 0);
    var nums = (picks.match(/\d{1,3}/g) || []).map(Number);
    var reranked = [];
    for (var i = 0; i < nums.length; i++) {
      for (var j = 0; j < hits.length; j++) if (hits[j].n === nums[i]) { reranked.push(hits[j]); break; }
    }
    if (reranked.length) kept = reranked.slice(0, 6);
    trace.push({ step: 'rerank', kept: kept.map(function (h) { return h.n; }) });
    answer = gemini('أنت مساعد يعمل على دستور جمهورية مصر العربية ٢٠١٤ فقط.\n' +
      'القواعد:\n- استخدم المقاطع المعطاة وحدها. لا تعتمد على أي معرفة من خارجها.\n' +
      '- بعد كل معلومة اكتب رقم المادة بين قوسين هكذا (مادة ١٤٠).\n' +
      '- إن لم يوجد الجواب في المقاطع اكتب فقط: الدستور لا يذكر ذلك.\n' +
      '- عربية فصحى، ثلاثة أسطر كحد أقصى، بلا مقدمات ولا تكرار للسؤال.\n' +
      'السؤال: ' + q + '\nالمقاطع:\n' + ctxOf(kept), 500, 0.2);
    if (answer && answer.indexOf('لا يذكر ذلك') < 0) return { answer: answer, sources: kept, trace: trace };
    if (round === 0) {
      var q2 = gemini('أعد صياغة هذا السؤال كمصطلحات بحث قانونية قصيرة تفيد في البحث داخل نص الدستور.\n' +
        'أخرج الاستعلام فقط في سطر واحد بلا شرح.\nالسؤال: ' + q, 80, 0.3);
      if (q2) { hits = bm25(q2, 12); trace.push({ step: 'retry_retrieve', query: q2, kept: hits.map(function (h) { return h.n; }) }); }
    }
  }
  return { answer: answer || 'الدستور لا يذكر ذلك.', sources: hits.slice(0, 6), trace: trace };
}
function out(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}
function doGet(e) {
  if ((e.parameter.q || '').length > 2) return out(ask(e.parameter.q));
  return out({ ok: true, service: 'sanad', usage: 'GET ?q=... or POST {"q":"..."}' });
}
function doPost(e) {
  var body = {};
  try { body = JSON.parse(e.postData.contents); } catch (err) {}
  var q = String(body.q || (e.parameter && e.parameter.q) || '').slice(0, 400).trim();
  if (q.length < 3) return out({ error: 'سؤال قصير جداً' });
  return out(ask(q));
}
function setKey() {
  PropertiesService.getScriptProperties().setProperty('GEMINI_API_KEY', 'PASTE_KEY_HERE');
}
