import { BM25, tokenize, normalize } from './retrieval.js';

const $ = s => document.querySelector(s);
const form = $('#ask'), input = $('#q'), resultsEl = $('#results');
const answerEl = $('#answer'), answerBody = $('#answer-body'), answerTag = $('#answer-tag'), modeEl = $('#mode');

const API = 'https://script.google.com/macros/s/AKfycby89dyRkU0uSA605PRI05ct1CgsVwUjHANm7xjVfVUX1LiUr8GUjpAHHIDncNLPDcYl/exec';

let docs = [], index = null;
let apiMode = null; // 'llm' | 'extractive'

const AR_NUM = n => n.toLocaleString('ar-EG');

function highlight(text, query) {
  const stems = new Set(tokenize(query));
  if (!stems.size) return escapeHtml(text);
  return text.split(/(\s+)/).map(w => {
    const bare = w.replace(/[^\p{L}\p{N}]/gu, '');
    if (!bare) return escapeHtml(w);
    const t = tokenize(bare);
    const hit = t.length && t.some(x => stems.has(x));
    return hit ? `<mark>${escapeHtml(w)}</mark>` : escapeHtml(w);
  }).join('');
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function renderSources(list, query, max = 6) {
  resultsEl.innerHTML = '';
  const best = Math.max(...list.map(h => h.score), 0.0001);
  list.slice(0, max).forEach(({ i, score }) => {
    const a = docs[i];
    const full = a.text;
    const short = full.length > 420 ? full.slice(0, 420) + '…' : full;
    const card = document.createElement('article');
    card.className = 'card';
    card.innerHTML = `
      <div class="card-top">
        <a class="art" href="#art-${a.n}" id="art-${a.n}">مادة ${AR_NUM(a.n)}</a>
        <span class="score">${Math.round(score / best * 100)}٪ تطابق</span>
      </div>
      <div class="bar-line"><i style="width:${Math.max(6, Math.round(score / best * 100))}%"></i></div>
      <p>${highlight(short, query)}</p>`;
    if (full.length > 420) {
      const btn = document.createElement('button');
      btn.type = 'button'; btn.className = 'chips';
      btn.textContent = 'اقرأ المادة كاملة';
      btn.style.cssText = 'font:inherit;font-size:13px;background:none;border:0;color:#0f766e;padding:8px 0 0;cursor:pointer';
      btn.onclick = () => { card.querySelector('p').innerHTML = highlight(full, query); btn.remove(); };
      card.appendChild(btn);
    }
    resultsEl.appendChild(card);
  });
}

function linkifyCitations(text) {
  return escapeHtml(text).replace(/\[?\s*مادة\s*(\d{1,3})\s*\]?/g, (m, n) =>
    `<a class="cite" href="#art-${n}">مادة ${n}</a>`);
}

async function ask(q) {
  if (!index) return;
  resultsEl.innerHTML = '<div class="skeleton"></div><div class="skeleton"></div>';
  answerEl.hidden = true;
  const local = index.search(q, 10);

  let payload = null;
  if (apiMode !== 'extractive') {
    try {
      const r = await fetch(API + '?q=' + encodeURIComponent(q));
      if (r.ok) { payload = await r.json(); apiMode = 'llm'; }
      else apiMode = 'extractive';
    } catch { apiMode = 'extractive'; }
  }

  if (payload && payload.answer) {
    answerEl.hidden = false;
    answerTag.textContent = 'جواب';
    modeEl.textContent = 'إجابة مولَّدة من المواد المسترجعة فقط';
    answerBody.innerHTML = linkifyCitations(payload.answer);
    const srcs = (payload.sources || []).map(s => ({ i: docs.findIndex(d => d.n === s.n), score: s.score ?? 0.5 }))
      .filter(s => s.i >= 0);
    renderSources(srcs.length ? srcs : local, q);
  } else {
    answerEl.hidden = false;
    answerTag.textContent = 'أقرب المواد';
    modeEl.textContent = 'بحث مباشر بدون نموذج توليد';
    const top = local[0] ? docs[local[0].i] : null;
    answerBody.textContent = top
      ? `أقرب مادة لسؤالك هي المادة ${top.n}. اقرأ نصها كاملاً في البطاقات تحتها، وهي المصدر الوحيد لما تعرضه الصفحة.`
      : 'لم أجد مادة قريبة من هذا السؤال داخل الدستور.';
    renderSources(local, q);
  }
}

form.addEventListener('submit', e => {
  e.preventDefault();
  const q = input.value.trim();
  if (q) { history.replaceState(null, '', '?q=' + encodeURIComponent(q)); ask(q); }
});
document.querySelectorAll('#chips button').forEach(b =>
  b.addEventListener('click', () => { input.value = b.textContent; ask(b.textContent); }));

(async function boot() {
  const data = await fetch('data/articles.json?v=20261229b').then(r => r.json());
  docs = data.articles;
  index = new BM25(docs);
  $('#metric').textContent = 'التقييم على ٣٠ سؤالاً: BM25 وحده يصل إلى استرجاع ٩٣٪ من المواد الصحيحة داخل أفضل ٥ نتائج، و٧٣٪ في المرتبة الأولى. الأرقام الكاملة في eval/.';
  const q = new URLSearchParams(location.search).get('q');
  if (q) { input.value = q; ask(q); }
})();
