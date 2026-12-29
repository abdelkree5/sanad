// sanad retrieval core: Arabic normalization, BM25, dense cosine, RRF fusion.
// Shared by the browser UI and the offline evaluation harness (node).

const DIACRITICS = /[\u064B-\u0652\u0670\u0640\u06D6-\u06ED]/g;

export function normalize(s) {
  return (s || '')
    .replace(DIACRITICS, '')
    .replace(/[\u0623\u0625\u0622\u0671]/g, '\u0627')
    .replace(/\u0649/g, '\u064A')
    .replace(/\u0624/g, '\u0648')
    .replace(/\u0626/g, '\u064A')
    .replace(/\u0629/g, '\u0647')
    .replace(/[^\p{L}\p{N}\s]/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

const STOP = new Set(('من في على عن الى إلى ان أن إن ما لا هل هو هي هم كان كانت هذا هذه ذلك تلك ' +
  'التي الذي الذين مع او أو ثم قد كل بعض بين عند حتى اي أي كما لكن بل غير سوف لم لن انه أنه ' +
  'يكون تكون به بها له لها فيه فيها عليها عليه منه منها').split(/\s+/));

function stem(t) {
  if (t.length > 5 && /^(وال|بال|كال|فال)/.test(t)) t = t.slice(3);
  else if (t.length > 4 && /^(ال|لل)/.test(t)) t = t.replace(/^(ال|لل)/, '');
  if (t.length > 4) t = t.replace(/(ات|ون|ين|ها|هم|كم|نا|ه|ي)$/, '');
  return t || 'x';
}

export function tokenize(s) {
  return normalize(s).split(' ').filter(t => t.length > 1 && !STOP.has(t)).map(stem);
}

export class BM25 {
  constructor(docs, { k1 = 1.5, b = 0.75 } = {}) {
    this.k1 = k1; this.b = b; this.docs = docs;
    this.tfs = []; this.lens = [];
    this.df = new Map();
    docs.forEach(d => {
      const toks = tokenize(d.text);
      const tf = new Map();
      toks.forEach(t => tf.set(t, (tf.get(t) || 0) + 1));
      this.tfs.push(tf); this.lens.push(toks.length);
      tf.forEach((_, t) => this.df.set(t, (this.df.get(t) || 0) + 1));
    });
    this.N = docs.length;
    this.avgdl = this.lens.reduce((a, b) => a + b, 0) / Math.max(1, this.N);
    this.normText = docs.map(d => normalize(d.text));
  }

  idf(t) {
    const df = this.df.get(t) || 0;
    return Math.log(1 + (this.N - df + 0.5) / (df + 0.5));
  }

  search(query, k = 10) {
    const q = tokenize(query);
    const nq = normalize(query);
    const scores = new Float64Array(this.N);
    for (let i = 0; i < this.N; i++) {
      let s = 0;
      const tf = this.tfs[i];
      for (const t of q) {
        const f = tf.get(t);
        if (!f) continue;
        const dl = this.lens[i];
        s += this.idf(t) * (f * (this.k1 + 1)) / (f + this.k1 * (1 - this.b + this.b * dl / this.avgdl));
      }
      if (nq.length > 6 && this.normText[i].includes(nq)) s *= 1.6;
      scores[i] = s;
    }
    return rank(scores, k);
  }
}

export function rank(scores, k) {
  const idx = Array.from({ length: scores.length }, (_, i) => i);
  idx.sort((a, b) => scores[b] - scores[a]);
  const out = [];
  for (const i of idx) {
    if (scores[i] <= 0 && out.length) break;
    out.push({ i, score: scores[i] });
    if (out.length >= k) break;
  }
  return out;
}

export function cosineInt8(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i], y = b[i];
    dot += x * y; na += x * x; nb += y * y;
  }
  const d = Math.sqrt(na) * Math.sqrt(nb);
  return d ? (dot / d) : 0;
}

export function denseRank(queryVec, matrix, dim) {
  const n = matrix.length / dim;
  const scores = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    scores[i] = cosineInt8(queryVec, matrix.subarray(i * dim, (i + 1) * dim));
  }
  return rank(scores, n);
}

export function rrf(lists, k = 10, weight = 1.0, c = 60) {
  const acc = new Map();
  lists.forEach((list, li) => {
    list.forEach((hit, rank) => {
      const w = Array.isArray(weight) ? weight[li] : weight;
      acc.set(hit.i, (acc.get(hit.i) || 0) + w / (c + rank + 1));
    });
  });
  const arr = [...acc.entries()].sort((a, b) => b[1] - a[1]).slice(0, k);
  return arr.map(([i, s]) => ({ i, score: s }));
}
