import fs from 'node:fs';
import path from 'node:path';
import { BM25, denseRank, rrf } from '../web/retrieval.js';

const root = path.dirname(new URL(import.meta.url).pathname);
const articles = JSON.parse(fs.readFileSync(path.join(root, '../data/articles.json'), 'utf8')).articles;
const questions = JSON.parse(fs.readFileSync(path.join(root, 'questions.json'), 'utf8'));
const docs = articles.map(a => ({ n: a.n, text: a.text }));
const bm25 = new BM25(docs);

const K = [1, 3, 5];
function metrics(lists, labels) {
  const out = {};
  for (const k of K) {
    let hit = 0, rr = 0;
    lists.forEach((list, qi) => {
      const top = list.slice(0, k).map(h => docs[h.i].n);
      if (top.some(n => questions[qi].accept.includes(n))) hit++;
      const first = list.findIndex(h => questions[qi].accept.includes(docs[h.i].n));
      if (first >= 0) rr += 1 / (first + 1);
    });
    out['recall@' + k] = +(hit / lists.length).toFixed(3);
    out['mrr@' + k] = +(rr / lists.length).toFixed(3);
  }
  return out;
}

const bm25Lists = questions.map(q => bm25.search(q.q, 10));
console.log('BM25          ', JSON.stringify(metrics(bm25Lists, 'bm25')));

// optional dense / hybrid, when embeddings are present
const embPath = path.join(root, '../data/embeddings.json');
if (fs.existsSync(embPath)) {
  const emb = JSON.parse(fs.readFileSync(embPath, 'utf8'));
  const dim = emb.dim, scale = emb.scale;
  const matrix = Int8Array.from(Buffer.from(emb.data, 'base64'));
  const denseLists = questions.map(q => {
    const qv = emb.queries && emb.queries[q.q];
    if (!qv) return [];
    return denseRank(Int8Array.from(qv), matrix, dim);
  });
  const ok = denseLists.every(l => l.length);
  if (ok) {
    console.log('Dense (bge-m3)', JSON.stringify(metrics(denseLists, 'dense')));
    const hyb = questions.map((q, i) => rrf([bm25Lists[i], denseLists[i]], 10, [1, 1]));
    console.log('Hybrid (RRF)  ', JSON.stringify(metrics(hyb, 'hybrid')));
  } else {
    console.log('Dense: query embeddings missing in embeddings.json, skipped');
  }
} else {
  console.log('Dense: no embeddings.json yet, skipped');
}
