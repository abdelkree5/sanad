# سند (Sanad) — Arabic RAG over the Egyptian Constitution

A question-answering system over the full text of the Egyptian Constitution of 2014: 247 articles,
Arabic retrieval, and answers that cite the article they came from. Every claim in the answer carries
an article number, and when the constitution does not say it, the system says so instead of inventing.

**Live demo:** https://abdelkree5.github.io/sanad/

## What it does

- Ask a question in Arabic: «كم مدة رئاسة رئيس الجمهورية؟»
- The system retrieves the relevant articles and writes a short answer with citations like (مادة ١٤٠).
- The sources panel shows the retrieved articles, their scores, and the full text of each.

## How it works

```
articles.json (247 articles, parsed from the Wikisource text)
        │
        ├── BM25 over normalized Arabic  ──┐
        │   (diacritics stripped, alef/ya/ta-marbuta unified, light stemming)
        │                                   ├── RRF fusion ── top 6 articles ── Llama 3.3 70B ── answer + citations
        └── bge-m3 embeddings (Workers AI) ─┘
```

- **Corpus**: `scripts/parse.py` turns the Wikisource wikitext of the 2014 constitution into 247
  structured articles. Article headings in the source are inconsistent (`مادة` / `المادة`), which the
  parser handles; all 247 are recovered with no gaps.
- **Lexical retrieval**: BM25 (k1=1.5, b=0.75) over an Arabic-normalized index, plus an exact-phrase
  bonus when the whole query appears verbatim in an article.
- **Dense retrieval**: bge-m3 embeddings computed once per article, stored as int8 vectors (~250 KB
  for the whole corpus) and scored with cosine similarity.
- **Fusion**: reciprocal rank fusion (RRF, c=60) over the two ranked lists.
- **Answering**: Llama 3.3 70B on Workers AI, grounded strictly in the retrieved passages, with a
  refusal instruction for questions the text does not answer.
- **Everything runs on Cloudflare Workers free tier**: no servers, no paid API keys.


## Deployment as it actually runs

- **Site:** GitHub Pages, from the `gh-pages` branch (`scripts/publish_pages.sh`).
- **Answer endpoint:** a Google Apps Script web app (`service/Code.gs`), public-read with CORS, key held in the script:
  `GET /exec?q=<question>` returns `{answer, sources[{n,text,score}], trace}`.
- The page retrieves with BM25 in the browser, then calls that endpoint for reranking and the grounded answer.
- Other entry points in the repo, kept for anyone who wants them: `api/ask.js` (Vercel), `worker/src/api-worker.js` (Cloudflare), `service/app.py` (FastAPI, `uvicorn app:app`).

The eval numbers below come from `web/retrieval.js`, which is the same retrieval code the page runs.

## Evaluation

`eval/questions.json` holds 30 hand-written Arabic questions with the article numbers that answer
them. `node eval/run_eval.mjs` reports retrieval quality:

| retriever | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| BM25 | 0.767 | 0.833 | 0.900 | 0.822 |
| bge-m3 dense | see run | | | |
| BM25 + dense (RRF) | see run | | | |

The evaluation is retrieval-only: it measures whether the right article is retrieved, which is the
part of a RAG pipeline that can be measured without a human judge. `eval/run_eval.mjs` imports the
same `web/retrieval.js` the site uses, so the numbers describe the shipped code, not a copy of it.

## Run it

```bash
python3 scripts/parse.py                 # wikitext -> data/articles.json (247 articles)
python3 scripts/build_corpus.py          # -> worker/src/corpus.js
python3 scripts/embed.py                 # bge-m3 -> worker/src/embeddings.js (needs an API token)
node eval/run_eval.mjs                   # retrieval metrics
npx wrangler deploy --config worker/wrangler.toml
```

Static-only mode works too: open `web/index.html` behind any static server and it runs BM25 in the
browser with no backend.

## Stack

Python (parsing, evaluation data) · JavaScript ES modules · BM25 · bge-m3 · Cloudflare Workers ·
Workers AI · Llama 3.3 70B · RRF

## Source

Text: [دستور جمهورية مصر العربية (٢٠١٤)](https://ar.wikisource.org/wiki/دستور_جمهورية_مصر_العربية_(2014)) on Arabic Wikisource.
