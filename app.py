"""Vercel entrypoint (FastAPI preset): grounded answers over the Egyptian Constitution.

Retrieval (BM25) -> LLM reranking -> grounded generation with article citations,
with a second retrieval round when the first pass finds nothing.
"""
import json, os, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "service"))

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag import Sanad

ROOT = pathlib.Path(__file__).resolve().parent
ARTICLES = json.load(open(ROOT / "web/data/articles.json", encoding="utf-8"))["articles"]
ENGINE = Sanad(ARTICLES, os.environ.get("GEMINI_API_KEY", ""))

app = FastAPI(title="sanad", docs_url=None, redoc_url=None)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Ask(BaseModel):
    q: str


@app.get("/api/health")
def health():
    return {"ok": True, "articles": len(ARTICLES), "key": "set" if ENGINE.key else "missing"}


@app.post("/api/ask")
def ask(body: Ask):
    q = (body.q or "").strip()[:400]
    if len(q) < 3:
        return {"error": "سؤال قصير جداً"}
    if not ENGINE.key:
        return {"error": "GEMINI_API_KEY is not set"}
    r = ENGINE.ask(q)
    return {
        "answer": r["answer"],
        "sources": [{"n": s["n"], "text": s["text"], "score": round(s["score"], 3)} for s in r["sources"]],
        "trace": r["trace"],
    }


# serve the static site from the same origin, after the API routes
app.mount("/", StaticFiles(directory=str(ROOT / "web"), html=True), name="site")
