"""FastAPI service for sanad: /api/ask returns a grounded answer with article citations."""
import json, os, pathlib
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag import Sanad

ROOT = pathlib.Path(__file__).resolve().parent
articles = json.load(open(ROOT.parent / 'data/articles.json', encoding='utf-8'))['articles']
KEY = os.environ.get('GEMINI_API_KEY', '')
engine = Sanad(articles, KEY)

app = FastAPI(title='sanad', description='Grounded question answering over the Egyptian Constitution of 2014')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])

class Ask(BaseModel):
    q: str

@app.get('/api/health')
def health():
    return {'ok': True, 'articles': len(articles), 'model': 'gemini-2.5-flash'}

@app.post('/api/ask')
def ask(body: Ask):
    q = (body.q or '').strip()[:400]
    if len(q) < 3:
        return {'error': 'سؤال قصير جداً'}
    r = engine.ask(q)
    return {'answer': r['answer'], 'sources': [{'n': s['n'], 'text': s['text'], 'score': round(s['score'], 3)} for s in r['sources']],
            'trace': r['trace']}
