"""sanad answer layer: BM25 retrieval, LLM reranking, a two-round retrieval agent,
and grounded generation with article citations (Gemini)."""
import json, math, re, urllib.request
from collections import Counter

DIAC = re.compile(r'[\u064B-\u0652\u0670\u0640]')
STOP = set('من في على عن الى إلى ان أن إن ما لا هل هو هي هم كان كانت هذا هذه ذلك تلك التي الذي الذين مع او أو ثم قد كل بعض بين عند حتى اي أي كما لكن بل غير سوف لم لن انه أنه يكون تكون به بها له لها فيه فيها عليها عليه منه منها'.split())

def norm(s):
    s = DIAC.sub('', s or '')
    s = re.sub(r'[\u0623\u0625\u0622\u0671]', '\u0627', s)
    s = s.replace('\u0649', '\u064A').replace('\u0629', '\u0647').replace('\u0624', '\u0648').replace('\u0626', '\u064A')
    s = re.sub(r'[^\w\s]', ' ', s, flags=re.U)
    return re.sub(r'\s+', ' ', s).strip()

def stem(t):
    if len(t) > 5 and re.match(r'^(وال|بال|كال|فال)', t): t = t[3:]
    elif len(t) > 4 and re.match(r'^(ال|لل)', t): t = re.sub(r'^(ال|لل)', '', t)
    if len(t) > 4: t = re.sub(r'(ات|ون|ين|ها|هم|كم|نا|ه|ي)$', '', t)
    return t or 'x'

def toks(s):
    return [stem(w) for w in norm(s).split() if len(w) > 1 and w not in STOP]

class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.tf, self.dl, self.df = [], [], Counter()
        for d in docs:
            c = Counter(toks(d['text']))
            self.tf.append(c); self.dl.append(sum(c.values()))
            for t in c: self.df[t] += 1
        self.N = len(docs); self.avg = sum(self.dl) / max(1, self.N)
    def idf(self, t):
        df = self.df.get(t, 0)
        return math.log(1 + (self.N - df + 0.5) / (df + 0.5))
    def search(self, q, k=12):
        qt = toks(q); scores = []
        for i, c in enumerate(self.tf):
            s = 0.0
            for t in qt:
                f = c.get(t, 0)
                if f:
                    s += self.idf(t) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avg))
            scores.append((s, i))
        scores.sort(reverse=True)
        return [{'n': self.docs[i]['n'], 'text': self.docs[i]['text'], 'score': s} for s, i in scores[:k] if s > 0]

def gemini(prompt, key, model='gemini-2.5-flash', max_tokens=800, temperature=0.2):
    body = json.dumps({'contents': [{'parts': [{'text': prompt}]}],
                       'generationConfig': {'temperature': temperature, 'maxOutputTokens': max_tokens}}).encode()
    req = urllib.request.Request(
        'https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent' % model,
        data=body, headers={'x-goog-api-key': key, 'content-type': 'application/json'})
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.load(r)
    try:
        return d['candidates'][0]['content']['parts'][0]['text'].strip()
    except Exception:
        return ''

RERANK = """أنت مُرتِّب نتائج. لديك سؤال ومقاطع مرقّمة من الدستور المصري ٢٠١٤.
اختر أرقام المقاطع التي تحتوي فعلاً على ما يجيب السؤال، الأقرب أولاً.
أخرج أرقام المقاطع فقط مفصولة بفواصل، بلا كلام آخر. إن لم يكن فيها جواب أخرج: لا شيء
السؤال: {q}
المقاطع:
{ctx}"""

ANSWER = """أنت مساعد يعمل على دستور جمهورية مصر العربية ٢٠١٤ فقط.
القواعد:
- استخدم المقاطع المعطاة وحدها. لا تعتمد على أي معرفة من خارجها.
- بعد كل معلومة اكتب رقم المادة بين قوسين هكذا (مادة ١٤٠).
- إن لم يوجد الجواب في المقاطع اكتب فقط: الدستور لا يذكر ذلك.
- عربية فصحى، ثلاثة أسطر كحد أقصى، بلا مقدمات ولا تكرار للسؤال.
السؤال: {q}
المقاطع:
{ctx}"""

REWRITE = """أعد صياغة هذا السؤال كمصطلحات بحث قانونية قصيرة تفيد في البحث داخل نص الدستور.
أخرج الاستعلام فقط في سطر واحد بلا شرح.
السؤال: {q}"""

class Sanad:
    def __init__(self, articles, key):
        self.articles = articles
        self.by_n = {a['n']: a['text'] for a in articles}
        self.bm25 = BM25(articles)
        self.key = key
        self.trace = []

    def _ctx(self, hits):
        return '\n\n'.join('[مادة %d] %s' % (h['n'], h['text'][:900]) for h in hits)

    def ask(self, q, rounds=2):
        self.trace = []
        hits = self.bm25.search(q, 12)
        self.trace.append({'step': 'retrieve', 'query': q, 'kept': [h['n'] for h in hits]})
        answer = ''
        for r in range(rounds):
            picks = gemini(RERANK.format(q=q, ctx=self._ctx(hits)), self.key, max_tokens=120, temperature=0)
            nums = [int(x) for x in re.findall(r'\d{1,3}', picks)]
            reranked = [h for n in nums for h in hits if h['n'] == n][:6] or hits[:6]
            self.trace.append({'step': 'rerank', 'kept': [h['n'] for h in reranked]})
            answer = gemini(ANSWER.format(q=q, ctx=self._ctx(reranked)), self.key)
            if answer and 'لا يذكر ذلك' not in answer:
                return {'answer': answer, 'sources': reranked, 'trace': self.trace}
            if r + 1 < rounds:
                q2 = gemini(REWRITE.format(q=q), self.key, max_tokens=80, temperature=0.3)
                if q2:
                    hits = self.bm25.search(q2, 12)
                    self.trace.append({'step': 'retry_retrieve', 'query': q2, 'kept': [h['n'] for h in hits]})
        return {'answer': answer or 'الدستور لا يذكر ذلك.', 'sources': hits[:6], 'trace': self.trace}
