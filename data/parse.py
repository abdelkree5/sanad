import re, json

raw = open('const_raw.txt', encoding='utf-8').read()

# drop templates and file/image links, keep prose
def clean(s):
    s = re.sub(r'\{\{[^{}]*\}\}', '', s)
    s = re.sub(r'\[\[(?:[^\]|]*\|)?([^\]]*)\]\]', r'\1', s)
    s = re.sub(r"'{2,}", '', s)
    s = re.sub(r'<ref[^>]*>.*?</ref>', '', s, flags=re.S)
    s = re.sub(r'<[^>]+>', '', s)
    s = s.replace('&nbsp;', ' ')
    # drop wikitext section headings that leaked into article bodies (== الفصل الثاني ==)
    s = re.sub(r'=+[^=\n]{2,80}=+', ' ', s)
    s = re.sub(r'[ \t]+', ' ', s)
    return s

parts = re.split(r'=+\s*(?:مادة|المادة)\s*(\d+)\s*=+', raw)
preamble = clean(parts[0])
arts = []
for i in range(1, len(parts)-1, 2):
    n = int(parts[i])
    body = clean(parts[i+1])
    body = re.sub(r'\n{2,}', '\n', body).strip()
    body = re.sub(r'[ \t]+', ' ', body)
    if body:
        arts.append({'n': n, 'text': body})

# dedupe keep first occurrence of each number, keep order
seen=set(); out=[]
for a in arts:
    if a['n'] in seen: continue
    seen.add(a['n']); out.append(a)

print('articles:', len(out), 'numbers', out[0]['n'], '..', out[-1]['n'])
missing = [n for n in range(1, out[-1]['n']+1) if n not in seen]
print('missing:', missing)
print('avg len', sum(len(a['text']) for a in out)//len(out))
json.dump({'source':'https://ar.wikisource.org/wiki/دستور_جمهورية_مصر_العربية_(2014)',
           'title':'دستور جمهورية مصر العربية 2014',
           'preamble': preamble.strip(), 'articles': out}, open('constitution.json','w',encoding='utf-8'), ensure_ascii=False, indent=1)
for a in out[:2]+out[140:142]:
    print('---', a['n'], a['text'][:200])

# served corpus: one article per entry, heading markers already stripped
import json as _json
_json.dump({'title': 'دستور جمهورية مصر العربية 2014',
            'source': 'https://ar.wikisource.org/wiki/دستور_جمهورية_مصر_العربية_(2014)',
            'articles': [{'n': a['n'], 'text': a['text']} for a in out]},
           open('articles.json', 'w', encoding='utf-8'), ensure_ascii=False)
print('wrote articles.json')
