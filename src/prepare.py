from pathlib import Path
import json,re,hashlib
import pymupdf,faiss,numpy,openai,dotenv
from rank_bm25 import BM25Okapi
root=Path(__file__).resolve().parents[1]
pages=[]
for f in sorted((root/'data/pdf').glob('*.pdf')):
    with pymupdf.open(f) as doc:
        rows=[dict(id=f.stem,page=i,text=p.get_text()) for i,p in enumerate(doc,1)]
    assert sum(len(r['text']) for r in rows)>5000
    print(f.stem,len(rows),rows[0]['text'][:90].encode('ascii','replace').decode().replace('\n',' '))
    pages.extend(rows)
assert len(set(r['id'] for r in pages))==5
(root/'data/processed/pages.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in pages),encoding='utf8')
def tokens(s): return re.findall('[a-z0-9]+',s.lower())
q='dense passage retrieval for open domain question answering'
scores=BM25Okapi([tokens(r['text']) for r in pages]).get_scores(tokens(q))
r=pages[scores.argmax()]
print(len(pages),q,r['id'],r['page'])
