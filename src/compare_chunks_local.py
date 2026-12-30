"""Paired retrieval comparison. Page metrics plus a shared text-span proxy."""
import os,json,csv,re,statistics
from pathlib import Path
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
root=Path(__file__).resolve().parents[1]
os.environ.update(HF_HOME=str(root/'cache/huggingface'),HF_HUB_OFFLINE='1')
from sentence_transformers import SentenceTransformer,CrossEncoder
def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))
def lines(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8-sig').splitlines()]
def page(c):
    return (c.get('doc_id',c.get('id')),c['page'])
def clean(t):
    return re.sub(r'\s+',' ',t).strip()
pages={page(p):clean(p['text']) for p in lines(root/'data/processed/pages.jsonl')}
def span(c):
    t=clean(c['text'])
    s=pages[page(c)].index(t)
    return s,s+len(t)
qs=[q for q in read(root/'data/evaluation/questions_ai_review.json') if q['answerable']]
assert len(qs)==27 and len(pages)==76
out=root/'results/evaluation'
def save(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
def tok(t):
    return re.findall('[a-z0-9]+',t.lower())
def data(mode,n):
    d=root/'results'/mode
    c=lines(d/'chunks.jsonl')
    a=np.load(d/'embeddings.npy',allow_pickle=False)
    assert len(c)==n and a.shape==(n,384) and np.allclose(np.linalg.norm(a,axis=1),1,atol=1e-5)
    assert [x['chunk_id'] for x in c]==read(d/'chunk_ids.json') and len(set(read(d/'chunk_ids.json')))==n
    assert set(map(page,c))==set(pages)
    for x in c: span(x)
    return c,a
sets={m:data(m,n) for m,n in [('word_200',285),('token_384',242)]}
for q in qs:
    for e in q['evidence']:span(e)

enc=SentenceTransformer('BAAI/bge-small-en-v1.5',device='cpu',local_files_only=True)
ce=CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2',device='cpu',local_files_only=True)
queries=[enc.encode(['Represent this sentence for searching relevant passages: '+q['question']],normalize_embeddings=True).astype('float32') for q in qs]
rows=[]
summary=[]
for mode,(cs,a) in sets.items():
    index=faiss.IndexFlatIP(384)
    index.add(a)
    bm=BM25Okapi([tok(c['text']) for c in cs],k1=1.5,b=0.75)
    for q,v in zip(qs,queries):
        query=q['question']
        b=np.argsort(-bm.get_scores(tok(query)))[:20]
        d=index.search(v,20)[1][0]
        scores={}
        for ranking in (d,b):
            for i,j in enumerate(ranking,1):
                scores[j]=scores.get(j,0)+1/(60+i)
        h=sorted(scores,key=lambda j:(-scores[j],cs[j]['chunk_id']))[:20]
        pred=ce.predict([[query,cs[j]['text']] for j in h],batch_size=4,show_progress_bar=False)
        r=[h[j] for j in np.argsort(-np.asarray(pred).reshape(-1),kind='stable')]
        gold=set(map(page,q['evidence']))
        for method,ranking in [('BM25',b),('FAISS',d),('RRF',h),('RRF+Rerank',r)]:
            top=[cs[j] for j in ranking[:5]]
            ranks=[i for i,c in enumerate(top,1) if page(c) in gold]
            # Fraction of a single annotated span covered by the union of top-5 spans.
            coverage=[]
            for e in q['evidence']:
                start,end=span(e)
                covered=set()
                for c in top:
                    if page(c)==page(e):
                        x,y=span(c)
                        covered.update(range(max(x,start),min(y,end)))
                coverage.append(len(covered)/(end-start))
            rows.append(dict(mode=mode,method=method,qid=q['question_id'],page_hit1=int(1 in ranks),page_hit5=int(bool(ranks)),page_mrr5=1/ranks[0] if ranks else 0,page_recall5=len(gold&set(map(page,top)))/len(gold),span50_hit5=int(max(coverage)>=.5),best_span_coverage=max(coverage),top5=';'.join(c['chunk_id'] for c in top),gold_pages=';'.join(f'{doc}:{p}' for doc,p in sorted(gold))))
    for method in ['BM25','FAISS','RRF','RRF+Rerank']:
        g=[x for x in rows if x['mode']==mode and x['method']==method]
        assert len(g)==27
        summary.append(dict(mode=mode,method=method,n=len(g),hits=sum(x['page_hit5'] for x in g),**{k:round(statistics.mean(x[k] for x in g),5) for k in ['page_hit1','page_hit5','page_mrr5','page_recall5','span50_hit5']}))
save('chunk_compare_detail.csv',rows)
save('chunk_compare_summary.csv',summary)
print((out/'chunk_compare_summary.csv').read_text(encoding='utf-8-sig'))

