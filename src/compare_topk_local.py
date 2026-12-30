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
cs,a=data('token_384',242)
mode='bge-small-en-v1.5'
enc=SentenceTransformer('BAAI/'+mode,device='cpu',local_files_only=True)
ce=CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2',device='cpu',local_files_only=True)
lengths=[len(z) for z in enc.tokenizer([c['text'] for c in cs],add_special_tokens=False)['input_ids']]
ks=[1,3,5,7,10]
rows=[]
summary=[]
queries=[enc.encode(['Represent this sentence for searching relevant passages: '+q['question']],normalize_embeddings=True).astype('float32') for q in qs]
index=faiss.IndexFlatIP(a.shape[1])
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
        for k in ks:
            top=[cs[j] for j in ranking[:k]]
            ranks=[i for i,c in enumerate(top,1) if page(c) in gold]
            # Fraction of a single annotated span covered by the union of top-k spans.
            coverage=[]
            for e in q['evidence']:
                start,end=span(e)
                covered=set()
                for c in top:
                    if page(c)==page(e):
                        x,y=span(c)
                        covered.update(range(max(x,start),min(y,end)))
                coverage.append(len(covered)/(end-start))
            rows.append(dict(method=method,qid=q['question_id'],k=k,hit=int(bool(ranks)),mrr=1/ranks[0] if ranks else 0,recall=len(gold&set(map(page,top)))/len(gold),span50=int(max(coverage)>=.5),bge_tokens=sum(lengths[j] for j in ranking[:k]),chunks=';'.join(c['chunk_id'] for c in top)))
with (out/'embedding_compare_detail.csv').open(encoding='utf-8-sig') as f:
    old={(x['method'],x['qid']):x['top5'] for x in csv.DictReader(f) if x['mode']==mode}
assert len(old)==108 and len(rows)==540
assert all(x['chunks']==old[x['method'],x['qid']] for x in rows if x['k']==5)
for method in ['BM25','FAISS','RRF','RRF+Rerank']:
    prev=set()
    for k in ks:
        g=[x for x in rows if x['method']==method and x['k']==k]
        hits={x['qid'] for x in g if x['hit']}
        assert len(g)==27 and prev<=hits
        summary.append(dict(method=method,k=k,n=len(g),hits=len(hits),**{key:round(statistics.mean(x[key] for x in g),5) for key in ['hit','recall','mrr','span50','bge_tokens']},new_hits=';'.join(sorted(hits-prev))))
        prev=hits
save('topk_detail.csv',rows)
save('topk_summary.csv',summary)
print((out/'topk_summary.csv').read_text(encoding='utf-8-sig'))

