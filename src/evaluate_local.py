"""Offline pilot. Exact evidence chunk matches, macro average on answerable questions."""
import os, csv, json, io, statistics
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter
os.environ["HF_HUB_OFFLINE"]="1"
root=Path(__file__).resolve().parents[1]
out=root/"results/evaluation"
out.mkdir(exist_ok=True,parents=True)
qs=json.loads((root/"data/evaluation/questions_review.json").read_text(encoding="utf-8-sig"))
with redirect_stdout(io.StringIO()):
    from hybrid_search import vector_search,bm25_search,rrf_fusion
    from reranker import rerank
known={json.loads(line)["chunk_id"] for line in (root/"data/processed/chunks.jsonl").read_text(encoding="utf8").splitlines()}
rows=[]
def timed(fn,*args):
    start=perf_counter()
    with redirect_stdout(io.StringIO()):
        result=fn(*args)
    return result,(perf_counter()-start)*1000

# Warm up both retrieval branches and the reranker.
v,_=timed(vector_search,qs[0]["question"],20)
timed(bm25_search,qs[0]["question"],20)
timed(rerank,qs[0]["question"],rrf_fusion(v,[])[:4],4)
for q in qs:
    if not q["answerable"]:
        continue
    gold={e["chunk_id"] for e in q["evidence"]}
    assert gold and gold<=known
    query=q["question"]
    b,tb=timed(bm25_search,query,20)
    v,tv=timed(vector_search,query,20)
    h,th=timed(rrf_fusion,v,b,60)
    (r,_,_),tr=timed(rerank,query,h[:20],5)
    for method,hits,ms in [("BM25",b,tb),("FAISS",v,tv),("RRF",h,tb+tv+th),("RRF+Rerank",r,tb+tv+th+tr)]:
        ids=[x["chunk_id"] for x in hits[:5]]
        assert len(set(ids))==5 and set(ids)<=known
        ranks=[i for i,x in enumerate(ids,1) if x in gold]
        rows.append(dict(question_id=q["question_id"],method=method,hit1=int(ids[0] in gold),hit5=int(bool(ranks)),recall5=len(ranks)/len(gold),mrr5=1/ranks[0] if ranks else 0,ms=ms,gold=";".join(sorted(gold)),top5=";".join(ids)))
def save(name,data):
    with (out/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=data[0])
        w.writeheader()
        w.writerows(data)
summary=[]
for method in dict.fromkeys(row["method"] for row in rows):
    group=[row for row in rows if row["method"]==method]
    summary.append(dict(method=method,n=len(group),**{k:round(statistics.mean(x[k] for x in group),5) for k in ("hit1","hit5","recall5","mrr5","ms")}))
save("pilot_details.csv",rows)
save("pilot_summary.csv",summary)
for x in summary:
    print(x)

