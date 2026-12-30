from pathlib import Path
import csv,json,statistics
root=Path(__file__).resolve().parent
base=root/'results/evaluation'
def read(p):return json.loads((base/p).read_text(encoding='utf-8-sig'))
def keyed(a):
 d={x['question_id']:x for x in a}
 assert len(d)==len(a)==30
 return d
qs=keyed(read(root/'data/evaluation/questions_ai_review.json'))
ans=keyed(read('batch_answers.json'))
ret=keyed(read('batch_retrieval.json'))
scores=read('ragas_results.json')
assert set(scores)=={k for k,q in qs.items() if q['answerable']}
hits=[];recall=[];rr=[]
for k,q in qs.items():
 a=ans[k]
 assert q['question']==a['query'] and len(a['results'])==5
 assert [x['chunk_id'] for x in a['results']]==[x['chunk_id'] for x in ret[k]['results']],k
 if not q['answerable']:continue
 assert scores[k]['answer']==a['answer']
 gold={(x['doc_id'],int(x['page'])) for x in q['evidence']}
 got=[(x['doc_id'],int(x['page'])) for x in ret[k]['results']]
 hits.append(bool(gold & set(got)))
 recall.append(len(gold & set(got))/len(gold))
 rr.append(next((1/i for i,x in enumerate(got,1) if x in gold),0))
mean=statistics.mean
print('Hit@5:',sum(hits),'/',len(hits),'Recall@5:',round(mean(recall),4),'MRR@5:',round(mean(rr),4))
assert (sum(hits),len(hits),round(mean(recall),4),round(mean(rr),4))==(22,27,0.642,0.5957)
for f in ['faithfulness','context_relevance','answer_relevancy']:
 v=mean(x[f] for x in scores.values())
 assert abs(v-read('ragas_summary.json')[f]['mean'])<1e-6
 print(f,round(v,4))
with (base/'manual.csv').open(encoding='utf-8-sig') as stream:rows=list(csv.DictReader(stream))
assert len(rows)==30 and {x['题号'] for x in rows}==set(qs)
for prefix in ['原','']:
 a=[float(x[prefix+'回答得分']) for x in rows]
 b=[float(x[prefix+'引用支持度']) for x in rows]
 print('original' if prefix else 'reviewed',a.count(1),'/30',round(mean(a),4),round(mean(b),4))

