from pathlib import Path
import csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
out=Path(__file__).resolve().parent
d=out.parent/'evaluation'
def read(name):
 with (d/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
c=read('chunk_compare_summary.csv')
e=read('embedding_compare_summary.csv')
t=read('topk_summary.csv')
r=json.loads((d/'ragas_results.json').read_text(encoding='utf8'))
assert len(t)==20 and len(r)==27 and [x['hits'] for x in c[4:]]==[x['hits'] for x in e[:4]]
colors=['#7892ac','#3264ad','#c47823','#008377']
names=['BM25','FAISS','RRF','RRF + 重排序']
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#c6d4dd','text.color':'#163450','xtick.color':'#29475e','ytick.color':'#405a70','pdf.fonttype':42})
pdf=PdfPages(out/'RAG_figures.pdf')
def start(title,note):
 f,a=plt.subplots(figsize=(10,5.6))
 f.subplots_adjust(left=.1,right=.95,top=.76,bottom=.19)
 f.text(.055,.89,title,fontsize=19,weight='bold')
 f.text(.055,.82,note,fontsize=11,color='#526b80')
 a.set_axisbelow(True);a.grid(axis='y',color='#e1eaf0');a.tick_params(length=0,pad=7)
 a.set_ylim(0,1);a.set_yticks(np.arange(6)/5,[str(i*20)+'%' for i in range(6)])
 return f,a
def finish(f,n,foot):
 f.text(.055,.04,foot,fontsize=10,color='#526b80')
 f.savefig(out/(n+'.png'),dpi=300);pdf.savefig(f);plt.close(f)
for data,n,title,labels,foot in [(c,'01_chunks','分块方案与证据页命中率',['200 单词','384 Token'],'单词分块重叠 40 个单词，Token 分块重叠 64 个 Token。两项参数同时变化。'),(e,'02_embedding','向量模型与证据页命中率',['BGE-small','BGE-base'],'固定 384 Token 分块。BM25 不使用向量模型，作为对照。')]:
 f,a=start(title,'27 道可回答题，每题取前 5 个文本块。至少命中一个标注页记为命中。')
 for i in range(2):
  bars=a.bar(np.arange(4)+(i-.5)*.35,[int(x['hits'])/27 for x in data[i*4:i*4+4]],.32,color=colors[1+2*i],label=labels[i])
  a.bar_label(bars,labels=[f'{b.get_height():.1%}' for b in bars],padding=3,fontsize=10)
 a.set_xticks(range(4),names);a.legend(loc='upper right',ncol=2,frameon=False,bbox_to_anchor=(1,1.065))
 finish(f,n,foot)
f,a=start('返回文本块数量与证据页命中率','BGE-small，384 Token 分块。横轴为每题返回的文本块数 K。')
for i,name in enumerate(names):
 g=t[i*5:i*5+5];a.plot([int(x['k']) for x in g],[int(x['hits'])/27 for x in g],color=colors[i],marker='os^D'[i],label=name,lw=2.4,ls=['--','-',':','-'][i])
a.set_xticks([1,3,5,7,10]);a.legend(ncol=4,loc='upper left',frameon=False,fontsize=10)
finish(f,'03_topk','重排序后，K 从 5 增至 10 多命中 2 题，平均检索文本量从 1,749 增至 3,497 个 BGE Token。')
f,a=start('四种检索方法的页级表现','BGE-small，384 Token 分块，K = 5。各项均为 27 道题的平均值。')
a.set_yticks(np.arange(6)/5)
for i,(k,label) in enumerate([('page_hit5','Hit@5'),('page_recall5','Recall@5'),('page_mrr5','MRR@5')]):
 b=a.bar(np.arange(4)+(i-1)*.26,[float(x[k]) for x in c[4:]],.24,label=label,color=colors[[1,3,2][i]])
 a.bar_label(b,fmt='%.3f',fontsize=9,padding=3)
a.set_xticks(range(4),names);a.legend(ncol=3,frameon=False,loc='upper left')
finish(f,'04_retrieval','Hit 衡量是否命中，Recall 衡量标注页覆盖比例，MRR 衡量首次命中的排名。')
f,a=start('RAGAS 自动评价得分分布','每个圆点代表一道题，深色菱形表示均值。仅统计 27 道可回答题。')
a.set_ylim(-.04,1.09);a.set_yticks(np.arange(6)/5)
for i,key in enumerate(['faithfulness','context_relevance','answer_relevancy']):
 y=np.array([v[key] for v in r.values()]);assert np.isfinite(y).all()
 a.scatter(i+np.linspace(-.19,.19,len(y)),y,s=24,color=colors[i+1],alpha=.75)
 a.scatter(i,y.mean(),s=90,color='#142f49',marker='D',zorder=5)
 a.text(i+.23,y.mean()-.06,f'{y.mean():.4f}',ha='center',weight='bold')
a.set_xlim(-.48,2.5);a.set_xticks(range(3),['忠实度','上下文相关性','回答相关性'])
finish(f,'05_ragas','评价模型为 deepseek-flash。回答相关性采用英文反向提问。Q021 和 Q022 的回答相关性均为 0。')
pdf.close()
from PIL import Image
for p in out.glob('*.png'):
 with Image.open(p) as im:print(p.name,im.size);im.verify()
print((out/'RAG_figures.pdf').stat().st_size)
