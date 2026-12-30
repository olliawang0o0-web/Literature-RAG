# 基于检索增强生成（RAG）的科研文献问答系统设计与实现

使用 Python 3.11，在克隆后的项目根目录运行。建议在单独副本中重做实验，避免覆盖原记录。公开版保留证据编号和页码，不含论文全文、片段原文、模型权重或向量索引。
## 免密钥核查
运行 python verify.py。仅需标准库。检查 30 题对应关系、前五条排名与答案证据一致性，复算 27 道可回答题的页级指标，汇总既有 RAGAS 结果及人工评分。manual.csv 保留原分和 AI 辅助复核后的分数。此步骤不生成新答案。

## 本地检索与网页
新建虚拟环境并激活，执行 python -m pip install -r requirements.txt。依赖版本源于原实验环境，若 CPU 版 PyTorch 不在默认源，请按平台安装兼容 CPU 版。详见 results/report_v1/versions.txt。
在项目根目录用 PowerShell 设置 $env:HF_HUB_CACHE="$PWD/cache/huggingface/hub"。可改为已有 Hugging Face hub 缓存的绝对路径。权重未打包。若本地无权重且允许联网，可在同一窗口运行
python -c "from huggingface_hub import snapshot_download; [snapshot_download(x) for x in ['BAAI/bge-small-en-v1.5','cross-encoder/ms-marco-MiniLM-L-6-v2','BAAI/bge-base-en-v1.5']]"

## 重建索引
将以下论文按编号命名为 PDF 文件，放入 data/pdf/ 目录。

- [2004.04906](https://arxiv.org/abs/2004.04906)
- [2005.11401](https://arxiv.org/abs/2005.11401)
- [2007.01282](https://arxiv.org/abs/2007.01282)
- [2309.15217](https://arxiv.org/abs/2309.15217)
- [2310.11511](https://arxiv.org/abs/2310.11511)

```powershell
python src/prepare.py
python src/chunking_token.py
python src/embedding.py
python src/vector_search.py
python -m streamlit run app.py
```

比较分块策略时，分别运行 chunking.py 和 chunking_token.py，每次切分后执行 embedding.py，将 chunks.jsonl、embeddings.npy 和 chunk_ids.json 分别备份至 results/word_200 和 results/token_384。最后恢复 384 词元配置，运行 python restore_evidence.py 补回题集证据，再运行 src 目录下的 compare_chunks_local.py、compare_embeddings_local.py 和 compare_topk_local.py。
重新生成答案前必须先运行 python src/batch_generation.py 恢复检索原文。
## 可选远端调用
将 .env.example 复制为 .env，填入自己的三项配置。请勿分享密钥。生成和评分会向模型服务发送问题及证据并可能计费。只在独立副本操作。先跑 batch_generation.py，再跑 batch_answer.py。重新评分前另存并移出副本中 results/evaluation 下旧的 ragas_results.json、ragas_results.csv、ragas_summary.json，运行 python src/ragas_batch_evaluation.py。新答案需重新人工评分。
