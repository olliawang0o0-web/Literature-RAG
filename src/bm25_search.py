import json
import re
import time
import numpy as np
from pathlib import Path
from rank_bm25 import BM25Okapi

# 1. 设置项目路径
ROOT = Path(__file__).resolve().parents[1]

chunk_file = ROOT / "data/processed/chunks.jsonl"

# 2. 加载文本块
with open(chunk_file, "r", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

print("=" * 60)
print("文本块数量：", len(chunks))


# 3. 定义英文分词函数
def tokenize(text):
    text = text.lower()
    return re.findall(r"[a-z0-9]+", text)


# 4. 对所有文本块进行分词
tokenized_corpus = [
    tokenize(chunk["text"])
    for chunk in chunks
]

# 5. 构建BM25索引
start_time = time.perf_counter()

bm25 = BM25Okapi(
    tokenized_corpus,
    k1=1.5,
    b=0.75
)

build_time = time.perf_counter() - start_time

print("BM25索引构建成功")
print("索引文档数量：", bm25.corpus_size)
print("词汇表大小：", len(bm25.idf))
print("平均文档长度：", round(bm25.avgdl, 2))
print("索引构建时间：", round(build_time * 1000, 4), "ms")


# 6. 定义BM25检索函数
def search(query, top_k=5):

    query_tokens = tokenize(query)

    start = time.perf_counter()

    # 计算每个文本块的BM25得分
    scores = bm25.get_scores(query_tokens)

    # 按分数从高到低排列
    top_indices = np.argsort(-scores)[:top_k]

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 60)
    print("检索问题：", query)
    print("分词结果：", query_tokens)
    print("BM25检索耗时：", round(elapsed * 1000, 4), "ms")
    print("=" * 60)

    results = []

    # 7. 输出检索结果
    for rank, idx in enumerate(top_indices, start=1):

        chunk = chunks[int(idx)]

        result = {
            "rank": rank,
            "score": float(scores[idx]),
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["doc_id"],
            "page": chunk["page"],
            "text": chunk["text"]
        }

        results.append(result)

        print(f"\n检索排名：Top-{rank}")
        print("文献编号：", chunk["doc_id"])
        print("所在页码：", chunk["page"])
        print("BM25得分：", round(float(scores[idx]), 4))
        print("原文内容：", chunk["text"][:300])
        print("-" * 60)

    return results


# 8. 执行测试
if __name__ == "__main__":

    query = "What is retrieval augmented generation?"

    results = search(query, top_k=5)

    # 9. 保存实验结果
    result_file = ROOT / "results/bm25_search.json"

    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "query": query,
                "results": results
            },
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n检索结果已保存：", result_file)