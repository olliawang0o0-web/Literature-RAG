import os
import json
import time
import numpy as np
from pathlib import Path

# 1. 设置项目路径
ROOT = Path(__file__).resolve().parents[1]

os.environ["HF_HOME"] = str(ROOT / "cache/huggingface")

from sentence_transformers import CrossEncoder

# 2. 设置实验参数
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CANDIDATE_K = 20
TOP_K = 5
BATCH_SIZE = 4

# 3. 读取混合检索结果
input_file = ROOT / "results/hybrid_search.json"

with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)

query = data["query"]
candidates = data["candidates"][:CANDIDATE_K]

print("=" * 60)
print("检索问题：", query)
print("重排序候选数量：", len(candidates))
print("=" * 60)

# 4. 加载重排序模型
print("正在加载Cross-Encoder模型...")

model = CrossEncoder(
    MODEL_NAME,
    device="cpu"
)

print("重排序模型加载成功！")


# 5. 定义重排序函数
def rerank(query, candidates, top_k=5):

    # 构造问题与文本对
    pairs = [
        [query, item["text"]]
        for item in candidates
    ]

    # 计算模型推理时间
    start_time = time.perf_counter()

    scores = model.predict(
        pairs,
        batch_size=BATCH_SIZE,
        show_progress_bar=True
    )

    elapsed = time.perf_counter() - start_time

    scores = np.asarray(scores).reshape(-1)

    assert len(scores) == len(candidates)
    assert np.isfinite(scores).all()

    results = []

    # 保存原始排名和重排序得分
    for item, score in zip(candidates, scores):

        result = item.copy()

        result["rrf_rank"] = item["rank"]
        result["rerank_score"] = float(score)

        results.append(result)

    # 按重排序得分从高到低排序
    results.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    # 计算新排名及排名变化
    for rank, item in enumerate(results, start=1):

        item["rerank_rank"] = rank

        item["rank_change"] = (
            item["rrf_rank"] - rank
        )

    print("\n" + "=" * 60)
    print("Cross-Encoder重排序完成")
    print("重排序耗时：", round(elapsed * 1000, 4), "ms")
    print("=" * 60)

    # 输出Top-K结果
    for item in results[:top_k]:

        print("\n" + "-" * 60)

        print("重排序排名：Top-", item["rerank_rank"])
        print("原始RRF排名：", item["rrf_rank"])
        print("排名变化：", item["rank_change"])

        print("文本块编号：", item["chunk_id"])
        print("文献编号：", item["doc_id"])
        print("所在页码：", item["page"])

        print(
            "原始RRF得分：",
            round(item["rrf_score"], 6)
        )

        print(
            "重排序得分：",
            round(item["rerank_score"], 6)
        )

        print("原文内容：", item["text"][:500])

    return results[:top_k], results, elapsed


# 6. 执行重排序实验
if __name__ == "__main__":

    top_results, all_results, elapsed = rerank(
        query,
        candidates,
        top_k=TOP_K
    )

    # 保存实验结果
    output_file = ROOT / "results/rerank_search.json"

    with open(output_file, "w", encoding="utf-8") as f:

        json.dump(
            {
                "query": query,
                "model": MODEL_NAME,
                "candidate_count": len(candidates),
                "top_k": TOP_K,
                "rerank_time_ms": elapsed * 1000,
                "results": top_results,
                "all_results": all_results
            },
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 60)
    print("重排序结果已保存：", output_file)