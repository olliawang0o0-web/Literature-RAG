import json
import time
import io
from pathlib import Path
from contextlib import redirect_stdout

# 导入之前编写的检索函数
from vector_search import search as vector_search
from bm25_search import search as bm25_search

# 1. 设置项目路径
ROOT = Path(__file__).resolve().parents[1]

# 2. 设置实验参数
RRF_K = 60
CANDIDATE_K = 20
TOP_K = 5


# 3. 定义RRF融合函数
def rrf_fusion(vector_results, bm25_results, k=60):

    candidates = {}

    # 遍历两种检索结果
    for source, results in [
        ("vector", vector_results),
        ("bm25", bm25_results)
    ]:

        for rank, item in enumerate(results, start=1):

            chunk_id = item["chunk_id"]

            # 根据唯一文本块编号去重
            if chunk_id not in candidates:

                candidates[chunk_id] = {
                    "chunk_id": chunk_id,
                    "doc_id": item["doc_id"],
                    "page": item["page"],
                    "text": item["text"],
                    "vector_rank": None,
                    "bm25_rank": None,
                    "rrf_score": 0.0
                }

            # 保存原始排名
            candidates[chunk_id][
                f"{source}_rank"
            ] = rank

            # 计算RRF得分
            candidates[chunk_id][
                "rrf_score"
            ] += 1 / (k + rank)

    # 按融合得分降序排列
    ranked_results = sorted(
        candidates.values(),
        key=lambda x: (-x["rrf_score"], x["chunk_id"])
    )

    # 添加融合后的排名
    for rank, item in enumerate(ranked_results, start=1):
        item["rank"] = rank

    return ranked_results


# 4. 定义混合检索函数
def hybrid_search(query, top_k=5, candidate_k=20):

    start_time = time.perf_counter()

    # 隐藏两个原始检索函数的详细输出
    with redirect_stdout(io.StringIO()):

        vector_results = vector_search(
            query,
            top_k=candidate_k
        )

        bm25_results = bm25_search(
            query,
            top_k=candidate_k
        )

    # 执行RRF排名融合
    fusion_start = time.perf_counter()

    fused_results = rrf_fusion(
        vector_results,
        bm25_results,
        k=RRF_K
    )

    fusion_time = time.perf_counter() - fusion_start

    total_time = time.perf_counter() - start_time

    # 统计两种方法共同召回的文本块
    common_count = sum(
        item["vector_rank"] is not None
        and item["bm25_rank"] is not None
        for item in fused_results
    )

    print("=" * 60)
    print("RRF混合检索完成")
    print("=" * 60)

    print("检索问题：", query)
    print("FAISS候选数量：", len(vector_results))
    print("BM25候选数量：", len(bm25_results))
    print("共同召回文本块：", common_count)
    print("去重后候选数量：", len(fused_results))
    print("RRF参数：", RRF_K)

    print(
        "融合耗时：",
        round(fusion_time * 1000, 4),
        "ms"
    )

    print(
        "混合检索总耗时：",
        round(total_time * 1000, 4),
        "ms"
    )

    # 输出最终Top-K结果
    final_results = fused_results[:top_k]

    for item in final_results:

        print("\n" + "-" * 60)

        print("融合排名：Top-", item["rank"])
        print("文本块编号：", item["chunk_id"])
        print("文献编号：", item["doc_id"])
        print("所在页码：", item["page"])

        print("FAISS原始排名：", item["vector_rank"])
        print("BM25原始排名：", item["bm25_rank"])

        print(
            "RRF得分：",
            round(item["rrf_score"], 6)
        )

        print("原文内容：", item["text"][:300])

    return final_results, fused_results


# 5. 执行实验
if __name__ == "__main__":

    query = "What is retrieval augmented generation?"

    results, candidates = hybrid_search(
        query,
        top_k=TOP_K,
        candidate_k=CANDIDATE_K
    )

    # 6. 保存实验结果
    output_file = ROOT / "results/hybrid_search.json"

    with open(output_file, "w", encoding="utf-8") as f:

        json.dump(
            {
                "query": query,
                "rrf_k": RRF_K,
                "candidate_k": CANDIDATE_K,
                "top_k": TOP_K,
                "results": results,
                "candidates": candidates
            },
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 60)
    print("混合检索结果已保存：", output_file)