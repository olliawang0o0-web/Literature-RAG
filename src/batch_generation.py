import time
import io
from contextlib import redirect_stdout
from hybrid_search import hybrid_search
from reranker import rerank
import json
from pathlib import Path

# 1. 设置项目根目录
ROOT = Path(__file__).resolve().parents[1]

# 2. 设置评测数据集路径
question_file = ROOT / "data/evaluation/questions_ai_review.json"

# 3. 读取评测数据集
with open(question_file, "r", encoding="utf-8") as f:
    questions = json.load(f)

# 4. 统计问题数量
answerable_count = sum(q["answerable"] for q in questions)
unanswerable_count = len(questions) - answerable_count

print("=" * 60)
print("评测数据集加载成功")
print("=" * 60)
print("问题总数：", len(questions))
print("可回答问题数量：", answerable_count)
print("不可回答问题数量：", unanswerable_count)
print("=" * 60)

# 5. 遍历所有测试问题
for item in questions:
    print("问题编号：", item["question_id"])
    print("问题类型：", item["category"])
    print("英文问题：", item["question"])
    print("是否可回答：", item["answerable"])
    print("-" * 60)

print("全部问题读取完成！")

# 6. 批量检索
batch_results = []

print("\n" + "=" * 60)
print("开始批量检索")
print("=" * 60)

total_start = time.perf_counter()

for index, item in enumerate(questions, start=1):

    query = item["question"]
    question_id = item["question_id"]

    print(f"\n正在处理 [{index}/{len(questions)}] {question_id}")
    print("问题：", query)

    start_time = time.perf_counter()

    # 混合检索与重排序
    with redirect_stdout(io.StringIO()):

        _, candidates = hybrid_search(
            query,
            top_k=5,
            candidate_k=20
        )

        reranked_results, _, _ = rerank(
            query,
            candidates[:20],
            top_k=5
        )

    elapsed = time.perf_counter() - start_time

    # 保存单个问题的检索结果
    result = {
        "question_id": question_id,
        "query": query,
        "category": item["category"],
        "answerable": item["answerable"],
        "retrieval_time": elapsed,
        "results": reranked_results
    }

    batch_results.append(result)

    print("返回文本块数量：", len(reranked_results))
    print("检索耗时：", round(elapsed, 4), "秒")

    print("Top-1 文献编号：", reranked_results[0]["doc_id"])
    print("Top-1 页码：", reranked_results[0]["page"])

# 7. 保存批量检索结果
output_file = ROOT / "results/evaluation/batch_retrieval.json"

output_file.parent.mkdir(parents=True, exist_ok=True)

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(
        batch_results,
        f,
        ensure_ascii=False,
        indent=2
    )

# 8. 统计实验结果
total_elapsed = time.perf_counter() - total_start

print("\n" + "=" * 60)
print("批量检索完成")
print("=" * 60)

print("处理问题数量：", len(batch_results))
print("总检索耗时：", round(total_elapsed, 3), "秒")

print(
    "平均检索耗时：",
    round(total_elapsed / len(batch_results), 3),
    "秒"
)

print("结果保存位置：", output_file)