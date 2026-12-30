import os
import json
import time
import asyncio
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextRelevance


# 1. 设置项目根目录
ROOT = Path(__file__).resolve().parents[1]


# 2. 加载环境变量
load_dotenv(ROOT / ".env")

api_key = os.getenv("DEEPSEEK_API_KEY")
base_url = os.getenv("DEEPSEEK_BASE_URL")
model_name = os.getenv("DEEPSEEK_MODEL")

if not all([api_key, base_url, model_name]):
    raise ValueError("请检查.env配置文件")


# 3. 创建DeepSeek客户端
client = AsyncOpenAI(
    api_key=api_key,
    base_url=base_url,
    timeout=90,
    max_retries=0
)


# 4. 配置RAGAS评价模型
llm = llm_factory(
    model=model_name,
    provider="openai",
    client=client,
    adapter="instructor",
    max_tokens=4096
)


# 5. 读取批量问答结果
input_file = ROOT / "results/evaluation/batch_answers.json"

with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)


# 6. 选择Q001作为测试问题
item = next(
    x for x in data
    if x["question_id"] == "Q001"
)

question = item["query"]

contexts = [
    result["text"]
    for result in item["results"]
]


# 7. 输出实验基本信息
print("=" * 60)
print("RAGAS上下文相关性评价实验")
print("=" * 60)

print("问题编号：", item["question_id"])
print("测试问题：", question)
print("检索证据数量：", len(contexts))
print("评价模型：", model_name)

print("=" * 60)


# 8. 输出检索文献来源
print("检索文献来源")

for i, result in enumerate(item["results"], start=1):

    print(
        f"[{i}] 文献编号：{result['doc_id']} "
        f"第{result['page']}页"
    )

print("=" * 60)


# 9. 执行上下文相关性评价
async def evaluate():

    try:
        metric = ContextRelevance(llm=llm)

        print("\n正在进行上下文相关性评价...")

        start_time = time.perf_counter()

        result = await metric.ascore(
            user_input=question,
            retrieved_contexts=contexts
        )

        elapsed = time.perf_counter() - start_time

        score = float(result.value)

        print("\n" + "=" * 60)
        print("上下文相关性评价完成")
        print("=" * 60)

        print("Context Relevance得分：", round(score, 4))
        print("评价耗时：", round(elapsed, 3), "秒")

        print("=" * 60)


        # 10. 保存评价结果
        output_data = {
            "question_id": item["question_id"],
            "question": question,
            "metric": "ContextRelevance",
            "score": score,
            "context_count": len(contexts),
            "evaluation_model": model_name,
            "evaluation_time": elapsed
        }

        output_file = (
            ROOT / "results/evaluation/context_test.json"
        )

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(
                output_data,
                f,
                ensure_ascii=False,
                indent=2
            )

        print("评价结果已保存：", output_file)

    finally:
        await client.close()


# 11. 程序入口
if __name__ == "__main__":
    asyncio.run(evaluate())