import os
import json
import asyncio
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness

# 1. 设置项目路径
ROOT = Path(__file__).resolve().parents[1]

# 2. 加载环境变量
load_dotenv(ROOT / ".env")

# 3. 创建DeepSeek客户端
client = AsyncOpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url=os.environ["DEEPSEEK_BASE_URL"],
    timeout=90,
    max_retries=0
)

# 4. 配置RAGAS评价模型
llm = llm_factory(
    model=os.environ["DEEPSEEK_MODEL"],
    provider="openai",
    client=client,
    adapter="instructor",
    max_tokens=4096
)

# 5. 读取批量问答结果
input_file = ROOT / "results/evaluation/batch_answers.json"

with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)

# 6. 选择第一道问题
item = data[0]

question = item["query"]
answer = item["answer"]

contexts = [
    result["text"]
    for result in item["results"]
]

print("=" * 60)
print("RAGAS忠实度评价实验")
print("=" * 60)

print("问题编号：", item["question_id"])
print("测试问题：", question)
print("检索证据数量：", len(contexts))
print("模型回答：", answer)

# 7. 执行忠实度评价
async def evaluate():

    metric = Faithfulness(llm=llm)

    print("\n正在进行忠实度评价...")

    result = await metric.ascore(
        user_input=question,
        response=answer,
        retrieved_contexts=contexts
    )

    print("=" * 60)
    print("评价完成")
    print("Faithfulness得分：", result.value)
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(evaluate())