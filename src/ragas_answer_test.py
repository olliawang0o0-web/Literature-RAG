import os
import json
import time
import asyncio
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

# 1. 设置项目路径
ROOT = Path(__file__).resolve().parents[1]

os.environ["HF_HOME"] = str(ROOT / "cache/huggingface")
os.environ["HF_HUB_OFFLINE"] = "1"

from sentence_transformers import SentenceTransformer
from ragas.llms import llm_factory
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.metrics.collections import AnswerRelevancy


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


# 4. 配置评价模型
llm = llm_factory(
    model=model_name,
    provider="openai",
    client=client,
    adapter="instructor",
    max_tokens=4096
)


# 5. 定义本地BGE向量模型接口
class LocalBGE(BaseRagasEmbedding):

    def __init__(self):
        super().__init__()

        self.model = SentenceTransformer(
            "BAAI/bge-small-en-v1.5",
            device="cpu",
            local_files_only=True
        )

        self.generated_questions = []

    def embed_text(self, text, **kwargs):

        vector = self.model.encode(
            text,
            normalize_embeddings=True
        )

        return vector.tolist()

    def embed_texts(self, texts, **kwargs):

        vectors = self.model.encode(
            texts,
            normalize_embeddings=True
        )

        return vectors.tolist()

    async def aembed_text(self, text, **kwargs):

        return self.embed_text(text)

    async def aembed_texts(self, texts, **kwargs):

        self.generated_questions = list(texts)

        return self.embed_texts(texts)


# 6. 加载本地向量模型
print("=" * 60)
print("正在加载BGE向量模型...")

embeddings = LocalBGE()

print("BGE向量模型加载成功！")
print("=" * 60)


# 7. 读取批量问答结果
input_file = ROOT / "results/evaluation/batch_answers.json"

with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)


# 8. 选择测试问题
item = next(
    x for x in data
    if x["question_id"] == "Q001"
)

question = item["query"]
answer = item["answer"]


# 9. 输出实验信息
print("RAGAS回答相关性评价实验")
print("=" * 60)

print("问题编号：", item["question_id"])
print("原始问题：", question)
print("评价模型：", model_name)
print("向量模型：BGE-small-en-v1.5")

print("\n模型回答：")
print(answer)

print("=" * 60)


# 10. 执行回答相关性评价
async def evaluate():

    try:

                # 创建回答相关性评价指标
        metric = AnswerRelevancy(
            llm=llm,
            embeddings=embeddings,
            strictness=3
        )

        # 强制使用英文反向生成问题
        metric.prompt.instruction += (
            "\nIMPORTANT: Always generate the question "
            "in English, regardless of the language "
            "of the provided answer."
        )

        print("\n正在进行回答相关性评价...")

        start_time = time.perf_counter()

        result = await metric.ascore(
            user_input=question,
            response=answer
        )

        elapsed = time.perf_counter() - start_time

        score = float(result.value)

        print("\n" + "=" * 60)
        print("反向生成的问题")
        print("=" * 60)

        for i, q in enumerate(
            embeddings.generated_questions,
            start=1
        ):
            print(f"问题{i}：{q}")

        print("\n" + "=" * 60)
        print("回答相关性评价完成")
        print("=" * 60)

        print("Answer Relevancy得分：", round(score, 4))
        print("评价耗时：", round(elapsed, 3), "秒")

        print("=" * 60)


        # 11. 保存评价结果
        output_data = {
            "question_id": item["question_id"],
            "question": question,
            "answer": answer,
            "metric": "AnswerRelevancy",
            "score": score,
            "strictness": 3,
            "generated_questions": (
                embeddings.generated_questions
            ),
            "embedding_model": "BAAI/bge-small-en-v1.5",
            "evaluation_model": model_name,
            "evaluation_time": elapsed
        }

        output_file = (
            ROOT / "results/evaluation/answer_test_en.json"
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


# 12. 程序入口
if __name__ == "__main__":
    asyncio.run(evaluate())