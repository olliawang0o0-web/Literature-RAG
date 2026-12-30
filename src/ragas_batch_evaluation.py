import os
import json
import csv
import time
import math
import asyncio
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv
from openai import AsyncOpenAI


# ==================================================
# 1. 项目路径与环境配置
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

os.environ["HF_HOME"] = str(ROOT / "cache/huggingface")
os.environ["HF_HUB_OFFLINE"] = "1"

from sentence_transformers import SentenceTransformer
from ragas.llms import llm_factory
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.metrics.collections import (
    Faithfulness,
    ContextRelevance,
    AnswerRelevancy
)

load_dotenv(ROOT / ".env")

api_key = os.getenv("DEEPSEEK_API_KEY")
base_url = os.getenv("DEEPSEEK_BASE_URL")
model_name = os.getenv("DEEPSEEK_MODEL")

if not all([api_key, base_url, model_name]):
    raise ValueError("请检查.env配置文件")


# ==================================================
# 2. 实验参数配置
# ==================================================

# True：测试前两道题
# False：正式评价全部可回答问题
TEST_MODE = False

TEST_COUNT = 2

# 每个指标失败后额外重试次数
MAX_RETRIES = 1

# 反向生成问题数量
STRICTNESS = 3

# 结果保存目录
OUTPUT_DIR = ROOT / "results/evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

JSON_FILE = OUTPUT_DIR / "ragas_results.json"
CSV_FILE = OUTPUT_DIR / "ragas_results.csv"
SUMMARY_FILE = OUTPUT_DIR / "ragas_summary.json"
ERROR_FILE = OUTPUT_DIR / "ragas_errors.jsonl"


# ==================================================
# 3. 创建DeepSeek客户端
# ==================================================

client = AsyncOpenAI(
    api_key=api_key,
    base_url=base_url,
    timeout=120,
    max_retries=0
)

llm = llm_factory(
    model=model_name,
    provider="openai",
    client=client,
    adapter="instructor",
    max_tokens=8192
)


# ==================================================
# 4. 定义本地BGE向量模型
# ==================================================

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


print("=" * 60)
print("正在加载BGE向量模型...")

embeddings = LocalBGE()

print("BGE向量模型加载成功！")
print("=" * 60)


# ==================================================
# 5. 初始化三个评价指标
# ==================================================

faithfulness_metric = Faithfulness(
    llm=llm
)

context_metric = ContextRelevance(
    llm=llm
)

answer_metric = AnswerRelevancy(
    llm=llm,
    embeddings=embeddings,
    strictness=STRICTNESS
)

# 保持反向问题与原始问题的语言一致
answer_metric.prompt.instruction += (
    "\nIMPORTANT: Always generate the question "
    "in English, regardless of the language "
    "of the provided answer."
)


# ==================================================
# 6. 读取问答结果和评测题库
# ==================================================

answer_file = OUTPUT_DIR / "batch_answers.json"

question_file = (
    ROOT / "data/evaluation/questions_ai_review.json"
)

with open(answer_file, encoding="utf-8") as f:
    answers = json.load(f)

with open(question_file, encoding="utf-8") as f:
    questions = json.load(f)

question_map = {
    q["question_id"]: q
    for q in questions
}

# 检查编号是否重复或缺失
assert len(question_map) == len(questions)

assert len({
    item["question_id"] for item in answers
}) == len(answers)

assert set(question_map) == {
    item["question_id"] for item in answers
}

# 仅评价可回答问题
evaluation_data = [
    item for item in answers
    if question_map[item["question_id"]]["answerable"]
]

total_answerable = len(evaluation_data)

if TEST_MODE:
    evaluation_data = evaluation_data[:TEST_COUNT]

print("问答记录总数：", len(answers))
print("可回答问题数量：", total_answerable)
print("不可回答问题数量：", len(answers) - total_answerable)
print("本次评价问题数量：", len(evaluation_data))
print("评价模型：", model_name)
print("测试模式：", TEST_MODE)

print("=" * 60)


# ==================================================
# 7. 读取已有结果，实现断点续跑
# ==================================================

if JSON_FILE.exists():

    with open(JSON_FILE, encoding="utf-8") as f:
        results = json.load(f)

    print("检测到已有评价记录：", len(results))

else:

    results = {}

METRICS = [
    "faithfulness",
    "context_relevance",
    "answer_relevancy"
]


# ==================================================
# 8. 保存评价结果
# ==================================================

def save_json():

    temp_file = JSON_FILE.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as f:

        json.dump(
            results,
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )

    temp_file.replace(JSON_FILE)


def save_csv():

    with open(
        CSV_FILE,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "问题编号",
            "问题类型",
            "英文问题",
            "忠实度",
            "上下文相关性",
            "回答相关性",
            "评价耗时（秒）",
            "是否全部完成"
        ])

        for qid in sorted(results):

            item = results[qid]

            completed = all(
                item.get(k) is not None
                for k in METRICS
            )

            writer.writerow([
                qid,
                item["category"],
                item["question"],
                item.get("faithfulness"),
                item.get("context_relevance"),
                item.get("answer_relevancy"),
                round(item.get("evaluation_time", 0), 3),
                completed
            ])


# ==================================================
# 9. 异常记录
# ==================================================

def save_error(qid, metric_name, error):

    error_data = {
        "question_id": qid,
        "metric": metric_name,
        "error_type": type(error).__name__,
        "time": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    with open(ERROR_FILE, "a", encoding="utf-8") as f:

        f.write(
            json.dumps(
                error_data,
                ensure_ascii=False
            ) + "\n"
        )


# ==================================================
# 10. 单个评价指标计算
# ==================================================

async def calculate_metric(
    metric_name,
    question,
    answer,
    contexts
):

    if metric_name == "faithfulness":

        result = await faithfulness_metric.ascore(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts
        )

    elif metric_name == "context_relevance":

        result = await context_metric.ascore(
            user_input=question,
            retrieved_contexts=contexts
        )

    elif metric_name == "answer_relevancy":

        embeddings.generated_questions = []

        result = await answer_metric.ascore(
            user_input=question,
            response=answer
        )

    else:

        raise ValueError("未知评价指标")

    score = float(result.value)

    if not math.isfinite(score):
        raise ValueError("评价结果不是有效数值")

    return score


# ==================================================
# 11. 包含失败重试的评价函数
# ==================================================

async def evaluate_metric(
    qid,
    metric_name,
    question,
    answer,
    contexts
):

    for attempt in range(MAX_RETRIES + 1):

        try:

            score = await calculate_metric(
                metric_name,
                question,
                answer,
                contexts
            )

            return score

        except Exception as e:

            print(
                f"评价异常：{metric_name}，"
                f"{type(e).__name__}"
            )

            save_error(qid, metric_name, e)

            if attempt < MAX_RETRIES:

                print("等待3秒后重试...")

                await asyncio.sleep(3)

            else:

                print("该指标暂时跳过")

                return None


# ==================================================
# 12. 批量评价主程序
# ==================================================

async def main():

    total_start = time.perf_counter()

    try:

        for index, item in enumerate(
            evaluation_data,
            start=1
        ):

            qid = item["question_id"]

            question = item["query"]
            answer = item["answer"]

            category = question_map[qid]["category"]

            contexts = [
                r["text"]
                for r in item["results"]
            ]

            print("\n" + "=" * 60)

            print(
                f"正在评价 [{index}/{len(evaluation_data)}] "
                f"{qid}"
            )

            print("问题类型：", category)
            print("问题内容：", question)

            print("-" * 60)

            # 创建当前题目的评价记录
            if qid not in results:

                results[qid] = {
                    "question_id": qid,
                    "category": category,
                    "question": question,
                    "answer": answer,
                    "evaluation_model": model_name,
                    "faithfulness": None,
                    "context_relevance": None,
                    "answer_relevancy": None,
                    "generated_questions": [],
                    "evaluation_time": 0
                }

            record = results[qid]

            # 防止复用不同回答的旧评价结果
            if (
                record["answer"] != answer
                or record["question"] != question
                or record["evaluation_model"] != model_name
            ):
                raise ValueError(
                    f"{qid}的回答或评价配置发生变化，"
                    "请先备份已有评价结果"
                )

            # 依次计算三个指标
            for metric_name in METRICS:

                # 已完成的指标直接跳过
                if record.get(metric_name) is not None:

                    print(
                        f"{metric_name} 已完成，跳过"
                    )

                    continue

                print(f"正在计算 {metric_name} ...")

                start = time.perf_counter()

                score = await evaluate_metric(
                    qid,
                    metric_name,
                    question,
                    answer,
                    contexts
                )

                elapsed = time.perf_counter() - start

                record[metric_name] = score

                record["evaluation_time"] += elapsed

                if metric_name == "answer_relevancy":

                    record["generated_questions"] = (
                        embeddings.generated_questions
                    )

                if score is not None:

                    print(
                        f"{metric_name} 得分："
                        f"{score:.4f}"
                    )

                # 每完成一个指标立即保存
                save_json()

            save_csv()

            print("-" * 60)
            print("当前问题评价结束")

        # ==================================================
        # 13. 统计整体评价结果
        # ==================================================

        total_elapsed = time.perf_counter() - total_start

        current_records = [
            results[item["question_id"]]
            for item in evaluation_data
        ]

        completed_count = sum(
            all(r.get(k) is not None for k in METRICS)
            for r in current_records
        )

        summary = {
            "evaluation_model": model_name,
            "embedding_model": "BAAI/bge-small-en-v1.5",
            "test_mode": TEST_MODE,
            "question_count": len(current_records),
            "completed_count": completed_count,
            "current_run_time": total_elapsed
        }

        print("\n" + "=" * 60)
        print("RAGAS批量评价结束")
        print("=" * 60)

        print("本次评价范围：", len(current_records))
        print("全部指标完成题数：", completed_count)

        print(
            "本次运行耗时：",
            round(total_elapsed, 3),
            "秒"
        )

        print("-" * 60)

        for metric_name in METRICS:

            values = [
                r[metric_name]
                for r in current_records
                if r.get(metric_name) is not None
            ]

            if values:

                average = mean(values)

                summary[metric_name] = {
                    "mean": average,
                    "max": max(values),
                    "min": min(values),
                    "valid_count": len(values)
                }

                print(
                    f"{metric_name} 平均得分："
                    f"{average:.4f}"
                )

                print(
                    f"有效样本数量：{len(values)}"
                )

            else:

                summary[metric_name] = None

                print(f"{metric_name} 暂无有效结果")

        with open(
            SUMMARY_FILE,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                summary,
                f,
                ensure_ascii=False,
                indent=2
            )

        print("=" * 60)
        print("详细结果：", JSON_FILE)
        print("评价表格：", CSV_FILE)
        print("统计结果：", SUMMARY_FILE)

    finally:

        await client.close()


# ==================================================
# 14. 程序入口
# ==================================================

if __name__ == "__main__":

    asyncio.run(main())