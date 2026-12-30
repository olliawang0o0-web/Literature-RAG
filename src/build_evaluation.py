import json
import csv
from pathlib import Path

# 1. 设置项目路径
ROOT = Path(__file__).resolve().parents[1]

output_dir = ROOT / "data/evaluation"
output_dir.mkdir(parents=True, exist_ok=True)

# 2. 定义论文编号
DPR = "2004.04906"
RAG = "2005.11401"
FID = "2007.01282"
RAGAS = "2309.15217"
SELF_RAG = "2310.11511"

# 3. 构建30道候选评测问题
# 格式：问题、问题类型、预期证据论文

questions = [

    # 基本概念

    (
        "What is retrieval-augmented generation?",
        "基本概念",
        [RAG]
    ),

    (
        "What is dense passage retrieval?",
        "基本概念",
        [DPR]
    ),

    (
        "What is Fusion-in-Decoder?",
        "基本概念",
        [FID]
    ),

    (
        "What is the main purpose of RAGAS?",
        "基本概念",
        [RAGAS]
    ),

    (
        "What is Self-RAG?",
        "基本概念",
        [SELF_RAG]
    ),

    (
        "What are parametric and non-parametric memory in RAG?",
        "基本概念",
        [RAG]
    ),

    # 方法原理

    (
        "How does DPR encode questions and passages?",
        "方法原理",
        [DPR]
    ),

    (
        "How does RAG combine retrieval and generation?",
        "方法原理",
        [RAG]
    ),

    (
        "How does Fusion-in-Decoder process multiple passages?",
        "方法原理",
        [FID]
    ),

    (
        "How does RAGAS evaluate answer faithfulness?",
        "方法原理",
        [RAGAS]
    ),

    (
        "How does Self-RAG decide when to retrieve evidence?",
        "方法原理",
        [SELF_RAG]
    ),

    (
        "How does Self-RAG use reflection tokens?",
        "方法原理",
        [SELF_RAG]
    ),

    # 实验结果

    (
        "How does DPR perform compared with BM25 on open-domain QA?",
        "实验结果",
        [DPR]
    ),

    (
        "What experimental improvements does RAG achieve on knowledge-intensive tasks?",
        "实验结果",
        [RAG]
    ),

    (
        "How does the number of retrieved passages affect Fusion-in-Decoder performance?",
        "实验结果",
        [FID]
    ),

    (
        "How well do RAGAS metrics agree with human judgments?",
        "实验结果",
        [RAGAS]
    ),

    (
        "How does Self-RAG perform on long-form generation tasks?",
        "实验结果",
        [SELF_RAG]
    ),

    (
        "What improvements does Self-RAG achieve in citation precision?",
        "实验结果",
        [SELF_RAG]
    ),

    # 跨论文对比

    (
        "How do DPR and RAG differ in their main objectives?",
        "跨论文对比",
        [DPR, RAG]
    ),

    (
        "How does Self-RAG differ from conventional RAG?",
        "跨论文对比",
        [RAG, SELF_RAG]
    ),

    (
        "How do RAG and Fusion-in-Decoder integrate retrieved passages differently?",
        "跨论文对比",
        [RAG, FID]
    ),

    (
        "How do RAGAS and Self-RAG address factual accuracy differently?",
        "跨论文对比",
        [RAGAS, SELF_RAG]
    ),

    (
        "What roles do dense retrieval and generative readers play in open-domain QA?",
        "跨论文对比",
        [DPR, FID]
    ),

    # 专业细节

    (
        "What is the difference between RAG-Sequence and RAG-Token?",
        "专业细节",
        [RAG]
    ),

    (
        "How are in-batch negatives used in DPR training?",
        "专业细节",
        [DPR]
    ),

    (
        "What are the main evaluation dimensions proposed by RAGAS?",
        "专业细节",
        [RAGAS]
    ),

    (
        "What are the different types of reflection tokens in Self-RAG?",
        "专业细节",
        [SELF_RAG]
    ),

    # 无答案问题

    (
        "What exact electricity cost was paid to train Self-RAG?",
        "无答案问题",
        []
    ),

    (
        "What was the exact purchase price of the hardware used to train DPR?",
        "无答案问题",
        []
    ),

    (
        "What is the exact monthly maintenance cost of the original RAG system?",
        "无答案问题",
        []
    )
]

# 4. 整理成结构化数据

dataset = []

for i, (question, category, docs) in enumerate(
    questions, start=1
):

    item = {
        "question_id": f"Q{i:03d}",
        "question": question,
        "category": category,
        "answerable": len(docs) > 0,
        "relevant_docs": docs,
        "evidence": [],
        "reference_answer": "",
        "verified": False
    }

    dataset.append(item)


# 5. 保存JSON文件

json_file = output_dir / "questions_draft.json"

with open(json_file, "w", encoding="utf-8") as f:

    json.dump(
        dataset,
        f,
        ensure_ascii=False,
        indent=2
    )


# 6. 保存CSV文件，便于Excel查看

csv_file = output_dir / "questions_draft.csv"

with open(
    csv_file,
    "w",
    encoding="utf-8-sig",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "问题编号",
        "英文问题",
        "问题类型",
        "是否可回答",
        "预期文献编号",
        "证据页码",
        "证据原文",
        "标准答案",
        "是否核验"
    ])

    for item in dataset:

        writer.writerow([
            item["question_id"],
            item["question"],
            item["category"],
            item["answerable"],
            ";".join(item["relevant_docs"]),
            "",
            "",
            "",
            False
        ])


# 7. 输出统计结果

print("=" * 60)
print("评测问题集构建完成")
print("=" * 60)

print("问题总数：", len(dataset))

categories = {}

for item in dataset:

    category = item["category"]

    categories[category] = (
        categories.get(category, 0) + 1
    )

for category, count in categories.items():

    print(f"{category}：{count}道")

answerable_count = sum(
    item["answerable"]
    for item in dataset
)

print("=" * 60)

print("预期可回答问题：", answerable_count)

print(
    "预期无答案问题：",
    len(dataset) - answerable_count
)

print("已核验问题：0")

print("=" * 60)

print("JSON保存位置：", json_file)

print("CSV保存位置：", csv_file)
