import os
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

os.environ["HF_HOME"] = str(ROOT / "cache/huggingface")

from transformers import AutoTokenizer

# 1. 加载与向量模型一致的分词器
tokenizer = AutoTokenizer.from_pretrained(
    "BAAI/bge-small-en-v1.5",
    use_fast=True,
    local_files_only=True
)

# 2. 设置分块参数
CHUNK_SIZE = 384
OVERLAP = 64

input_file = ROOT / "data/processed/pages.jsonl"
output_file = ROOT / "data/processed/chunks.jsonl"

# 3. 文本清洗
def clean_text(text):
    return re.sub(r"\s+", " ", text).strip()


# 4. 按 Token 数量分块
def split_by_token(text):
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False
    )

    offsets = encoded["offset_mapping"]
    chunks = []
    start = 0

    while start < len(offsets):
        end = min(start + CHUNK_SIZE, len(offsets))

        # 根据字符位置截取原始文本
        char_start = offsets[start][0]
        char_end = offsets[end - 1][1]

        chunk = text[char_start:char_end]
        chunks.append(chunk)

        if end >= len(offsets):
            break

        start = end - OVERLAP

    return chunks


# 5. 读取论文数据
with open(input_file, "r", encoding="utf-8") as f:
    pages = [json.loads(line) for line in f]

all_chunks = []

# 6. 逐页分块
for page in pages:
    text = clean_text(page["text"])
    chunks = split_by_token(text)

    for i, chunk in enumerate(chunks):
        token_count = len(
            tokenizer.encode(
                chunk,
                add_special_tokens=True,
                truncation=False
            )
        )

        all_chunks.append({
            "chunk_id": f"{page['id']}_{page['page']}_{i}",
            "doc_id": page["id"],
            "page": page["page"],
            "text": chunk,
            "token_count": token_count
        })

# 7. 统计分块结果
lengths = [c["token_count"] for c in all_chunks]

over_limit = sum(n > 512 for n in lengths)

print("=" * 50)
print("基于Token的文本分块完成")
print("=" * 50)

print("原始页数：", len(pages))
print("文本块总数：", len(all_chunks))
print("目标分块长度：", CHUNK_SIZE)
print("重叠长度：", OVERLAP)
print("平均Token数量：", round(sum(lengths) / len(lengths), 2))
print("最大Token数量：", max(lengths))
print("最小Token数量：", min(lengths))
print("超过512 Token的文本块：", over_limit)

# 8. 确认不存在超长文本块
assert over_limit == 0, "仍有超长文本，请检查分块参数"

# 9. 保存结果
with open(output_file, "w", encoding="utf-8") as f:
    for chunk in all_chunks:
        f.write(
            json.dumps(chunk, ensure_ascii=False) + "\n"
        )

print("=" * 50)
print("保存位置：", output_file)