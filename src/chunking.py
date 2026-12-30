import json
import re
from pathlib import Path

# 1. 设置项目路径
ROOT = Path(__file__).resolve().parents[1]

input_file = ROOT / "data/processed/pages.jsonl"
output_file = ROOT / "data/processed/chunks.jsonl"

# 2. 设置分块参数
CHUNK_SIZE = 200
OVERLAP = 40


# 3. 文本清洗
def clean_text(text):
    # 去除多余空格、换行符和制表符
    text = re.sub(r"\s+", " ", text)

    # 去除首尾空格
    return text.strip()


# 4. 滑动窗口文本分块
def split_text(text, chunk_size, overlap):
    if not 0 <= overlap < chunk_size:
        raise ValueError("重叠长度必须小于分块长度")

    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size

        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        if end >= len(words):
            break

        start = end - overlap

    return chunks


# 5. 读取原始数据
pages = []

with open(input_file, "r", encoding="utf-8") as f:
    for line in f:
        pages.append(json.loads(line))


# 6. 对每一页进行清洗和分块
all_chunks = []

for page in pages:
    text = clean_text(page["text"])

    chunks = split_text(
        text,
        CHUNK_SIZE,
        OVERLAP
    )

    for i, chunk in enumerate(chunks):
        all_chunks.append({
            "chunk_id": f"{page['id']}_{page['page']}_{i}",
            "doc_id": page["id"],
            "page": page["page"],
            "text": chunk,
            "word_count": len(chunk.split())
        })


# 7. 保存分块结果
with open(output_file, "w", encoding="utf-8") as f:
    for chunk in all_chunks:
        f.write(
            json.dumps(chunk, ensure_ascii=False) + "\n"
        )


# 8. 输出统计信息
print("=" * 50)
print("文本清洗与分块完成")
print("=" * 50)

print("原始页数：", len(pages))
print("文本块总数：", len(all_chunks))
print("分块长度：", CHUNK_SIZE)
print("重叠长度：", OVERLAP)

lengths = [c["word_count"] for c in all_chunks]

if lengths:
    print("平均单词数：", round(sum(lengths) / len(lengths), 2))
    print("最大单词数：", max(lengths))
    print("最小单词数：", min(lengths))

    print("=" * 50)
    print("第一个文本块示例：")
    print(all_chunks[0]["text"][:300])

print("=" * 50)
print("保存路径：", output_file)