import os
import json
import numpy as np
from pathlib import Path

# 1. 设置项目路径
ROOT = Path(__file__).resolve().parents[1]

os.environ["HF_HOME"] = str(ROOT / "cache/huggingface")

from sentence_transformers import SentenceTransformer

input_file = ROOT / "data/processed/chunks.jsonl"
output_dir = ROOT / "data/embeddings"

output_dir.mkdir(parents=True, exist_ok=True)

# 2. 读取文本块
chunks = []

with open(input_file, "r", encoding="utf-8") as f:
    for line in f:
        chunks.append(json.loads(line))

texts = [chunk["text"] for chunk in chunks]

print("=" * 50)
print("文本块数量：", len(texts))

# 3. 加载向量模型
print("正在加载 BGE 向量模型...")

model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5",
    device="cpu"
)

print("模型加载成功！")
print("最大输入长度：", model.max_seq_length)

# 4. 检查文本的 Token 长度
token_lengths = [
    len(model.tokenizer.encode(
        text,
        truncation=False,
        add_special_tokens=True
    ))
    for text in texts
]

over_limit = sum(
    n > model.max_seq_length for n in token_lengths
)

print("最大 Token 数：", max(token_lengths))
print("超出模型长度限制的文本块：", over_limit)

# 5. 执行文本向量化
print("正在进行文本向量化...")

embeddings = model.encode(
    texts,
    batch_size=8,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True
)

# 6. 检查向量矩阵
assert embeddings.shape[0] == len(chunks)
assert np.isfinite(embeddings).all()

# 7. 保存向量矩阵
np.save(
    output_dir / "embeddings.npy",
    embeddings
)

# 8. 保存文本块编号，方便后续检索
chunk_ids = [chunk["chunk_id"] for chunk in chunks]

with open(output_dir / "chunk_ids.json", "w",
          encoding="utf-8") as f:
    json.dump(chunk_ids, f, ensure_ascii=False, indent=2)

# 9. 输出实验结果
print("=" * 50)
print("文本向量化完成")
print("=" * 50)

print("向量数量：", embeddings.shape[0])
print("向量维度：", embeddings.shape[1])
print("向量矩阵形状：", embeddings.shape)
print("数据类型：", embeddings.dtype)

print("第一个向量的前10个数值：")
print(embeddings[0][:10])

print("第一个向量的模长：")
print(np.linalg.norm(embeddings[0]))

print("保存目录：", output_dir)