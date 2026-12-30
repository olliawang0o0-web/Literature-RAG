import os
import json
import time
import numpy as np
import faiss
from pathlib import Path

# 1. 设置项目路径
ROOT = Path(__file__).resolve().parents[1]

os.environ["HF_HOME"] = str(ROOT / "cache/huggingface")

from sentence_transformers import SentenceTransformer

# 2. 设置数据路径
chunk_file = ROOT / "data/processed/chunks.jsonl"
embedding_file = ROOT / "data/embeddings/embeddings.npy"
id_file = ROOT / "data/embeddings/chunk_ids.json"

index_dir = ROOT / "indexes"
index_dir.mkdir(parents=True, exist_ok=True)

# 3. 读取文本块
with open(chunk_file, "r", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

# 4. 读取向量矩阵
embeddings = np.load(embedding_file)

embeddings = np.ascontiguousarray(
    embeddings, dtype=np.float32
)

# 5. 检查向量与文本是否对应
with open(id_file, "r", encoding="utf-8") as f:
    chunk_ids = json.load(f)

assert len(chunks) == len(embeddings)

assert chunk_ids == [
    chunk["chunk_id"] for chunk in chunks
]

assert np.allclose(
    np.linalg.norm(embeddings, axis=1),
    1.0,
    atol=1e-5
)

print("=" * 60)
print("文本块数量：", len(chunks))
print("向量矩阵形状：", embeddings.shape)

# 6. 构建FAISS索引
dimension = embeddings.shape[1]

start_time = time.perf_counter()

index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

build_time = time.perf_counter() - start_time

print("FAISS索引构建成功")
print("索引向量数量：", index.ntotal)
print("索引维度：", index.d)
print("索引构建时间：", round(build_time * 1000, 4), "ms")

# 7. 保存索引
index_path = index_dir / "literature.faiss"

faiss.write_index(index, str(index_path))

print("索引保存位置：", index_path)
print("索引大小：", round(index_path.stat().st_size / 1024, 2), "KB")

# 8. 加载本地向量模型
model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5",
    device="cpu",
    local_files_only=True
)

# 9. 定义检索函数
def search(query, top_k=5):

    # 为英文查询添加检索指令
    query_text = (
        "Represent this sentence for searching "
        "relevant passages: " + query
    )

    # 将问题转换为向量
    query_vector = model.encode(
        [query_text],
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype(np.float32)

    # 计算检索时间
    start = time.perf_counter()

    scores, indices = index.search(
        query_vector,
        min(top_k, index.ntotal)
    )

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 60)
    print("检索问题：", query)
    print("FAISS检索耗时：", round(elapsed * 1000, 4), "ms")
    print("=" * 60)

    results = []

    for rank, (idx, score) in enumerate(
        zip(indices[0], scores[0]), start=1
    ):
        chunk = chunks[int(idx)]

        result = {
            "rank": rank,
            "score": float(score),
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["doc_id"],
            "page": chunk["page"],
            "text": chunk["text"]
        }

        results.append(result)

        print(f"\n检索排名：Top-{rank}")
        print("文献编号：", chunk["doc_id"])
        print("所在页码：", chunk["page"])
        print("相似度：", round(float(score), 4))
        print("原文内容：", chunk["text"][:300])
        print("-" * 60)

    return results


# 10. 执行检索测试
if __name__ == "__main__":

    query = "What is retrieval augmented generation?"

    results = search(query, top_k=5)

    # 保存检索结果
    result_file = ROOT / "results/vector_search.json"

    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(
            {"query": query, "results": results},
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n检索结果已保存：", result_file)