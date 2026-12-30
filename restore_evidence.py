import json
from pathlib import Path

root = Path(__file__).resolve().parent
path = root / "data/evaluation/questions_ai_review.json"
questions = json.loads(path.read_text(encoding="utf-8"))
chunks = (root / "data/processed/chunks.jsonl").read_text(encoding="utf-8-sig")
lookup = {c["chunk_id"]: c for c in map(json.loads, chunks.splitlines())}
for question in questions:
    for evidence in question["evidence"]:
        chunk = lookup[evidence["chunk_id"]]
        if str(chunk["page"]) != str(evidence["page"]) or chunk["doc_id"] != evidence["doc_id"]:
            raise ValueError(evidence["chunk_id"])
        evidence["text"] = chunk["text"]
path.write_text(json.dumps(questions, ensure_ascii=False, indent=2), encoding="utf-8")
