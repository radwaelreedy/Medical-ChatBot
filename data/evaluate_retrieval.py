import json, os
from math import log2
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
GOLDEN_PATH = BASE_DIR / "data" / "golden_eval_set.json"

K_VALUES = [1, 3, 5, 10]
MAX_K = max(K_VALUES)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local(str(BASE_DIR / "faiss_index"), embeddings, allow_dangerous_deserialization=True)

# map: chunk text -> id (احتياطي لو الـ IDs اتغيرت)
text_to_id = {d.page_content: i for i, d in db.docstore._dict.items()}

with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
    golden = json.load(f)


def get_relevant_ids(item):
    ids = set(item["relevant_chunk_ids"])
    if not ids & set(db.docstore._dict.keys()):          # الـ IDs اتغيرت؟
        txt = item.get("relevant_chunk_text")
        if txt in text_to_id:
            ids = {text_to_id[txt]}
    return ids


def ndcg_at_k(retrieved, relevant, k):
    dcg = sum(1 / log2(i + 2) for i, d in enumerate(retrieved[:k]) if d in relevant)
    idcg = sum(1 / log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg else 0.0


totals = {f"hit@{k}": 0 for k in K_VALUES}
totals.update({f"recall@{k}": 0 for k in K_VALUES})
totals.update({f"precision@{k}": 0 for k in K_VALUES})
totals.update({f"ndcg@{k}": 0 for k in K_VALUES})
totals["mrr"] = 0
details = []

for item in golden:
    relevant = get_relevant_ids(item)
    results = db.similarity_search_with_score(item["query"], k=MAX_K)
    # نجيب الـ id بتاع كل نتيجة عن طريق مطابقة النص
    retrieved = [text_to_id.get(doc.page_content) for doc, _ in results]

    rank = next((i + 1 for i, d in enumerate(retrieved) if d in relevant), None)
    totals["mrr"] += 1 / rank if rank else 0

    for k in K_VALUES:
        top = retrieved[:k]
        found = sum(1 for d in top if d in relevant)
        totals[f"hit@{k}"] += 1 if found else 0
        totals[f"recall@{k}"] += found / len(relevant)
        totals[f"precision@{k}"] += found / k
        totals[f"ndcg@{k}"] += ndcg_at_k(retrieved, relevant, k)

    details.append({"query": item["query"], "rank_of_correct_chunk": rank})

n = len(golden)
print(f"\n===== Retrieval Evaluation ({n} questions) =====")
print(f"MRR: {totals['mrr'] / n:.3f}\n")
print(f"{'K':<4}{'Hit':>8}{'Recall':>9}{'Precision':>11}{'NDCG':>8}")
for k in K_VALUES:
    print(f"{k:<4}{totals[f'hit@{k}']/n:>8.3f}{totals[f'recall@{k}']/n:>9.3f}"
          f"{totals[f'precision@{k}']/n:>11.3f}{totals[f'ndcg@{k}']/n:>8.3f}")

print(f"\nQueries where the retriever failed (correct chunk not in top {MAX_K}):")
for d in details:
    if d["rank_of_correct_chunk"] is None:
        print(" -", d["query"])

with open(BASE_DIR / "data" / "retrieval_report.json", "w", encoding="utf-8") as f:
    json.dump({"summary": {k: v / n for k, v in totals.items()}, "details": details},
              f, ensure_ascii=False, indent=2)