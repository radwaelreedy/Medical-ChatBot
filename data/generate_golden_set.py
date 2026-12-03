import json, random, os, re
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
OUT_PATH = BASE_DIR / "data" / "golden_eval_set.json"

random.seed(42)

llm = ChatOpenAI(
    model="anthropic/claude-haiku-4.5",
    temperature=0.2,
    max_tokens=500,
    openai_api_key=os.environ.get("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

db = FAISS.load_local(str(BASE_DIR / "faiss_index"), embeddings, allow_dangerous_deserialization=True)
docs = list(db.docstore._dict.items())

docs = [(i, d) for i, d in docs if len(d.page_content.split()) >= 60]
print(f"Usable chunks: {len(docs)}")

sample = random.sample(docs, min(20, len(docs)))


def gen_question(text):
    prompt = f"""Read this passage from a medical book and write ONE question
that can be answered ONLY from it. The question must be self-contained
(never say "the passage" or "the text"). Don't copy exact phrases from the passage.
Also write the short ground-truth answer.
Return ONLY valid JSON, no markdown: {{"question": "...", "answer": "..."}}

Passage:
{text}"""
    raw = llm.invoke(prompt).content.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    return json.loads(raw)


golden = []
for n, (doc_id, doc) in enumerate(sample, start=1):
    try:
        qa = gen_question(doc.page_content)
        golden.append({
            "query": qa["question"],
            "ground_truth_answer": qa["answer"],
            "relevant_chunk_ids": [doc_id],
            "relevant_chunk_text": doc.page_content,
            "expected_source": doc.metadata.get("source", ""),
            "page": doc.metadata.get("page"),
        })
        print(f"[{n}/{len(sample)}] ok")
    except Exception as e:
        print(f"[{n}/{len(sample)}] skipped: {e}")

with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(golden, f, ensure_ascii=False, indent=2)

print(f"Saved {len(golden)} questions to {OUT_PATH}")