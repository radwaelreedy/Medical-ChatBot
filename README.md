# Medical-ChatBot

> A medical question-answering chatbot built with LangChain. It retrieves relevant passages from medical documents using FAISS and Hugging Face embeddings, and generates answers with Claude Haiku 4.5 through OpenRouter. Served as a Flask web app deployed on Railway.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![RAG](https://img.shields.io/badge/RAG-LangChain-1C3C3C)
![Vector Store](https://img.shields.io/badge/Vector%20Store-FAISS-0467DF)
![Models](https://img.shields.io/badge/Models-Hugging%20Face-FFD21E?logoColor=black)
![LLM](https://img.shields.io/badge/LLM-Claude%20Haiku%204.5-D97757?logo=anthropic&logoColor=white)
![API](https://img.shields.io/badge/API-OpenRouter-6467F2)
![Web](https://img.shields.io/badge/Web-Flask-000000?logo=flask&logoColor=white)
![Deployment](https://img.shields.io/badge/Deployment-Railway-0B0D0E?logo=railway&logoColor=white)
![Hit@5](https://img.shields.io/badge/Hit%40%205-75%25-yellow)
![MRR](https://img.shields.io/badge/MRR-0.65-yellow)
![NDCG@5](https://img.shields.io/badge/NDCG%40%205-0.67-yellow)

## Screenshots
<img src="image/Screenshot 2026-12-05 020312.png" width="1000" alt="Chat Example">

🔗 **Live Demo:** [https://medical-chatbot-production-c62e3020.up.railway.app](https://medical-chatbot-production-c62e3020.up.railway.app/)

# How to run?
### STEPS:
Clone the repository
```bash
git clone https://github.com/radwaelreedy/Medical-ChatBot.git
cd Medical-ChatBot
```
### STEP 01- Create a conda environment after opening the repository 
```bash
conda create -n medibot python=3.10 -y 
```
```bash
conda activate medibot
```
### STEP 02- install the requirements
```bash
pip install -r requirements.txt
```
### STEP 03- Create a `.env` file in the root directory and add the following:
```ini
OPENROUTER_API_KEY = "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
FLASK_SECRET_KEY = "your-random-secret-key-here"
```
You can get your API key from [OpenRouter](https://openrouter.ai).
### STEP 04- Build the FAISS vector index by running:
```bash
python store_index.py
```
This will load the PDF data, split it into chunks, generate embeddings, and save a local FAISS index (`faiss_index/`).
### STEP 05- Run the application
```bash
python app.py
```
Now open up your browser and navigate to:
```bash
http://localhost:8080
```
> This applies to local development only. Once deployed on Railway, use the generated public URL instead (see Deployment section below).
---
## Tech Stack Used
- Python
- LangChain
- Flask
- FAISS (vector database)
- Hugging Face Embeddings (sentence-transformers/all-MiniLM-L6-v2)
- OpenRouter (LLM API) — using `anthropic/claude-haiku-4.5`
- Session-based conversation memory (`RunnableWithMessageHistory`)
---
## Features
- Retrieval-Augmented Generation (RAG) over medical PDF documents
- Persistent conversation memory per user session (via Flask session + `uuid`)
- Powered by Claude Haiku 4.5 through OpenRouter
---
## Evaluation

Retrieval quality was evaluated on a golden set of 20 questions generated from
random chunks of the book (`data/generate_golden_set.py`) and scored with
`data/evaluate_retrieval.py`.

| K  | Hit@K | Recall@K | Precision@K | NDCG@K |
|----|-------|----------|-------------|--------|
| 1  | 0.60  | 0.60     | 0.60        | 0.60   |
| 3  | 0.65  | 0.65     | 0.22        | 0.63   |
| 5  | 0.75  | 0.75     | 0.15        | 0.67   |
| 10 | 0.80  | 0.80     | 0.08        | 0.68   |

**MRR:** 0.65

Embedding model: `all-MiniLM-L6-v2` · Vector store: FAISS

### Reproduce

```bash
python data/generate_golden_set.py
python data/evaluate_retrieval.py
```

### Limitations

- Small evaluation set (20 questions), so results are indicative only.
- Questions were LLM-generated from the chunks themselves, which may favor the retriever.
- Each question has a single labeled relevant chunk, so Precision@K is capped at 1/K.

## Deployment

This project is deployed on [Railway](https://railway.app):

1. Push your code to GitHub.
2. Create a new **Project** on Railway and connect it to your repository.
3. Railway will detect the Python app automatically and run it with:
   ```bash
   python app.py
   ```
4. Add the following environment variables in the Railway dashboard (Variables tab):
   - `OPENROUTER_API_KEY`
   - `FLASK_SECRET_KEY`
5. Under **Settings → Networking**, click **Generate Domain** to expose the service publicly.
6. Deploy and access your chatbot via the generated Railway URL.
> **Note:** Make sure `app.py` reads the port dynamically from Railway's `PORT` environment variable instead of a hardcoded port, otherwise the service will show as "Unexposed":
> ```python
> if __name__ == '__main__':
>     port = int(os.environ.get("PORT", 8080))
>     app.run(host="0.0.0.0", port=port, threaded=True)
> ```
