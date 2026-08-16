# Cloud Security Copilot (LLM-based)

Cloud Security Copilot is a FastAPI starter app that accepts cloud logs or alerts and returns:

- a plain-English explanation of what happened
- the likely attack pattern or security issue
- actionable remediation steps

This starter is built to work in two analysis modes:

- `heuristic-fallback`: runs locally with retrieval over a small security knowledge base
- `openai:*`: uses an OpenAI model when `OPENAI_API_KEY` is configured and the `openai` package is installed

Retrieval now supports embedding-based search:

- `VECTOR_STORE=faiss`: local vector index using FAISS
- `VECTOR_STORE=pinecone`: managed vector search in Pinecone
- `EMBEDDING_PROVIDER=local`: deterministic local embeddings for offline development
- `EMBEDDING_PROVIDER=openai`: OpenAI embeddings for better semantic retrieval

## Architecture

Input signal -> embedding model -> FAISS or Pinecone vector search -> LLM or fallback analyzer -> explanation + remediation

Core stack:

- FastAPI backend
- Python service layer
- local JSON knowledge base today
- FAISS vector retrieval now
- Pinecone backend for managed vector search

## Project structure

```text
app/
  api/routes.py
  core/config.py
  main.py
  models/schemas.py
  services/
    knowledge_base.py
    llm.py
    retrieval.py
data/
  demo_alerts.json
  knowledge_base.json
main.py
requirements.txt
```

## Run locally

1. Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

2. Install dependencies if needed:

```powershell
pip install -r requirements.txt
```

3. Optionally create a `.env` file from `.env.example`.

To use OpenAI for both generation and embeddings:

```env
OPENAI_API_KEY=your_key_here
EMBEDDING_PROVIDER=openai
OPENAI_MODEL=gpt-4.1-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
VECTOR_STORE=faiss
```

To use Pinecone as the vector backend:

```env
OPENAI_API_KEY=your_key_here
EMBEDDING_PROVIDER=openai
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
VECTOR_STORE=pinecone
PINECONE_API_KEY=your_pinecone_key_here
PINECONE_INDEX_NAME=cloud-security-copilot
PINECONE_NAMESPACE=cloud-security-copilot
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
PINECONE_AUTO_CREATE_INDEX=true
```

When `VECTOR_STORE=pinecone`, the app will upsert the current knowledge-base documents into the configured namespace on first use in the running process.

4. Start the API:

```powershell
uvicorn main:app --reload
```

5. Open the docs:

- `http://127.0.0.1:8000/docs`

## Example request

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/analyze" \
  -H "Content-Type: application/json" \
  -d '{
    "provider": "aws_guardduty",
    "signal_type": "alert",
    "title": "UnauthorizedAccess:IAMUser/ConsoleLogin",
    "raw_text": "GuardDuty detected an IAM user console login from an unusual geolocation without MFA followed by multiple sts:GetCallerIdentity and iam:ListUsers API calls."
  }'
```

## Retrieval evaluation

The project includes a small labeled retrieval benchmark in [data/retrieval_eval_dataset.json](C:\Users\dhruv\OneDrive\Desktop\Labs\cloud-security-copilot-project\data\retrieval_eval_dataset.json) and an eval runner in [scripts/evaluate_retrieval.py](C:\Users\dhruv\OneDrive\Desktop\Labs\cloud-security-copilot-project\scripts\evaluate_retrieval.py).

It reports:

- `Recall@1`: how often the correct playbook is the top result
- `Recall@3`: how often the correct playbook appears anywhere in the top 3
- `MRR`: how high the first relevant document ranks on average
- per-query retrieved IDs and scores for debugging misses

Run it with:

```powershell
.\venv\Scripts\python.exe .\scripts\evaluate_retrieval.py
```

By default the eval runs in offline mode with `VECTOR_STORE=faiss` and `EMBEDDING_PROVIDER=local`, so it stays reproducible even if your app is currently configured for Pinecone or OpenAI in `.env`.

If you want to compare other retrieval modes, you can override them explicitly:

```powershell
.\venv\Scripts\python.exe .\scripts\evaluate_retrieval.py --vector-store pinecone --embedding-provider local
```

These metrics are a good fit here because each alert/query is expected to map to one small set of security playbooks, and ranking quality matters more than open-ended semantic similarity alone.

## Suggested next steps

1. Add real cloud connectors for AWS Security Hub, GuardDuty, Azure Defender, or GCP SCC.
2. Add background sync so Pinecone indexes are refreshed automatically when the knowledge base changes.
3. Add alert normalization so different providers map into a shared incident schema.
4. Store analyses and analyst feedback for evaluation and fine-tuning later.
5. Add authentication and audit logging before exposing the app to multiple users.

## Application snapshots

![Application UI](app_snapshots/app-snapshot.png "Application UI")
![Request](app_snapshots/request.png "Request with security log text")
![Response](app_snapshots/server-response.png "Server response")
![Pinecone vector store](app_snapshots/pinecone-vector-store.png "Pinecone Vector Store")
![Pinecone DB](app_snapshots/pinecone-db.png "Pinecone DB")
