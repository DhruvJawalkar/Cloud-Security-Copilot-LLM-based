# Cloud Security Copilot (LLM-based)

Cloud Security Copilot is a FastAPI starter app that accepts cloud logs or alerts and returns:

- a plain-English explanation of what happened
- the likely attack pattern or security issue
- actionable remediation steps

This starter is built to work in two modes:

- `heuristic-fallback`: runs locally with retrieval over a small security knowledge base
- `openai:*`: uses an OpenAI model when `OPENAI_API_KEY` is configured and the `openai` package is installed

## Architecture

Input signal -> retrieval over security playbooks -> LLM or fallback analyzer -> explanation + remediation

Core stack:

- FastAPI backend
- Python service layer
- local JSON knowledge base today
- retrieval abstraction that can later be swapped for FAISS or Pinecone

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

3. Optionally create a `.env` file from `.env.example` and add your OpenAI key.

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

## Suggested next steps

1. Add real cloud connectors for AWS Security Hub, GuardDuty, Azure Defender, or GCP SCC.
2. Replace the local retriever with FAISS or Pinecone embeddings.
3. Add alert normalization so different providers map into a shared incident schema.
4. Store analyses and analyst feedback for evaluation and fine-tuning later.
5. Add authentication and audit logging before exposing the app to multiple users.
