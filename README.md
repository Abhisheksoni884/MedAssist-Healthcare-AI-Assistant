# 🏥 MedAssist — Healthcare AI Assistant

A **RAG-based** (Retrieval-Augmented Generation) healthcare AI assistant built with **LangChain**, **Groq (Llama-3.3-70b)**, and **FastAPI**. Answers questions strictly from an ingested healthcare knowledge base — never from model memory.

---

## ⚙️ Tech Stack

| Component         | Technology                                                                 |
|-------------------|----------------------------------------------------------------------------|
| **LLM**           | Groq — `llama-3.3-70b-versatile`                                           |
| **Embeddings**    | HuggingFace — `sentence-transformers/all-MiniLM-L6-v2` (local, no API key) |
| **Vector DB**     | FAISS (persisted to `faiss_index/`)                                        |
| **Framework**     | FastAPI + Uvicorn                                                          |
| **Orchestration** | LangChain LCEL chains                                                      |

---

## 🗂 Project Structure

```
HealthCare-AI-Assitant/
├── app/
│   ├── config.py          # Environment-based configuration
│   ├── ingestion.py       # Load → chunk → embed → FAISS (singleton cache)
│   ├── rag.py             # RAG pipeline: retrieve → prompt → LLM
│   ├── router.py          # Agentic router: appointment tool vs RAG
│   ├── schemas.py         # Pydantic request/response models
│   └── main.py            # FastAPI application and endpoints
├── docs/                  # Healthcare knowledge base (17 .txt documents)
│   ├── HIV.txt, Cancer.txt, Dengue.txt, Zika.txt
│   ├── Hypertension.txt, Lung_cancer.txt, Alcohol.txt
│   ├── Anixety.txt, Abortion.txt, Foodburns.txt, UV-rays.txt
│   ├── Patient_Discharge_Instructions.txt, Appointment_Policy.txt
│   ├── Insurance_FAQ.txt, HIPAA_Guidelines.txt
│   ├── Medication_Refill_Policy.txt, Telehealth_Guidelines.txt
├── faiss_index/           # Auto-generated after ingestion
├── ingest.py              # Standalone CLI ingestion script
├── demo.py                # Interactive Q&A CLI (no server required)
├── test_pipeline.py       # Standalone pipeline test suite
├── MedAssist_API.postman_collection.json
├── .env.example
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## 🤖 Architecture

```
User Question
      │
      ▼
┌─────────────────┐
│ Keyword Router  │── appointment / schedule / book / slot → Appointment Tool
└────────┬────────┘                                              ↓
         │                                            check_available_slots()
         │ (medical/knowledge query)
         ▼
  FAISS Retrieval (top-4 chunks by cosine similarity)
         │
         ▼
  MedAssist Prompt (triage classification + 9 rules)
         │
         ▼
  Groq LLM — llama-3.3-70b-versatile
         │
         ▼
  Structured Response (Answer · Key Points · Source(s) · Disclaimer)
```

**Performance note:** The HuggingFace embedding model and FAISS vectorstore are loaded once per process and cached in memory. All subsequent queries are served from the in-memory cache — no model reloading between questions.

**Confidence levels:**

| Level | Condition |
|-------|-----------|
| `high` | ≥ 3 relevant chunks retrieved |
| `medium` | 1–2 chunks retrieved, or emergency/crisis intercept |
| `low` | No chunks found, not-found response, or out-of-scope deflection |

---

## 🧠 Prompt Design

MedAssist uses a structured system prompt with a **silent triage layer** that classifies every question before generating a response.

### Triage Categories

| Category | Trigger | Behaviour |
|---|---|---|
| **[A] Life-threatening emergency** | Chest pain, stroke, overdose, loss of consciousness | Prepend 🚨 emergency block with emergency numbers |
| **[B] Mental-health / crisis** | Suicidal ideation, self-harm | Empathetic response + 💙 crisis helplines (988, Crisis Text Line) |
| **[C] Sensitive topic** | Abortion, substance use, HIV disclosure, sexual health | Non-judgmental tone, answer from context only |
| **[D] PHI detected** | Name, DOB, patient ID, diagnosis, insurance ID in question | Answer without echoing PHI + privacy reminder |
| **[E] Ambiguous / vague** | Unclear intent, missing context | Ask one focused clarifying question |
| **[F] Out-of-scope** | Non-medical topics (sports, weather, finance, etc.) | Politely decline and redirect |
| **[G] Standard medical question** | All other health-related queries | Full RAG pipeline → structured answer |

### Absolute Rules

| Rule | Constraint |
|---|---|
| 1 | Always prepend 🚨 emergency block for life-threatening signals |
| 2 | Always include 💙 crisis helplines for mental-health queries |
| 3 | Answer only from the retrieved CONTEXT — no pre-trained knowledge |
| 4 | If context is insufficient: `"I could not find this information in the provided documents."` |
| 5 | Never diagnose, prescribe, or recommend dosages |
| 6 | Flag partial context explicitly — do not present incomplete information as complete |
| 7 | Never echo back personal health data shared in the question |
| 8 | Maintain calm, empathetic, factual, and non-alarmist tone |
| 9 | Address multi-part questions in numbered sub-sections |

### Response Format (Category G)

```
**Answer:**       Factual response from context. Notes partial coverage where applicable.
**Key Points:**   2–4 highlights for complex answers. Omitted for simple ones.
**Source(s):**    Document names (e.g., HIV.txt, Hypertension.txt).
**⚠️ Disclaimer:** Standard educational disclaimer.
```

---

## 🚀 Setup & Run

### 1. Clone & configure

```bash
git clone <repo-url>
cd HealthCare-AI-Assitant
cp .env.example .env
# Add your GROQ_API_KEY to .env
```

> Get a free Groq API key at: https://console.groq.com/

### 2. Install dependencies

```bash
pyenv virtualenv 3.11.x health_env
pyenv activate health_env
pip install -r requirements.txt
```

### 3. Ingest documents

```bash
python ingest.py                       # uses docs/ by default
python ingest.py --docs-dir docs/ -v  # verbose output
```

### 4. Run

**Interactive CLI** (no server required):
```bash
python demo.py
```

**API server:**
```bash
uvicorn app.main:app --reload --port 8000
```

**Docker Compose** (recommended):
```bash
docker-compose up --build
```

---

## 🧪 Test Suite

Validates the full pipeline without starting the API server.

```bash
python test_pipeline.py                                          # all tests
python test_pipeline.py --skip-llm                             # skip LLM call
python test_pipeline.py --question "Symptoms of dengue fever?" # custom question
python test_pipeline.py --verbose                              # full tracebacks
```

| Suite | Validates |
|-------|-----------|
| Config | `.env` values, paths, API key presence |
| Ingestion | Document loading, chunking, chunk size |
| FAISS Vector Store | Index load from disk, similarity search |
| Appointment Router | Routing logic + `check_available_slots()` |
| Knowledge Router | Classification: appointment vs knowledge |
| RAG + Groq LLM | Full end-to-end pipeline with answer preview |

---

## 📡 API Reference

Interactive docs (after starting the server):
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### `GET /health`

```bash
curl http://localhost:8000/health
```
```json
{
  "status": "ok",
  "index_ready": true,
  "llm_model": "llama-3.3-70b-versatile",
  "embedding_model": "sentence-transformers/all-MiniLM-L6-v2"
}
```

### `POST /ingest`

Loads documents from `docs/`, chunks, embeds, and saves the FAISS index.

```bash
curl -X POST http://localhost:8000/ingest
```
```json
{
  "status": "success",
  "message": "Documents ingested and FAISS index built successfully.",
  "documents_loaded": 17,
  "chunks_created": 251
}
```

### `POST /ask`

Routes to the RAG pipeline or appointment tool based on question intent.

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the symptoms of HIV?"}'
```
```json
{
  "question": "What are the symptoms of HIV?",
  "answer": "**Answer:**\nHIV symptoms vary by stage...\n\n**Source(s):**\nHIV.txt\n\n**⚠️ Disclaimer:**\n...",
  "sources": ["HIV.txt"],
  "confidence": "high",
  "type": "knowledge",
  "slots": null
}
```

**Appointment query:**
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Book an oncology appointment for tomorrow"}'
```
```json
{
  "answer": "Available slots in Oncology on 2026-06-04:\n  • 10:00 AM\n  • 02:00 PM\n\nPlease call the front desk to confirm.",
  "confidence": "high",
  "type": "appointment",
  "slots": { "department": "Oncology", "date": "2026-06-04", "available_slots": ["10:00 AM", "02:00 PM"] }
}
```

---

## 📮 Postman Collection

Import `MedAssist_API.postman_collection.json` into Postman. Set `base_url` to `http://localhost:8000`. Run in order: **Health → Ingest → Ask**.

---

## 🔒 PHI & HIPAA

- Does **not** store patient data or personal health information (PHI).
- The prompt (Rule 7) prohibits echoing any personal data back to the user.
- No diagnosis, prescriptions, or treatment plans are provided.
- All documents in `docs/` contain synthetic or publicly available health information only.
- For production deployments, implement encryption at rest, audit logging, and access controls per **HIPAA §164.312**.

---

## ⚠️ Known Limitations

| Limitation | Detail |
|---|---|
| Appointment tool is mocked | No real scheduling system integration |
| Keyword-based router | An LLM-based intent classifier would be more accurate |
| Heuristic confidence | Based on chunk count and answer signals, not semantic scoring |
| No authentication | All endpoints are open; add OAuth2/API key for production |
| English only | No multilingual support |
| Triage is prompt-side | Emergency classification relies on the LLM; a Python pre-filter would be faster |
