# Azile Chat — Streamlit Frontend for the Local Qwen3 RAG & Inference Stack (vLLM + vLLM Router + Streamlit)

**Azile Chat** (`streamlit_app.py`) is a self-hosted, multi-user conversational AI and Retrieval-Augmented Generation (RAG) web interface built with Streamlit. It connects directly to the local **vLLM Router** to orchestrate three specialized Qwen3 models (`qwen3-1.7b`, `qwen3-embedding-0.6b`, and `qwen3-reranker-0.6b`) alongside an embedded local **Qdrant** vector store.

![vLLM Router Benchmark Results](../images/streamlit_1.png)

---

## Architecture & Request Flow

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                     Azile Chat UI (Streamlit · Port 8507)                  │
│  • PBKDF2-SHA256 Login Gate (users.json)                                   │
│  • Per-User Chat Persistence (chat_sessions.json)                          │
│  • Embedded Local Qdrant Vector Store (./qdrant_storage)                    │
│  • Task Modes (Code, Email, Summarization, Rephrasing) & Live Telemetry    │
└───────────────────────────────┬────────────────────────────────────────────┘
                                │ OpenAI-Compatible HTTP API
                                │ (Docker: http://vllm-router:8000/v1)
                                │ (Host:   http://localhost:8002/v1)
                                ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                           vLLM Router (vllm-router)                        │
└───┬─────────────────────────────────┬──────────────────────────────────┬───┘
    │ /v1/chat/completions            │ /v1/embeddings                   │ /v1/rerank
    ▼                                 ▼                                  ▼
┌──────────────────────┐   ┌──────────────────────────┐   ┌──────────────────────────┐
│     qwen3-1.7b       │   │  qwen3-embedding-0.6b    │   │   qwen3-reranker-0.6b    │
│  Streaming LLM +     │   │  Dense Vector Embeddings │   │  Cross-Encoder Relevance │
│  Optional <think>    │   │  (Cosine Search in Qdrant)│   │  Scoring & Top-N Filter  │
└──────────────────────┘   └──────────────────────────┘   └──────────────────────────┘
```

---

## Key Functionalities

### 1. Authentication & Role-Based User Management
* **Login Gate (`users.json`):** Protects the workspace behind a username/password sign-in screen using salted **PBKDF2-SHA256** (`120,000` iterations) password hashes and constant-time digest verification.
* **Initial Seeded Accounts:**
  * **Admin:** `azileadmin` / `AzileAdmin` — inherits legacy un-owned sessions and unlocks the **Admin: Add / Reset User** panel inside **Workspace**.
  * **Standard User:** `azileuser` / `AzileUser` — isolated personal chat history.
* **Session Isolation:** Each conversation in `chat_sessions.json` is tagged with an `owner` field so users only view, search, rename, or delete their own sessions.

### 2. Dual Inference Pipelines (Direct LLM & 3-Model RAG)
* **Fast Direct Mode (`qwen3-1.7b`):** Streams responses token-by-token over `/v1/chat/completions` with configurable temperature, max output tokens, and optional Qwen3 `<think>` reasoning visibility.
* **3-Model RAG Pipeline (`rag-3model`):**
  1. **Chunk & Embed:** Uploaded `.pdf` (via `pypdf`), `.md`, and `.txt` files are split into `800`-character chunks (`150`-character overlap), deduplicated via deterministic UUID5 hashes, and embedded via `qwen3-embedding-0.6b`.
  2. **Dense Retrieval:** Queries the local file-backed Qdrant collection (`streamlit_knowledge_base` inside `./qdrant_storage`) for Top-`K` candidate chunks.
  3. **Cross-Encoder Reranking:** Scores candidates via `/v1/rerank` using `qwen3-reranker-0.6b` and passes the Top-`N` passages into `qwen3-1.7b` with inline source citations (`[1]`, `[2]`, …).

### 3. Task Modes & Custom Workspace UI
* **Four Built-In Task Modes:** Selectable from the top mode bar or the new-chat welcome cards, each injecting a specialized system prompt and tailored input placeholder:
  * **Code Assistance** (`</>`): Production code generation, debugging, and edge-case analysis.
  * **Email Drafting**: Subject lines, structured body paragraphs, and tone-matched sign-offs.
  * **Content Summarization**: TL;DR distillation, key takeaways, and action items (auto-switches to `rag-3model` when Qdrant chunks exist).
  * **Rephrasing / Rewriting**: Polished primary rewrite plus Concise and Formal alternatives.
* **Per-Reply Telemetry Bar:** Displays **TTFT** (Time to First Token), **Total Latency**, **Input/Output/Total Tokens**, **Generation Speed (`tok/s`)**, and **Embedding / Rerank latency (`ms`)** beneath every assistant response.
* **Built-In Diagnostics & Knowledge Base Views:**
  * **Chats:** Main multi-turn chat interface with date-grouped history (`Recent Chats`, `Last 7 Days`, `Older`), inline rename/delete, and search filter pill.
  * **Models:** Live health check against `/v1/models` plus interactive **Embeddings Cosine Similarity** and **Cross-Encoder Reranker** playgrounds.
  * **Integrations:** Inspect indexed Qdrant chunk counts, bulk-ingest documents, or clear the vector collection.

---

## Directory Structure

```text
streamlit/
├── Dockerfile.streamlit   # Python 3.11-slim container definition for Azile Chat
├── requirements.txt       # Python dependencies (streamlit, openai, requests, pypdf, qdrant-client)
├── streamlit_app.py       # Complete single-file Streamlit application & custom SVG/CSS theme
├── README.md              # Documentation (this file)
├── .gitignore             # Excludes runtime state (users.json, chat_sessions.json, qdrant_storage/)
├── chat_sessions.json     # Auto-created local JSON store for per-user chat histories
├── users.json             # Auto-created local JSON store for PBKDF2-SHA256 user credentials
└── qdrant_storage/        # Auto-created local Qdrant SQLite/vector persistence directory
```

---

## How We Built & Deployed It

### 1. Container Image (`Dockerfile.streamlit`)
Built on `python:3.11-slim`, the image installs dependencies from `requirements.txt`, exposes port `8501` internally, configures a health check against `/_stcore/health`, and launches Streamlit headless on `0.0.0.0`.

```bash
docker compose build azile-chat
```

### 2. Docker Compose Integration 
In the root `docker-compose.yml`, `azile-chat` runs alongside `vllm-llm`, `vllm-embed`, `vllm-rerank`, and `vllm-router`:
* **Port Mapping:** Maps host port **`8507`** to container port **`8501`** (`8507:8501`).
* **Internal Service Discovery:** Sets `OPENAI_BASE_URL=http://vllm-router:8000/v1` so container-to-container API calls route over the internal Docker network without leaving the host.
* **Persistent Bind Mounts:** Mounts `./streamlit/streamlit_app.py`, `./streamlit/chat_sessions.json`, `./streamlit/users.json`, and `./streamlit/qdrant_storage` into `/app` so chat histories, user accounts, and Qdrant embeddings survive container rebuilds.

### 3. Running the Application

* **Via Docker Compose (Recommended):**
  ```bash
  # From the repository root (/vllm)
  docker compose up -d --build azile-chat
  docker compose ps
  ```
  Access the UI at **`http://<SERVER_IP>:8507`** (e.g., `http://192.168.232.50:8507`).

* **Standalone on the Host (Development):**
  ```bash
  cd streamlit
  pip install -r requirements.txt
  OPENAI_BASE_URL=http://localhost:8002/v1 streamlit run streamlit_app.py --server.port 8507 --server.address 0.0.0.0
  ```

---


![vLLM Router Benchmark Results](../images/streamlit_2.png)

## Persistence & Backup Notes

* All paths (`SESSIONS_FILE`, `USERS_FILE`, `QDRANT_PATH`) resolve relative to `Path(__file__).resolve().parent`, keeping runtime state inside `streamlit/`.
* Runtime files (`users.json`, `chat_sessions.json`, and `qdrant_storage/`) are excluded in `streamlit/.gitignore` so credentials, chat transcripts, and local embeddings are never pushed to GitHub.
