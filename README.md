#  qwen3-vllm-rag-stack (3 Qwen3 Models + vllm-router + vLLM + Streamlit (ChatBot) )

Deploys **Qwen3-1.7B** (chat and reasoning), **Qwen3-Embedding-0.6B** (dense embeddings), and **Qwen3-Reranker-0.6B** (cross-encoder reranking) behind **`vllm-router`** (`ghcr.io/vllm-project/production-stack/router:latest`) on a single 16 GB NVIDIA RTX 4000 GPU.

## Architecture & VRAM Allocation (15.61 GB Usable)

| Service | Container Name | Model | Precision | VRAM Cap | Endpoint |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `vllm-llm` | `vllm-qwen3-1.7b` | `Qwen/Qwen3-1.7B` | BF16 | `0.39` (~6.1 GB) | `/v1/chat/completions` |
| `vllm-embed` | `vllm-qwen3-embed` | `Qwen/Qwen3-Embedding-0.6B` | BF16 | `0.27` (~4.2 GB) | `/v1/embeddings` |
| `vllm-rerank` | `vllm-qwen3-rerank` | `Qwen/Qwen3-Reranker-0.6B` | BF16 | `0.27` (~4.2 GB) | `/v1/rerank` |
| `vllm-router` | `vllm-router` | Static Discovery Router | CPU | Host port `8002` | Unified OpenAI-compatible API |

## Repository Files

* `docker-compose.yml` — Sequential health-checked startup for all 3 vLLM engines on `vllm-net` (`.local` aliases) + `vllm-router` exposed on port `8002`.
* `smoke_test_router.py` — Functional health and semantic ordering check across `/v1/models`, `/v1/embeddings`, `/v1/rerank`, and `/v1/chat/completions`.
* `benchmark_router.py` — Tabular throughput/latency suite (P50/P95/P99, TTFT, TPOT, ITL, Goodput %, live `nvidia-smi` telemetry, and metrics glossary).
* `rag_qdrant.py` — Persistent local RAG pipeline using Qdrant (`./qdrant_storage`) for `.pdf`, `.md`, and `.txt` ingestion, dense retrieval, reranking, and cited generation.
* `requirements.txt` — Python client dependencies.
* `.gitignore` — Excludes multi-GB model weights (`models/`), vector storage (`qdrant_storage/`), and backup YAML files from Git.

---

## Part 1: Clone & Serve the 3 Models via `vllm-router`

1. **Clone the repository and download the 3 Qwen3 models into `./models/Qwen/`:**
   ```bash
   git clone https://github.com/zainul1114/qwen3-vllm-rag-stack.git
   cd qwen3-vllm-rag-stack

   pip install -U huggingface_hub
   hf download Qwen/Qwen3-1.7B --local-dir ./models/Qwen/Qwen3-1.7B
   hf download Qwen/Qwen3-Embedding-0.6B --local-dir ./models/Qwen/Qwen3-Embedding-0.6B
   hf download Qwen/Qwen3-Reranker-0.6B --local-dir ./models/Qwen/Qwen3-Reranker-0.6B
   ```

2. **Launch all 4 containers** (`vllm-llm` -> `vllm-embed` -> `vllm-rerank` -> `vllm-router` on host port `8002`):
   ```bash
   docker compose up -d
   ```

3. **Verify container health and registered router models:**
   ```bash
   docker compose ps
   curl http://localhost:8002/v1/models
   ```
   Confirm `qwen3-1.7b`, `qwen3-embedding-0.6b`, and `qwen3-reranker-0.6b` are listed.

---

## Part 2: Smoke-Test, Benchmark & Run Persistent RAG

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the endpoint smoke test (`http://localhost:8002/v1`):**
   ```bash
   python3 smoke_test_router.py
   ```

3. **Run the tabular benchmark suite with live GPU telemetry:**
   ```bash
   # Full benchmark + save JSON baseline
   python3 benchmark_router.py --json-out rtx4000_baseline.json

   # High-concurrency stress test on Chat LLM and E2E RAG stages
   python3 benchmark_router.py --stages chat,rag --concurrency 8 --requests 32

   # Print full forms and definitions for all metrics (TTFT, TPOT, ITL, P50/P95/P99, etc.)
   python3 benchmark_router.py --glossary
   ```
   ![vLLM Router Benchmark Results](./images/vllm-benchmark.png)   

4. **Run the persistent Qdrant RAG pipeline** (using `base_url="http://localhost:8002/v1"`):
   ```bash
   python3 rag_qdrant.py
   ```

---

## Stack Components & Guides

| Component | Directory / Service | Port | Documentation |
| :--- | :--- | :--- | :--- |
| **vLLM 3-Model Inference & Router** | `vllm-llm`, `vllm-embed`, `vllm-rerank`, `vllm-router` | `8002` | Root `README.md` |
| **Azile Chat Web UI & Local RAG** | [`streamlit/`](./streamlit/) (`azile-chat`) | `8507` | **[`streamlit/README.md`](./streamlit/README.md)** |

---

## Web UI — Azile Chat (`streamlit/`)

The repository includes **Azile Chat**, a multi-user Streamlit web interface running on port `8507` with PBKDF2-SHA256 login, task modes, live token/latency telemetry, and local Qdrant RAG integration.

* **Quick Start (Docker Compose):**
  ```bash
  docker compose up -d --build azile-chat
  ```
* **Access URL:** `http://<SERVER_IP>:8507` (default seeded login: `azileadmin` / `AzileAdmin`)
* **Full Frontend Documentation:** See **[Azile Chat Streamlit Guide (`streamlit/README.md`)](./streamlit/README.md)** for architecture diagrams, authentication setup, RAG ingestion details, and UI screenshots.   

![vLLM Router Benchmark Results](./images/streamlit_1.png)

# Azile Chat — Observability & Monitoring Stack

Full-stack monitoring for the 3-model vLLM + Qdrant RAG deployment on a single **NVIDIA RTX A4000** GPU.

* **Full Frontend Documentation:** See **[Azile Chat - Full-stack monitoring Guide (`monitoring/monitoring_stack_readme.md`)](./monitoring/monitoring_stack_readme.md)**
