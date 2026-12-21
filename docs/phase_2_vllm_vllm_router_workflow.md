# Phase 2: vLLM & vLLM-Router — Architecture & Component Workflow

This phase details how **vLLM** (running on the host's **NVIDIA RTX A4000, 16 GB VRAM**) and **vLLM-Router** serve local LLMs and integrate with LiteLLM, CI/CD, JupyterHub, Anomaly Triage, and RAG/Chat applications.

---

## 1. Architecture & Request Flow

```mermaid
flowchart LR
    subgraph Callers["Platform Callers (vllm-net)"]
        CI["Gitea CI Runner (ci-bot)\nXGBoost E2E Review"]
        JH["JupyterHub (alice)\nInteractive Eval"]
        ANOM["azile-anomaly-api\n/predict/live?explain=true"]
        APP["Streamlit / RAG Apps"]
    end

    CI --> LITE["LiteLLM Proxy\n(azile-litellm:4000/v1)"]
    JH --> LITE
    ANOM --> LITE
    APP --> LITE

    LITE -->|"Virtual Key Auth & Model Alias"| ROUTER["vLLM-Router\n(Load Balancing / Model Routing)"]
    ROUTER -->|"Chat / Completion"| VLLM1["vLLM Engine\n(qwen3-1.7b / Generation)"]
    ROUTER -->|"Embeddings / Secondary"| VLLM2["vLLM Engine\n(Embedding / Coder Model)"]

    VLLM1 -->|"GPU Compute"| GPU["NVIDIA RTX A4000 (16 GB VRAM)"]
    VLLM2 -->|"GPU Compute"| GPU
    VLLM1 -->|"/metrics"| PROM["Prometheus"]
    GPU -->|"DCGM Exporter"| PROM
```

---

## 2. How vLLM & vLLM-Router Work with Each Component

| Component | How It Interacts with vLLM / vLLM-Router |
| --- | --- |
| **LiteLLM Proxy (`azile-litellm`)** | Acts as the unified OpenAI-compatible gateway (`http://azile-litellm:4000/v1`). Validates per-user virtual keys (`jupyterhub/keys/litellm_keys.json`), tracks token usage/latency, and forwards model requests (e.g., `qwen3-1.7b`) to `vllm-router` or directly to vLLM backends. |
| **vLLM-Router** | Inspects incoming OpenAI-compatible requests (`/v1/chat/completions`, `/v1/embeddings`), applies routing policies (model name, queue depth, KV-cache awareness, health checks), and dispatches to the appropriate vLLM worker without exposing backend ports. |
| **vLLM Engine** | Runs PagedAttention continuous batching on the RTX A4000 GPU, serving generation and embedding models with low latency and exposing `/metrics` (TTFT, inter-token latency, KV-cache utilization, running/waiting requests). |
| **Gitea CI Runner (`ci-bot`)** | During `xgboost_e2e_test.py`, sends training metrics to LiteLLM → `vllm-router` → vLLM (`qwen3-1.7b`) to generate an automated quality review (`litellm_xgb_review.txt`, ~`1.2 s`, ~`330` tokens). |
| **Anomaly Scoring API (`azile-anomaly-api`)** | Calls LiteLLM → `vllm-router` → vLLM when `/predict/live?explain=true` is invoked to produce natural-language root-cause triage for GPU anomalies. |
| **Prometheus & Grafana** | Scrapes vLLM `/metrics` and NVIDIA DCGM GPU metrics (`RTX A4000` utilization, VRAM, temperature, power) for live observability and alerting. |

---

## 3. Deployment Steps

### Step 1: Verify GPU & NVIDIA Container Toolkit
```bash
nvidia-smi
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

### Step 2: Launch vLLM & vLLM-Router Services on `vllm-net`
Ensure the vLLM containers and router are attached to `vllm-net` in `docker-compose.yml` with explicit GPU memory utilization limits (`--gpu-memory-utilization`) so co-located models fit cleanly within the 16 GB VRAM budget of the RTX A4000.

```bash
cd /share/home/genuser/vllm
docker compose up -d vllm vllm-router litellm
docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}" | grep -iE "vllm|litellm"
```

### Step 3: Benchmark & Smoke-Test Routing
Use the existing workspace scripts to verify end-to-end routing and baseline latency:
```bash
cd /share/home/genuser/vllm
python3 smoke_test_router.py
python3 test-vllm.py
```

### Step 4: Verify Through LiteLLM Gateway
```bash
CI_KEY=$(python3 -c 'import json; print(json.load(open("jupyterhub/keys/litellm_keys.json"))["ci-bot"])')
docker exec -i azile-litellm curl -sS http://127.0.0.1:4000/v1/models \
  -H "Authorization: Bearer ${CI_KEY}" | python3 -m json.tool
```
