# Phase 4: Model Registry, LLM Gateway & Serving Layer

This phase covers **MLflow Tracking & Model Registry (`azile-mlflow`)**, **LiteLLM Proxy (`azile-litellm`)**, and the FastAPI model serving containers (**`azile-xgb-api`** and **`azile-anomaly-api`**).

---

## 1. Architecture

```mermaid
flowchart TB
    MLF["MLflow Tracking & Registry\n(http://azile-mlflow:5000/mlflow)"]
    LITE["LiteLLM Proxy Gateway\n(http://azile-litellm:4000/v1 | qwen3-1.7b)"]

    MLF -->|"Pinned Version Atomic Load\n(30s Poll + CI POST /reload)"| XGB["azile-xgb-api (:8000 / loopback :8005)\nCi-botBreastCancerXGB@champion"]
    MLF -->|"Load @champion"| ANOM["azile-anomaly-api (:8090)\nAzileGPUAnomalyDetector@champion"]
    ANOM -->|"Root-Cause Explain"| LITE
```

### Registered Models
| Model Name | Alias / Latest | Purpose |
| --- | --- | --- |
| **`Ci-botBreastCancerXGB`** | `@champion : Version 7` | CI-promoted XGBoost classifier (30 features, `acc=94.74%`, `roc_auc=0.9911`) |
| **`AzileGPUAnomalyDetector`** | `@champion : Version 2` (latest `v9`) | IsolationForest GPU anomaly detector served via `/anomaly/docs` |
| **`AliceBreastCancerXGB`** | `Version 1` *(unaliased)* | Interactive JupyterHub experiment |
| **`AliceIrisClassifier`** | `Version 1` *(unaliased)* | Interactive scikit-learn Iris experiment |

---

## 2. Deployment Steps (`azile-xgb-api`)

### Step 1: Create `./xgb-api/` Artifacts
Create `./xgb-api/requirements.txt`, `./xgb-api/Dockerfile` (Python 3.12-slim + `libgomp1`, non-root `appuser`, single Uvicorn worker for exact Prometheus counters and thread-safe model swaps), and `./xgb-api/app.py`.

Key serving features in `app.py`:
- Resolves `Ci-botBreastCancerXGB@champion` → concrete version number and loads `models:/Ci-botBreastCancerXGB/<version>` into a temporary staging directory before swapping under an `RLock` (prevents alias race conditions).
- Exposes `/health`, `/ready`, `/schema`, `/predict` (`features`, `records`, or `values`), `/reload` (optional `X-Reload-Token`), and `/metrics`.
- Supports `LOCAL_MODEL_DIR=/app/model` for immutable standalone images (`Dockerfile.standalone`) with zero runtime MLflow dependency.

### Step 2: Add `xgb-api` to `docker-compose.yml` & Launch
```yaml
  xgb-api:
    build: ./xgb-api
    container_name: azile-xgb-api
    restart: unless-stopped
    environment:
      MLFLOW_TRACKING_URI: "http://azile-mlflow:5000/mlflow"
      MODEL_NAME: "Ci-botBreastCancerXGB"
      MODEL_ALIAS: "champion"
      POLL_INTERVAL_SECONDS: "30"
      PREDICTION_THRESHOLD: "0.5"
      XGB_NTHREAD: "2"
      ROOT_PATH: "/xgb-api"
    expose:
      - "8000"
    ports:
      - "127.0.0.1:8005:8000"
    networks:
      - vllm-net
    depends_on:
      - mlflow
    healthcheck:
      test: ["CMD", "python3", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=3)"]
      interval: 15s
      timeout: 5s
      retries: 5
      start_period: 30s
```

```bash
cd /share/home/genuser/vllm
DOCKER_BUILDKIT=1 docker compose up -d --build xgb-api
docker logs --tail 20 azile-xgb-api
```

---

## 3. Verification

```bash
curl -sS http://127.0.0.1:8005/ready | python3 -m json.tool
curl -sS http://127.0.0.1:8005/schema | python3 -m json.tool | head -n 20
curl -sS http://127.0.0.1:8005/metrics | grep -E "^xgb_api_(loaded_model_version|predictions_total|requests_total)"
```
- Confirm Swagger UI loads at `http://10.75.22.61:8741/xgb-api/docs` with `Servers: /xgb-api`.