# Azile Unified MLOps Platform — Pipeline Architecture, Deployment & End-to-End Test Cases

This document covers the MLOps-aware CI/CD pipeline, full deployment steps, model promotion workflow, serving architecture, and end-to-end test cases for **scikit-learn** and **XGBoost** on **`azilehub`** (`http://192.168.232.50:8741`).

---

## 1. Platform Architecture & Service Map

All services run on the isolated Docker bridge network `vllm-net` behind `azile-nginx` (`8741`) with Keycloak SSO (`realm: azile`) and `oauth2-proxy`.

```mermaid
flowchart LR
    DEV["Data Scientist / Git Push"] --> GITEA["Gitea: azile-mlops/azile-platform"]
    JH["JupyterHub (/jupyter/) - alice"] --> MLF["MLflow Tracking & Registry"]
    JH --> LLM["LiteLLM Proxy (qwen3-1.7b)"]
    JH --> PGW["Pushgateway (9091)"]

    GITEA --> RUNNER["Gitea Runner: azile-ci-runner:ml-v1"]
    RUNNER -->|"Train & Log"| MLF
    RUNNER -->|"AI Review"| LLM
    RUNNER -->|"Run Metrics"| PGW
    RUNNER -->|"Promote @champion (main)"| MLF
    RUNNER -->|"POST /reload & GET /ready"| API["FastAPI: azile-xgb-api (8000)"]

    API -->|"Poll 30s & Load Pinned Version"| MLF
    ANOM["FastAPI: azile-anomaly-api (8090)"] -->|"Load @champion"| MLF

    PGW --> PROM["Prometheus (9090)"]
    API -->|"/metrics (internal)"| PROM
    ANOM -->|"/metrics (internal)"| PROM
    PROM --> GRAF["Grafana Dashboards"]

    NGX["Nginx Reverse Proxy + OAuth2/Keycloak"] --> GITEA
    NGX --> JH
    NGX --> MLF
    NGX --> LLM
    NGX --> API
    NGX --> ANOM
    NGX --> PROM
    NGX --> GRAF
```

### Core Service & Endpoint Inventory

| Service | Container | Internal `vllm-net` URL | External Portal Path | Auth / Exposure |
| --- | --- | --- | --- | --- |
| **Portal UI** | `azile-nginx` | `http://azile-nginx` | `/` | Keycloak SSO (`azile-portal`) |
| **Gitea & Actions** | `azile-gitea` | `http://azile-gitea:3000` | `/gitea/` | Keycloak OIDC SSO (host API: `127.0.0.1:3001`) |
| **CI Runner** | `azile-gitea-runner` | `vllm_vllm-net` | *(none)* | Org-scoped (`owner_id = 2`, `azile-mlops`) |
| **MLflow** | `azile-mlflow` | `http://azile-mlflow:5000/mlflow` | `/mlflow/` | Keycloak SSO |
| **JupyterHub** | *(hub)* | *(internal)* | `/jupyter/` | Keycloak SSO |
| **LiteLLM Proxy** | `azile-litellm` | `http://azile-litellm:4000/v1` | `/litellm/ui/` | Virtual keys (`jupyterhub/keys/litellm_keys.json`) |
| **Pushgateway** | `azile-pushgateway` | `http://azile-pushgateway:9091` | *(internal)* | `vllm-net` only |
| **Prometheus** | `azile-prometheus` | `http://azile-prometheus:9090` | `/prometheus/` | Keycloak SSO (host port `9090` is Rocky Cockpit) |
| **Grafana** | *(grafana)* | *(internal)* | `/grafana/` | Keycloak SSO (DS UID `PBFA97CFB590B2093`) |
| **XGBoost API** | `azile-xgb-api` | `http://azile-xgb-api:8000` | `/xgb-api/docs` | SSO on `/xgb-api/*`; `/xgb-api/metrics` returns `403` (loopback: `127.0.0.1:8005`) |
| **Anomaly API** | `azile-anomaly-api` | `http://azile-anomaly-api:8090` | `/anomaly/docs` | Keycloak SSO |
| **cAdvisor** | *(cadvisor)* | *(internal)* | `/cadvisor/` | Keycloak SSO |

---

## 2. Deployment Steps

### Step 1: Pre-Bake the Fast CI Runner Image (`azile-ci-runner:ml-v1`)

Basing the runner on `catthehacker/ubuntu:act-latest` preserves `node`, `git`, and Python while cutting CI runtime from `1m44s` down to `22s`.

```bash
cd /share/home/genuser/vllm

cat << 'EOF' > ./gitea-runner/Dockerfile
FROM catthehacker/ubuntu:act-latest

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN set -eux; \
    if ! python3 -m pip --version >/dev/null 2>&1; then \
        apt-get update && apt-get install -y --no-install-recommends python3-pip && \
        rm -rf /var/lib/apt/lists/*; \
    fi; \
    python3 -m pip install --break-system-packages --ignore-installed --no-cache-dir \
        "mlflow==3.18.2" \
        "xgboost==3.2.0" \
        scikit-learn \
        pandas \
        numpy \
        openai \
        skops; \
    python3 -c "import mlflow, xgboost, sklearn, pandas, numpy, openai, skops; print('Pre-baked OK')"
EOF

DOCKER_BUILDKIT=1 docker build -t azile-ci-runner:ml-v1 ./gitea-runner
```

Configure `gitea-runner/config.yaml` (keeping `./gitea-runner/data/.runner` intact so the runner stays scoped to `azile-mlops`, `owner_id = 2`):

```yaml
runner:
  labels:
    - "azile-ml:docker://azile-ci-runner:ml-v1"
    - "ubuntu-latest:docker://catthehacker/ubuntu:act-latest"
container:
  force_pull: false
  network: "vllm_vllm-net"
```

Restart the runner:

```bash
docker compose restart gitea-runner
docker logs --tail 10 azile-gitea-runner
```

### Step 2: Configure Gitea Repository Secrets

Ensure `LITELLM_CI_KEY` is scoped at the **repository level** (`azile-mlops/azile-platform`), not under user settings (`owner_id = 3`):

```bash
cd /share/home/genuser/vllm
CI_KEY=$(python3 -c 'import json; print(json.load(open("jupyterhub/keys/litellm_keys.json"))["ci-bot"])')
GITEA_TOKEN=$(docker exec -u git azile-gitea gitea admin user generate-access-token \
  --username gitea-admin --token-name "set-ci-secret-$(date +%Y%m%d%H%M%S)" --scopes "write:repository" --raw | tail -n 1)

curl -sS -X PUT \
  -H "Authorization: token ${GITEA_TOKEN}" \
  -H "Content-Type: application/json" \
  -d "{\"data\":\"${CI_KEY}\"}" \
  "http://127.0.0.1:3001/api/v1/repos/azile-mlops/azile-platform/actions/secrets/LITELLM_CI_KEY" \
  -w "\nHTTP %{http_code}\n"
```

### Step 3: Deploy `azile-xgb-api` (FastAPI Serving Container)

Create `./xgb-api/` with `requirements.txt`, `Dockerfile`, and `app.py` (which polls MLflow every 30s for `Ci-botBreastCancerXGB@champion`, locks onto the pinned version, and exposes `/health`, `/ready`, `/schema`, `/predict`, `/reload`, and `/metrics`).

Add `xgb-api` to `docker-compose.yml`:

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

Build and start:

```bash
cd /share/home/genuser/vllm
DOCKER_BUILDKIT=1 docker compose up -d --build xgb-api
docker logs --tail 20 azile-xgb-api
docker ps --filter name=azile-xgb-api
```

### Step 4: Configure Nginx Reverse Proxy (`/xgb-api/`)

Add inside the `server { ... }` block in `nginx/nginx.conf` (right below `location /anomaly/`):

```nginx
        location = /xgb-api { return 302 /xgb-api/docs; }

        location = /xgb-api/metrics {
            deny all;
        }

        location /xgb-api/ {
            auth_request /oauth2/auth;
            error_page 401 = @oauth2_signin;

            proxy_pass http://azile-xgb-api:8000/;
            proxy_http_version 1.1;
            proxy_set_header Host               $http_host;
            proxy_set_header X-Real-IP          $remote_addr;
            proxy_set_header X-Forwarded-For    $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto  $scheme;
            proxy_set_header X-Forwarded-Host   $http_host;
            proxy_set_header X-Forwarded-Port   8741;
            proxy_set_header X-Forwarded-Prefix /xgb-api;
            proxy_read_timeout 120s;
        }
```

Restart `azile-nginx` (required after `vim` edits on single-file bind mounts so Docker mounts the new inode):

```bash
docker restart azile-nginx
docker exec azile-nginx nginx -t
```

### Step 5: Configure Prometheus Scraping

Add to `scrape_configs:` in `monitoring/prometheus.yml`:

```yaml
  - job_name: "azile-xgb-api"
    metrics_path: /metrics
    scrape_interval: 10s
    static_configs:
      - targets: ["azile-xgb-api:8000"]
        labels:
          service: "xgb-inference"
          model: "Ci-botBreastCancerXGB"
```

Validate and restart `azile-prometheus`:

```bash
docker exec azile-prometheus promtool check config /etc/prometheus/prometheus.yml
docker restart azile-prometheus
```

### Step 6: Provision Grafana Serving Dashboard at Root Level

To keep `Azile — XGBoost Serving API (@champion)` outside the `Azile Chat RAG` folder, place `azile-xgb-serving.json` in a sibling directory (`dashboards-root/`) with a dedicated provider YAML (`folder: ""`):

```bash
cd /share/home/genuser/vllm
mkdir -p monitoring/grafana/provisioning/dashboards-root
mv monitoring/grafana/provisioning/dashboards/azile-xgb-serving.json \
   monitoring/grafana/provisioning/dashboards-root/azile-xgb-serving.json
chmod 644 monitoring/grafana/provisioning/dashboards-root/azile-xgb-serving.json

cat << 'EOF' > monitoring/grafana/provisioning/dashboards/xgb-serving-provider.yml
apiVersion: 1

providers:
  - name: "Azile MLOps Serving"
    orgId: 1
    folder: ""
    type: file
    disableDeletion: false
    editable: true
    updateIntervalSeconds: 15
    options:
      path: /etc/grafana/provisioning/dashboards-root
EOF

GRAFANA_C=$(docker ps --format '{{.Names}}' | grep -i grafana | head -n 1)
docker restart "${GRAFANA_C}"
```

### Step 7: Add Instant Reload Hook to `.gitea/workflows/ml-cicd.yml`

In `.gitea/workflows/ml-cicd.yml`, include `XGB_API_URL: "http://azile-xgb-api:8000"` under `env:` and add this step directly after `Promote @champion in MLflow`:

```yaml
      - name: Reload @champion in XGBoost serving API (main branch only)
        if: (github.event_name == 'push' || github.event_name == 'workflow_dispatch') && github.ref == 'refs/heads/main'
        run: |
          python3 - << 'PY'
          import json, os, sys, urllib.error, urllib.request

          base = os.environ["XGB_API_URL"].rstrip("/")
          headers = {}
          token = os.getenv("XGB_RELOAD_TOKEN", "")
          if token:
              headers["X-Reload-Token"] = token

          req = urllib.request.Request(f"{base}/reload", data=b"", headers=headers, method="POST")
          with urllib.request.urlopen(req, timeout=30) as resp:
              body = json.loads(resp.read().decode("utf-8"))
              print(f"Reload HTTP {resp.status}: {json.dumps(body)}")
              if body.get("status") not in ("reloaded", "unchanged"):
                  sys.exit(f"Unexpected reload status: {body}")

          with urllib.request.urlopen(f"{base}/ready", timeout=10) as resp:
              ready = json.loads(resp.read().decode("utf-8"))
              print(f"Ready HTTP {resp.status}: {json.dumps(ready)}")
              if ready.get("status") != "ready":
                  sys.exit(f"API not ready after reload: {ready}")
          PY
```

---

## 3. MLOps-Aware CI/CD Pipeline & Benchmarks

| Job / Step | Trigger / Condition | Stock `ubuntu-latest` | Pre-baked `azile-ci-runner:ml-v1` | Purpose |
| --- | --- | --- | --- | --- |
| **`lint-and-secret-check`** | All runs | `11s` | `10s` | Static checks & credential leak scan |
| **`train-eval-and-gate` — Set up job** | All runs | `4s` | `4s` | Start container on `vllm_vllm-net` (`force_pull: false`) |
| `actions/checkout@v4` | All runs | `0s` | `1s` | Clone `azile-mlops/azile-platform` |
| `Install ML CI dependencies` | All runs | `1m20s` | `2s` | Import fast-path; fallback `pip install --break-system-packages --ignore-installed` |
| `Run XGBoost E2E pipeline & quality gate` | All runs | `12s` | `9s` | Execute `python3 mlops_code/tests/xgboost_e2e_test.py` |
| `Promote @champion in MLflow` | `(push \|\| workflow_dispatch)` on `refs/heads/main` | `2s` | `1s` | Attach `@champion` alias to latest validated version |
| `Reload @champion in XGBoost serving API` | `(push \|\| workflow_dispatch)` on `refs/heads/main` | *(added after)* | *(< 2s)* | `POST /reload` + verify `GET /ready` `200` |
| Complete job | Always | `5s` | `4s` | Post-checkout cleanup & volume removal |
| **Total (`train-eval-and-gate`)** | — | **`1m44s`** | **`22s`** *(~4.7x faster)* | Combined CI duration: **`1m55s` → `32s`** |

---

## 4. scikit-learn End-to-End Test Cases

| ID | Test Case | Preconditions / Action | Expected Result | Status / Artifact |
| --- | --- | --- | --- | --- |
| **SK-01** | **Environment & Library Check** | Import `sklearn`, `skops`, `mlflow`, `pandas`, `numpy`, `openai` inside JupyterHub or `azile-ci-runner:ml-v1` | All imports succeed with zero missing dependencies | Pre-baked in `azile-ci-runner:ml-v1` |
| **SK-02** | **Dataset Load & Split Integrity** | Load Iris (classification) or GPU telemetry features (anomaly detection); deterministic split | Expected feature count, no NaN/Inf values, fixed `random_state` | Verified at notebook/API layer |
| **SK-03** | **Model Training & Serialization** | Fit `Pipeline`/classifier (`AliceIrisClassifier`) or `IsolationForest` (`AzileGPUAnomalyDetector`) | Finite training time, valid MLflow `MLmodel` signature, loadable artifact | `AliceIrisClassifier` v1; `AzileGPUAnomalyDetector` v9 |
| **SK-04** | **Evaluation & Quality Gate** | Compute holdout metrics (classification: accuracy/precision/recall/F1; anomaly: score range) | Metrics meet configured gate threshold; fails (`exit 1`) on regression | Enforced in pipeline |
| **SK-05** | **MLflow Tracking & Registry** | Log params, metrics, artifacts, and register under `http://azile-mlflow:5000/mlflow` | `AliceIrisClassifier` v1 stays unaliased; `AzileGPUAnomalyDetector` keeps `@champion : Version 2` | Confirmed in MLflow UI |
| **SK-06** | **LiteLLM Review Integration** | Send summary metrics to `http://azile-litellm:4000/v1` (`qwen3-1.7b`) | HTTP `200`, non-empty review artifact, latency and token counts recorded | Standard Azile E2E pattern |
| **SK-07** | **Observability Push & Dashboard** | Push run metrics to `http://azile-pushgateway:9091`; verify Prometheus & Grafana | Metrics queryable in Prometheus; panels populate in `azile-sklearn-e2e.json` | `azile-sklearn-e2e.json` present |
| **SK-08** | **Anomaly API Serving & Reload** | Query `/anomaly/health`, `/anomaly/docs`, `/anomaly/predict`, `/anomaly/predict/live?explain=true`, `/anomaly/reload` | Authenticated requests return `200`; unauthenticated redirect (`302` to `/oauth2/start?rd=...`) | Confirmed online |
| **SK-09** | **Governance & Negative Cases** | Trigger invalid payload (wrong feature count/type) and verify user run does not touch `@champion` | Invalid payload returns `422`; `@champion` stays pinned | Enforced by FastAPI + alias policy |

---

## 5. XGBoost End-to-End Test Cases

### Verified Parity Baseline (`load_breast_cancer`, 30 features)

| Metric | `alice` / `AliceBreastCancerXGB` (v1) | `ci-bot` / `Ci-botBreastCancerXGB` (v5–v7) |
| --- | --- | --- |
| **Test Status** | `PASS` | `PASS` |
| **Accuracy** | `94.74%` | `94.74%` |
| **Precision / Recall / F1** | `95.83%` / `95.83%` / `95.83%` | `95.83%` / `95.83%` / `95.83%` |
| **ROC-AUC** | `0.9911` | `0.9911` |
| **Best Iteration (Early Stop)** | `131` | `131` |
| **Best Validation Logloss** | `0.1081` | `0.1081` |
| **Training Duration** | `114.0 ms` (warm hub) | `819.5 ms` – `3.2 s` (cold container variance) |
| **LiteLLM (`qwen3-1.7b`)** | `989.4 ms` (`307` tokens) | `1.2 s` (`330`–`332` tokens) |
| **MLflow `@champion` Alias** | *(unaliased — experimental)* | Promoted automatically on `main` (**v7**) |

### Full E2E Test Matrix

| ID | Phase | Test Case & Input | Expected Result | Verified Result |
| --- | --- | --- | --- | --- |
| **XGB-01** | CI Security | `lint-and-secret-check` | Passes lint and secret scan with no leaked credentials | **PASS** (`10s`–`14s`) |
| **XGB-02** | CI Runner | `Install ML CI dependencies` on `azile-ml` | Detects pre-baked imports and skips `pip install` | **PASS** (`2s`, total job `22s`) |
| **XGB-03** | Training & Gate | `python3 mlops_code/tests/xgboost_e2e_test.py` | `acc=0.9474`, `roc_auc=0.9911`, `best_iter=131`, `val_logloss=0.1081` | **PASS** (`9s`) |
| **XGB-04** | MLflow Tracking | `azile-xgboost-ci-bot` & `Ci-botBreastCancerXGB` | Logs run metadata, params, metrics, and registers version | **PASS** (`v5`, `v6`, `v7`) |
| **XGB-05** | LLM Review | LiteLLM call via `LITELLM_CI_KEY` to `qwen3-1.7b` | `key=sk-...` populated; saves `litellm_xgb_review.txt` | **PASS** (`1.2 s`, `330`–`332` tokens) |
| **XGB-06** | Branch Promotion | `Promote @champion in MLflow` on `main` | Moves `@champion` alias to latest version (`v5` → `v6` → `v7`) | **PASS** (`1s`–`2s`) |
| **XGB-07** | Run Metrics UI | Pushgateway → Prometheus → `Azile — XGBoost & LiteLLM Run Metrics` | Side-by-side `PASS` for `alice` and `ci-bot` | **PASS** |
| **XGB-08** | Instant Reload | CI step `POST http://azile-xgb-api:8000/reload` + `GET /ready` | Returns `"status": "reloaded"`, new version (`7`), `Ready HTTP 200` | **PASS** (`v7` loaded `01:12:42 PM`) |
| **XGB-09** | API Readiness | `GET /health`, `GET /ready`, `GET /schema` | HTTP `200`; `/schema` lists `30` features, threshold `0.5` | **PASS** |
| **XGB-10** | Inference Modes | `POST /predict` with `features` (class `0` & `1`), `records` (batch x2), `values` | HTTP `200`; counters increment for both classes | **PASS** (`1.49`–`3.25 ms`) |
| **XGB-11** | Schema Guard | `POST /predict` with 1 required feature removed | HTTP `422` detailing missing feature | **PASS** (`HTTP 422`) |
| **XGB-12** | Nginx & SSO | External `curl` to `/xgb-api/*` + browser `/xgb-api/docs` | Unauth `curl` → `302`; `/metrics` → `403`; Swagger UI renders | **PASS** |
| **XGB-13** | Live Serving Obs | Prometheus scrape (`10s`) + Grafana `azile-xgb-serving` | `up == 1`; `UP`, `OK`, `v7`, `36` preds, `0.00%` error, p95 `4.88 ms` / `2.43 ms` | **PASS** |
| **XGB-14** | Portal UI | Portal card (`data-probe="/xgb-api/ready"`) | Card displays `● Online` and links to `/xgb-api/docs` | **PASS** |

---

## 6. Operational Safeguards & Troubleshooting

* **Gitea secret scoping:** Secrets created under user settings (`owner_id = 3`, `mlops-admin`) are invisible to org-owned repo runs (`azile-mlops`, `owner_id = 2`). Always scope secrets to the repo (`azile-mlops/azile-platform`) or org.
* **Single-file bind mounts + `vim`:** Editing `nginx/nginx.conf` or `monitoring/prometheus.yml` in `vim` replaces the host inode. Use `docker restart azile-nginx azile-prometheus` (or set `set backupcopy=yes` in `~/.vimrc`).
* **Cockpit port collision:** On `blraihub` (Rocky Linux 8.10), `127.0.0.1:9090` is Cockpit, not Prometheus. Query Prometheus internally via `docker exec azile-prometheus wget -qO- "http://127.0.0.1:9090/..."`.
* **Gitea CLI token names:** Reusing `--token-name ci-workflow-push` fails; append a timestamp suffix (`ci-workflow-push-$(date +%Y%m%d%H%M%S)`).
* **Grafana folder isolation:** Keep `azile-xgb-serving.json` in `monitoring/grafana/provisioning/dashboards-root/` with `folder: ""` so it does not inherit the `Azile Chat RAG` folder.
