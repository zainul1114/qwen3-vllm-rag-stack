# Phase 3: Development & MLOps-Aware CI/CD Layer

This phase covers interactive notebook development (**JupyterHub**), Git repository hosting (**Gitea**), the pre-baked **Gitea Actions Runner (`azile-ci-runner:ml-v1`)**, and the automated **MLOps CI/CD workflow (`.gitea/workflows/ml-cicd.yml`)**.

---

## 1. Architecture

```mermaid
flowchart LR
    JH["JupyterHub (/jupyter/)\nUser: alice (unaliased models)"] --> MLF["MLflow & Pushgateway"]
    GIT["Gitea: azile-mlops/azile-platform\nSecret: LITELLM_CI_KEY (repo-scoped)"] --> RUN["Gitea Runner: azile-ci-runner:ml-v1\nOrg-scoped (owner_id = 2)"]

    subgraph Workflow["ml-cicd.yml (32s total)"]
        S1["1. lint-and-secret-check (10s)"]
        S2["2. Install ML Deps Fast-Check (2s)"]
        S3["3. xgboost_e2e_test.py (9s)"]
        S4["4. Promote @champion (main, 1s)"]
        S5["5. POST /reload + GET /ready (<2s)"]
        S1 --> S2 --> S3 --> S4 --> S5
    end

    RUN --> Workflow
```

### Governance & Speed Highlights
- **Scope Separation:** Notebook runs (`alice`) log `AliceBreastCancerXGB` and `AliceIrisClassifier` **without** `@champion`. Only CI runs (`ci-bot`) on `refs/heads/main` promote `@champion` and reload live serving.
- **4.7× Faster CI:** Pre-baking ML dependencies into `azile-ci-runner:ml-v1` cut `train-eval-and-gate` from **`1m44s` down to `22s`**.

---

## 2. Deployment Steps

### Step 1: Build the Pre-Baked CI Runner Image (`azile-ci-runner:ml-v1`)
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
        "mlflow==3.18.2" "xgboost==3.2.0" scikit-learn pandas numpy openai skops; \
    python3 -c "import mlflow, xgboost, sklearn, pandas, numpy, openai, skops; print('Pre-baked OK')"
EOF

DOCKER_BUILDKIT=1 docker build -t azile-ci-runner:ml-v1 ./gitea-runner
```

### Step 2: Configure `gitea-runner/config.yaml`
Keep `./gitea-runner/data/.runner` intact so the runner remains org-scoped to `azile-mlops` (`owner_id = 2`):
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

### Step 3: Set Repository-Scoped Secret (`LITELLM_CI_KEY`)
> **Critical:** Secrets saved under user settings (`owner_id = 3`) are invisible to `azile-mlops/azile-platform` jobs. Always set them at the repository or org (`owner_id = 2`) level.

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

### Step 4: Push `.gitea/workflows/ml-cicd.yml`
Ensure both jobs target `runs-on: azile-ml`, `env:` sets `JUPYTERHUB_USER: "ci-bot"`, `MLFLOW_TRACKING_URI`, `LITELLM_BASE_URL`, `LITELLM_API_KEY: ${{ secrets.LITELLM_CI_KEY }}`, `PUSHGATEWAY_URL`, `PROMETHEUS_URL`, and `XGB_API_URL: "http://azile-xgb-api:8000"`, and the `main`-only steps run both **Promote `@champion` in MLflow** and **Reload `@champion` in XGBoost serving API**.

---

## 3. Verification
- Trigger a fresh run via **Gitea → `azile-mlops/azile-platform` → Actions → Azile ML-Aware CI/CD → Run workflow (`main`)**.
- Confirm `lint-and-secret-check` (`~10s`) and `train-eval-and-gate` (`~22s`) pass, `Promote @champion` updates MLflow, and `Reload @champion` prints `Reload HTTP 200` and `Ready HTTP 200`.