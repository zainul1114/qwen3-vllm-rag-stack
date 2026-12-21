# Phase 5: Observability, Telemetry, Alerting & Persistent Storage

This phase covers metrics collection (**Pushgateway**, **Prometheus**, **cAdvisor**, **DCGM**), alerting (**`alerts.yml`**), relational storage (**PostgreSQL**), and host bind-mount management under `/share/home/genuser/vllm`.

---

## 1. Architecture

```mermaid
flowchart TB
    subgraph Sources["Telemetry Sources"]
        PGW["Pushgateway (:9091)\nCI & Notebook Run Metrics"]
        API["FastAPI /metrics (10s scrape)\nazile-xgb-api & azile-anomaly-api"]
        INFRA["cAdvisor & RTX A4000 DCGM\nContainer & GPU Metrics"]
    end

    Sources --> PROM["Prometheus (azile-prometheus:9090)\nTSDB + alerts.yml (11 rules)"]

    subgraph Storage["Persistent Storage & Bind Mounts"]
        PG["PostgreSQL (azile-postgres)\nGitea DB & Encrypted Secrets"]
        FS["/share/home/genuser/vllm\nportal/, nginx/, monitoring/, gitea-runner/, mlflow/, xgb-api/"]
        CACHE["/tmp/xgb_models\nAtomic Model Staging Cache"]
    end
```

---

## 2. Deployment Steps

### Step 1: Add `azile-xgb-api` Scrape Job to `monitoring/prometheus.yml`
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

### Step 2: Validate Config, Alerts & Restart Prometheus
> **Operational Notes:**
> 1. Editing single-file bind-mounted `monitoring/prometheus.yml` in `vim` replaces the inode; use `docker restart azile-prometheus` instead of `kill -HUP 1` (or set `set backupcopy=yes` in `~/.vimrc`).
> 2. On `blraihub` (Rocky Linux 8.10), host port `127.0.0.1:9090` is **Cockpit**, not Prometheus. Always query Prometheus inside `azile-prometheus`.

```bash
cd /share/home/genuser/vllm
docker exec azile-prometheus promtool check config /etc/prometheus/prometheus.yml
docker restart azile-prometheus
sleep 12
```

### Step 3: Verify PostgreSQL & Host Bind Mounts
Inspect Gitea secrets or runner ownership in `azile-postgres` when auditing CI scoping:
```bash
docker exec -i azile-postgres sh -s << 'SH'
psql -U "${POSTGRES_USER:-postgres}" -d gitea -c "SELECT id, owner_id, repo_id, name FROM secret;"
SH
```

---

## 3. Verification

```bash
# Confirm Prometheus target UP and scraped prediction counters
docker exec azile-prometheus wget -qO- "http://127.0.0.1:9090/api/v1/query?query=up%7Bjob%3D%22azile-xgb-api%22%7D" ; echo
docker exec azile-prometheus wget -qO- "http://127.0.0.1:9090/api/v1/query?query=xgb_api_loaded_model_version" ; echo
docker exec azile-prometheus wget -qO- "http://127.0.0.1:9090/api/v1/query?query=xgb_api_predictions_total" ; echo
```
- **Expected:** `up == 1`, `xgb_api_loaded_model_version == 7`, and counters for `predicted_class="0"` and `"1"`.