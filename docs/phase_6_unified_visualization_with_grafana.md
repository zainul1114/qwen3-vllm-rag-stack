# Phase 6: Unified Visualization with Grafana

This phase provisions and organizes **Grafana** (`/grafana/`, Prometheus datasource UID `PBFA97CFB590B2093`) across four core MLOps dashboards, keeping **`Azile — XGBoost Serving API (@champion)`** at the top-level **Dashboards** root outside `Azile Chat RAG`.

---

## 1. Dashboard Inventory

| Dashboard | UID / File | Location | Key Telemetry |
| --- | --- | --- | --- |
| **Azile — XGBoost Serving API (`@champion`)** | `azile-xgb-serving` (`azile-xgb-serving.json`) | Root (`folder: ""`) | 17 panels: Target UP, Poll OK, Active Version (`v7`), RPS, Error %, p95 HTTP (`4.88 ms`) & Inference (`2.43 ms`), class distribution, probability drift, reload checks, active metadata |
| **Azile — XGBoost & LiteLLM Run Metrics** | `azile-xgboost-e2e` | Provisioned | Side-by-side `alice` vs `ci-bot` parity (`94.74%` acc, `0.9911` ROC-AUC, LiteLLM latency/tokens) |
| **Azile GPU Anomaly Detection** | `azile-anomaly-detection` | Provisioned | RTX A4000 DCGM telemetry, anomaly scores, and alert states |
| **scikit-learn E2E** | `azile-sklearn-e2e.json` | Provisioned | Classification run metrics pushed via Pushgateway |

---

## 2. Deployment Steps (Root-Level Provisioning)

### Step 1: Isolate `azile-xgb-serving.json` Outside `Azile Chat RAG`
```bash
cd /share/home/genuser/vllm

# Create sibling directory outside the Azile Chat RAG provider path
mkdir -p monitoring/grafana/provisioning/dashboards-root

# Move dashboard JSON so only one provider owns uid=azile-xgb-serving
mv monitoring/grafana/provisioning/dashboards/azile-xgb-serving.json \
   monitoring/grafana/provisioning/dashboards-root/azile-xgb-serving.json
chmod 644 monitoring/grafana/provisioning/dashboards-root/azile-xgb-serving.json
```

### Step 2: Add Dedicated Root Provider YAML
```bash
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
```

### Step 3: Restart Grafana & Verify
```bash
GRAFANA_C=$(docker ps --format '{{.Names}}' | grep -i grafana | head -n 1)
docker restart "${GRAFANA_C}"
sleep 10
docker logs --tail 25 "${GRAFANA_C}" | grep -iE "provision|xgb|error|conflict" || true
```

---

## 3. Core Serving PromQL Reference

| Panel | PromQL |
| --- | --- |
| **Active `@champion` Version** | `xgb_api_loaded_model_version{model_name="Ci-botBreastCancerXGB", alias="champion"}` |
| **Request Rate (5m)** | `sum(rate(xgb_api_requests_total{endpoint="/predict"}[5m])) or vector(0)` |
| **Error Rate % (5m)** | `100 * (sum(rate(xgb_api_requests_total{endpoint="/predict", status=~"4..|5.."}[5m])) or vector(0)) / clamp_min(sum(rate(xgb_api_requests_total{endpoint="/predict"}[5m])), 1e-9)` |
| **p95 HTTP Latency (ms)** | `1000 * histogram_quantile(0.95, sum by (le) (rate(xgb_api_request_duration_seconds_bucket{endpoint="/predict"}[5m])))` |
| **p95 Inference Latency (ms)** | `1000 * histogram_quantile(0.95, sum by (le) (rate(xgb_api_inference_duration_seconds_bucket{model_name="Ci-botBreastCancerXGB"}[5m])))` |
| **Predictions / min by Class** | `sum by (predicted_class, model_version) (rate(xgb_api_predictions_total{model_name="Ci-botBreastCancerXGB"}[5m])) * 60` |
| **Probability Drift (p50)** | `histogram_quantile(0.50, sum by (le) (rate(xgb_api_prediction_probability_bucket{model_name="Ci-botBreastCancerXGB"}[5m])))` |

---

## 4. Verification
- Hard-refresh **`http://10.75.22.61:8741/grafana/d/azile-xgb-serving/`** (`Ctrl+Shift+R`).
- Confirm the breadcrumb reads **`Dashboards > Azile — XGBoost Serving API (@champion)`** (no `Azile Chat RAG`) and all 17 panels render live data.