# Azile XGBoost Serving API (`azile-xgb-api`) — Deployment & Verification Guide

Quick-reference guide for building, deploying, securing, and verifying the FastAPI serving container for `Ci-botBreastCancerXGB@champion` on `vllm-net`.

## 1. Endpoints

| Endpoint | Method | Purpose | External Access |
| --- | --- | --- | --- |
| `/health` | `GET` | Liveness probe (`{"status":"ok"}`) | SSO (`302` unauth) |
| `/ready` | `GET` | Readiness probe (verifies `@champion` model is loaded) | SSO (`302` unauth) |
| `/schema` | `GET` | Returns loaded version, threshold, and 30 feature names | SSO (`302` unauth) |
| `/predict` | `POST` | Inference via `features`, `records` (batch), or `values` | SSO (`302` unauth) |
| `/reload` | `POST` | Zero-restart MLflow `@champion` alias refresh | SSO / CI internal |
| `/metrics` | `GET` | Prometheus scrape endpoint (`xgb_api_*` metrics) | Blocked (`403 Forbidden`) |
| `/docs` | `GET` | Interactive FastAPI Swagger UI (`Servers: /xgb-api`) | SSO (`302` unauth) |

## 2. Deployment & Restart Commands

```bash
cd /share/home/genuser/vllm

# Build and start azile-xgb-api
DOCKER_BUILDKIT=1 docker compose up -d --build xgb-api

# Check logs and health status
docker logs --tail 25 azile-xgb-api
docker ps --filter name=azile-xgb-api

# Restart Nginx & Prometheus after config edits (avoids vim inode mismatch)
docker restart azile-nginx azile-prometheus
docker exec azile-nginx nginx -t
docker exec azile-prometheus promtool check config /etc/prometheus/prometheus.yml
```

## 3. Standalone Baked-Model Container (Optional, Zero MLflow Dependency)

To build an immutable image with the current `@champion` model baked into `/app/model`:

```bash
cd /share/home/genuser/vllm
VER=$(python3 -c 'import json; print(json.load(open("xgb-api/model/metadata.json"))["version"])')

DOCKER_BUILDKIT=1 docker build \
  -f ./xgb-api/Dockerfile.standalone \
  -t "azile-xgb-api:v${VER}" \
  -t "zainul114/azile-xgb-api:v${VER}" \
  ./xgb-api

# Test isolated on default bridge (no vllm-net / MLflow access)
docker run -d --rm --name xgb-standalone-test \
  -p 127.0.0.1:8006:8000 \
  -e MLFLOW_TRACKING_URI=http://unreachable:5000 \
  "azile-xgb-api:v${VER}"

sleep 6
curl -sS http://127.0.0.1:8006/ready | python3 -m json.tool
docker stop xgb-standalone-test
```

## 4. Verification Commands

```bash
# 1. Local serving health, version & metrics
curl -sS http://127.0.0.1:8005/ready | python3 -m json.tool
curl -sS http://127.0.0.1:8005/metrics | grep -E "^xgb_api_(loaded_model_version|predictions_total|requests_total|model_reloads_total)"

# 2. Nginx SSO redirect & external /metrics block
for p in /xgb-api/health /xgb-api/ready /xgb-api/docs /xgb-api/metrics; do
  printf "%-18s -> " "$p"
  curl -sSI "http://10.75.22.61:8741${p}" | grep -iE '^(HTTP/|location:)' | tr '\r\n' ' '
  echo
done

# 3. Prometheus target & prediction counters (run inside container; host :9090 is Cockpit)
docker exec azile-prometheus wget -qO- "http://127.0.0.1:9090/api/v1/query?query=up%7Bjob%3D%22azile-xgb-api%22%7D" ; echo
docker exec azile-prometheus wget -qO- "http://127.0.0.1:9090/api/v1/query?query=xgb_api_predictions_total" ; echo
```